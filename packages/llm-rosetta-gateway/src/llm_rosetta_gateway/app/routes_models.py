"""Model listing: the OpenAI- and Google-shaped ``/models`` responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    pass

from llm_rosetta_gateway._vendor.httpserver import (
    JSONResponse,
    Response,
)

from ..observability.logging import get_logger
from ..model_types import retired_type_message
from ..transport import TransportResolver, resolver_for_app
from ..transport.credential_schemes import has_credential_header
from ..config.model_capabilities import apply_measured, vendor_capabilities
from .models_capabilities import advertised_capabilities
from .models_limits import advertised_limits


def _resolver_for(request: Any) -> TransportResolver | None:
    """The app's lane resolver, or ``None`` when the app has no transport.

    A bare handler call (a test, an embedder) may hold only a config.  Such a
    caller keeps the HTTP-only fallback inside :func:`advertised_limits`
    rather than failing on a transport it never had.
    """
    if getattr(request.app, "transport", None) is None:
        return None
    return resolver_for_app(request.app)


logger = get_logger()


def _input_modalities(capabilities: list[str]) -> list[str]:
    """OpenAI/OpenRouter-style ``input_modalities`` for a capability list.

    Gateways that publish modalities only as a vendor ``capabilities`` array
    (llm-rosetta among them) are invisible to clients that discover modality
    from the conventional field, so the catalogue is read as text-only. Emit
    both spellings from the same source so those clients pick up vision.
    """
    lowered = {capability.lower() for capability in capabilities}
    modalities = ["text"]
    if "vision" in lowered or "image" in lowered:
        modalities.append("image")
    return modalities


def _advertised_capabilities(
    config: Any,
    name: str,
    api_standard: str,
    measured: frozenset[str] | None = None,
) -> list[str]:
    """What the listing shows for *name*: declared, measured, or the default.

    A model's own ``capabilities`` (or its shim's ``default_capabilities``)
    wins outright.  Otherwise a vendor's own models listing, when it
    publishes input modalities, sets ``vision``; the remaining capabilities
    fall through to the one resolved default — the built-in vendor/family
    default (or the shim's own declaration), then the wire format's baseline
    — so the listing, routing and enforcement agree on one answer (#1908).
    """
    from llm_rosetta.api import resolve_capabilities, resolve_shim

    declared = (
        config.model_capabilities.get(name)
        if name in config.declared_capability_models
        else None
    )
    if declared is not None:
        return declared
    model_route = config.models[name]
    lane = model_route.providers[0]
    provider_name = lane.name
    shim_name = config.provider_shim_names.get(provider_name)
    shim = resolve_shim(shim_name) if shim_name else None
    upstream = (
        getattr(lane, "upstream_model", None)
        or config.model_upstream_names.get(name)
        or name
    )
    vendor_caps = None
    if shim is None or not shim.default_capabilities:
        vendor_caps = vendor_capabilities(
            shim_name=shim_name,
            provider_type=api_standard,
            provider_name=provider_name,
            model=upstream,
        )
    if vendor_caps is not None:
        base = list(vendor_caps)
    else:
        resolved = resolve_capabilities(shim=shim, format=api_standard).items
        order = ("text", "vision", "tools", "reasoning")
        base = [cap for cap in order if cap in resolved] + sorted(resolved - set(order))
    if measured is not None:
        base = apply_measured(base, measured)
    return base


def _type_filter(request: Any) -> tuple[str | None, Response | None]:
    """The ``?type=`` filter of a listing, or a 400 for a retired spelling.

    Returns:
        ``(filter, None)`` where *filter* is ``None`` for no filter or ``all``;
        or ``(None, response)`` when the value is a retired model type
        (``embedding``, ``decision``), answered with its replacement.
    """
    type_vals = getattr(request, "query_params", {}).get("type")
    if not type_vals:
        return None, None
    value = type_vals[0] if isinstance(type_vals, list) else type_vals
    if value == "all":
        return None, None
    retired = retired_type_message(value)
    if retired is not None:
        return None, JSONResponse(dict(error=retired), status_code=400)
    return value, None


def _visible(names: list[str]) -> list[str]:
    """The names the requesting key may see.

    A key scoped to a model reads the models it can call, not the deployment's
    catalogue; a key without a scope reads all of them.  The same rule the
    chat route enforces decides what a listing answers.
    """
    from ..middleware.auth import api_key_context_var
    from .routes_llm import visible_models

    return visible_models(api_key_context_var.get(), names)


def _advertise_limits(
    entry: dict[str, Any],
    name: str,
    windows: dict[str, int],
    outputs: dict[str, int],
) -> None:
    """Add the token limits a model advertises to its listing entry.

    One listing serves the OpenAI, Anthropic and generic SDKs, so each limit
    is written under every spelling the clients read: the context window as
    ``contextWindow``, ``context_length`` and ``max_input_tokens``; the output
    cap as ``maxTokens``, ``max_output_tokens`` and ``max_tokens``.  A limit
    nothing declares is left out (an undeclared limit is not a limit), so an
    entry without one is the entry the gateway always wrote.
    """
    window = windows.get(name)
    if window is not None:
        entry["contextWindow"] = window
        entry["context_length"] = window
        entry["max_input_tokens"] = window
    output = outputs.get(name)
    if output is not None:
        entry["maxTokens"] = output
        entry["max_output_tokens"] = output
        entry["max_tokens"] = output


async def handle_list_models(request: Any) -> Response:
    """List configured models in a format compatible with OpenAI and Anthropic SDKs.

    Supports an optional ``?type=`` query parameter to filter by model type:

    * ``type=llm`` — only LLM models (default pool)
    * ``type=embeddings`` — only embeddings models (the retired
      ``type=embedding`` is answered with 400 and its replacement)
    * ``type=rerank`` — only rerank models
    * ``type=decisions`` — only decision models
    * ``type=all`` or omitted — all model types
    """
    type_filter, rejected = _type_filter(request)
    if rejected is not None:
        return rejected

    data = await _model_entries(request, type_filter)
    all_ids = [d["id"] for d in data]
    return JSONResponse(
        {
            "object": "list",
            "data": data,
            "has_more": False,
            "first_id": all_ids[0] if all_ids else None,
            "last_id": all_ids[-1] if all_ids else None,
        }
    )


async def handle_get_model(request: Any, model_id: str) -> Response:
    """Return the listed entry, or the same 404 for a hidden or absent id."""
    entries = await _model_entries(request, None, model_id)
    if entries:
        return JSONResponse(entries[0])
    return JSONResponse(
        {
            "error": {
                "message": f"The model '{model_id}' does not exist",
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }
        },
        status_code=404,
    )


async def _model_entries(
    request: Any, type_filter: str | None, model_id: str | None = None
) -> list[dict[str, Any]]:
    config = request.app.gateway_config
    assert config is not None
    resolver = _resolver_for(request)

    def visible_names(pool: Mapping[str, Any]) -> list[str]:
        if model_id is None:
            return _visible(sorted(pool))
        return _visible([model_id]) if model_id in pool else []

    data = []

    # LLM models (main pool)
    if type_filter is None or type_filter == "llm":
        names = visible_names(config.models)
        windows, outputs = await advertised_limits(config, names, resolver)
        measured_caps = await advertised_capabilities(config, names, resolver)
        for name in names:
            model_route = config.models[name]
            provider_name = model_route.providers[0].name
            api_standard = config.provider_types.get(provider_name, "unknown")
            capabilities = _advertised_capabilities(
                config, name, api_standard, measured_caps.get(name)
            )
            entry: dict[str, Any] = {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": provider_name,
                "api_standard": api_standard,
                "capabilities": capabilities,
                "input_modalities": _input_modalities(capabilities),
                "type": "llm",
                "display_name": name,
                "created_at": "1970-01-01T00:00:00Z",
            }
            _advertise_limits(entry, name, windows, outputs)
            if model_route.is_multi:
                entry["providers"] = [
                    {"name": p.name, "weight": p.weight} for p in model_route.providers
                ]
                entry["routing_strategy"] = "weighted_round_robin"
            data.append(entry)

    # Embedding models
    if type_filter is None or type_filter == "embeddings":
        for name in visible_names(config.embeddings_models):
            provider_name = config.embeddings_models[name]
            api_standard = config.provider_types.get(provider_name, "unknown")
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": provider_name,
                    "api_standard": api_standard,
                    "capabilities": ["embeddings"],
                    "type": "embeddings",
                    "display_name": name,
                    "created_at": "1970-01-01T00:00:00Z",
                }
            )

    # Rerank models
    if type_filter is None or type_filter == "rerank":
        for name in visible_names(config.rerank_models):
            provider_name = config.rerank_models[name]
            api_standard = config.provider_types.get(provider_name, "unknown")
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": provider_name,
                    "api_standard": api_standard,
                    "capabilities": ["rerank"],
                    "type": "rerank",
                    "display_name": name,
                    "created_at": "1970-01-01T00:00:00Z",
                }
            )

    # Decision models.  A legacy `decisions_providers` section can name a model
    # the llm pool already lists; embeddings and rerank behave the same, and
    # the `type` makes the two entries distinct.  No dedupe: it would hide a
    # real endpoint.
    if type_filter is None or type_filter == "decisions":
        for name in visible_names(config.decisions_models):
            provider_name = config.decisions_models[name]
            api_standard = config.provider_types.get(provider_name, "unknown")
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": provider_name,
                    "api_standard": api_standard,
                    "capabilities": ["decisions"],
                    "type": "decisions",
                    "display_name": name,
                    "created_at": "1970-01-01T00:00:00Z",
                }
            )

    return data


async def handle_list_models_google(request: Any) -> Response:
    """List configured models in Google GenAI SDK format.

    Supports the same ``?type=`` filter as :func:`handle_list_models`.
    """
    config = request.app.gateway_config
    assert config is not None
    resolver = _resolver_for(request)

    # Parse optional type filter from query params
    type_filter, rejected = _type_filter(request)
    if rejected is not None:
        return rejected

    models_list: list[dict[str, Any]] = []

    if type_filter is None or type_filter == "llm":
        names = _visible(sorted(config.models.keys()))
        windows, outputs = await advertised_limits(config, names, resolver)
        for name in names:
            google_entry: dict[str, Any] = {
                "name": f"models/{name}",
                "displayName": name,
                "supportedGenerationMethods": [
                    "generateContent",
                    "streamGenerateContent",
                ],
            }
            window = windows.get(name)
            if window is not None:
                google_entry["inputTokenLimit"] = window
            output = outputs.get(name)
            if output is not None:
                google_entry["outputTokenLimit"] = output
            models_list.append(google_entry)

    if type_filter is None or type_filter == "embeddings":
        for name in _visible(sorted(config.embeddings_models.keys())):
            models_list.append(
                {
                    "name": f"models/{name}",
                    "displayName": name,
                    "supportedGenerationMethods": ["embedContent"],
                }
            )

    if type_filter is None or type_filter == "rerank":
        for name in _visible(sorted(config.rerank_models.keys())):
            models_list.append(
                {
                    "name": f"models/{name}",
                    "displayName": name,
                    "supportedGenerationMethods": ["rerank"],
                }
            )

    if type_filter is None or type_filter == "decisions":
        for name in _visible(sorted(config.decisions_models.keys())):
            models_list.append(
                {
                    "name": f"models/{name}",
                    "displayName": name,
                    "supportedGenerationMethods": ["decisions"],
                }
            )

    return JSONResponse({"models": models_list})


def prefers_google(request: Any) -> bool:
    """Whether this request came from a Google GenAI client.

    ``/v1/models`` serves two shapes whose URL is the same under the stable
    API version (#1936): Google's SDK always sends its own credential header
    ``x-goog-api-key`` (a form the gateway's auth already accepts), so its
    presence is what tells the two apart.  The OpenAI/Anthropic clients send
    a bearer token instead.
    """
    return has_credential_header("google", request.headers)


async def handle_list_models_v1(request: Any) -> Response:
    """``GET /v1/models``: the Google listing for a Google client, else ours.

    A ``google-genai`` 3.x client (default API version ``v1``) lists models at
    ``/v1/models``; every other client gets the OpenAI/Anthropic-shaped body
    it has always got there.
    """
    if prefers_google(request):
        return await handle_list_models_google(request)
    return await handle_list_models(request)
