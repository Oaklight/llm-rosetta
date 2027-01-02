"""Upstream model discovery and bulk add, plus routing-loop checks."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import admin_context, catalogue
from llm_rosetta.api import get_model_list_transform, get_shim

from .._shared import (
    _qp,
    _resolve_models_path,
)

from .payload import _get_gateway_config

logger = logging.getLogger("llm-rosetta-gateway")


def _format_connection_error(exc: Exception, url: str) -> str:
    """Return a user-friendly message for common upstream connection errors."""
    err_str = str(exc)
    if "Connection refused" in err_str or "Errno 111" in err_str:
        return (
            f"Connection refused at {url}. "
            "Check that the service is running and the port is correct. "
            "If running in Docker, ensure the host firewall (e.g. ufw) "
            "allows connections from the Docker bridge network."
        )
    if "timed out" in err_str.lower():
        return (
            f"Connection to {url} timed out. "
            "Check that the host/port is reachable from this container."
        )
    if "Name or service not known" in err_str or "getaddrinfo" in err_str:
        return f"Cannot resolve hostname in {url}. Check the Base URL."
    return f"Failed to connect to upstream: {err_str}"


def _model_entries(body: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the entry list of a model-list body, whatever its envelope.

    Covers the OpenAI ``{data: [...]}`` and Google ``{models: [...]}``
    envelopes, a bare array, the Cloudflare ``{result: [...]}`` envelope, and
    a nested ``{data: {models: [...]}}`` envelope — SiliconFlow's typed
    playground catalogue is the last one.
    """
    if isinstance(body, list):
        return body
    entries: Any = []
    for key in ("data", "models", "result"):
        if key in body:
            entries = body[key]
            break
    if isinstance(entries, dict):
        entries = entries.get("models", [])
    return entries if isinstance(entries, list) else []


def _extract_model_ids(
    body: dict[str, Any] | list[dict[str, Any]],
    ptype: str,
    shim_name: str | None,
    id_field: str | None,
) -> tuple[list[str], dict[str, str]]:
    """Extract model IDs from an upstream ``/models`` response body.

    Returns ``(model_ids, upstream_map)``.  Handles four response shapes:

    * OpenAI-style ``{data: [{id: ...}, ...]}``
    * Google-style ``{models: [{name: ...}, ...]}``
    * Bare JSON array ``[{id: ...}, ...]`` (e.g. ALCF) — requires a
      ``model_list_transform``; without one the array is silently ignored.
    * Nested ``{data: {models: [{...}, ...]}}`` (SiliconFlow's typed
      catalogue) — likewise requires a ``model_list_transform``.

    When a shim provides a ``model_list_transform`` hook, it is used to
    derive human-readable slugs and the mapping back to internal upstream
    IDs.
    """
    mlt = get_model_list_transform(shim_name) if shim_name else None

    upstream_map: dict[str, str] = {}
    model_ids: list[str] = []

    if mlt is not None:
        model_ids, upstream_map = mlt(_model_entries(body))
    elif isinstance(body, list):
        logger.debug(
            "Upstream returned bare array but no model_list_transform is registered "
            "for shim %r — cannot extract model IDs",
            shim_name,
        )
        return [], {}
    elif ptype in ("google", "google_generate"):
        for m in body.get("models", []):
            name = m.get("name", "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            model_ids.append(m.get(id_field, name) if id_field else name)
    else:
        for m in body.get("data", []):
            model_ids.append(
                m.get(id_field, m.get("id", "")) if id_field else m.get("id", "")
            )

    model_ids = [m for m in model_ids if m]
    if mlt is None:
        # The sort is here to give an upstream's unordered ``data`` a stable
        # shape.  A shim that ships a hook has an opinion about the order —
        # the ChatGPT plan route lists newest capability first — and the hook
        # is where that opinion belongs, so its order is kept.
        model_ids.sort()
    return model_ids, upstream_map


def _has_typed_face(
    config: Any,
    provider_name: str,
    raw_cfg: dict[str, Any],
    desc: Any,
) -> bool:
    """Whether *provider_name* actually serves *desc*'s endpoint.

    A parsed face is in the type's provider-info pool; a declared face with a
    valid shim or format is accepted even when a test stand-in carries no pool.
    """
    pool = getattr(config, f"{desc.name}_provider_infos", None)
    if isinstance(pool, dict) and provider_name in pool:
        return True
    return bool(catalogue().declares_typed_endpoint(raw_cfg, type_name=desc.name))


def _known_llm_format(name: str) -> bool:
    """Whether *name* is a bare LLM format or built-in provider type."""
    return (
        name in catalogue().base_formats() or name in catalogue().known_provider_types()
    )


def _typed_face_shim(
    config: Any,
    provider_name: str,
    entry: dict[str, Any],
    desc: Any,
) -> tuple[str | None, str | None]:
    """Resolve the shim for a typed face; reject a provider without the face."""
    model_type = desc.name
    shim_key = desc.config_shim_key or f"{model_type}_shim"
    face = catalogue().endpoint_shim_name(
        entry, type_name=model_type, shim_key=shim_key
    )
    if face:
        return face, None
    candidates: list[Any] = [
        getattr(config, "provider_shim_names", {}).get(provider_name)
    ]
    candidates.extend([entry.get("shim"), entry.get("type")])
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate:
            continue
        shim = get_shim(candidate)
        if shim is not None and shim.model_type == model_type:
            return shim.name, None
    # A bare-format face is still a face; a provider with none must not
    # silently return its identity shim's raw listing.
    if _has_typed_face(config, provider_name, entry, desc):
        return None, None
    return (
        None,
        f"Provider '{provider_name}' has no '{model_type}' endpoint configured.",
    )


def _llm_face_shim(
    config: Any,
    provider_name: str,
    entry: dict[str, Any],
    identity: Any,
) -> tuple[str | None, str | None]:
    """Resolve the chat face shim; a typed-only identity does not count."""
    if isinstance(identity, str) and identity:
        identity_shim = get_shim(identity)
        if identity_shim is not None:
            if identity_shim.model_type == "llm":
                return identity, None
        elif _known_llm_format(identity):
            return identity, None
    candidates: list[Any] = [identity, entry.get("shim"), entry.get("type")]
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate:
            continue
        shim = get_shim(candidate)
        if shim is not None:
            if shim.model_type == "llm":
                return shim.name, None
            continue
        if _known_llm_format(candidate):
            return candidate, None
    identities = getattr(config, "provider_identities", None)
    ident = identities.get(provider_name) if isinstance(identities, dict) else None
    if getattr(ident, "model_type", None) == "llm":
        return identity, None
    return None, f"Provider '{provider_name}' has no 'llm' endpoint configured."


def _model_type_shim(
    config: Any,
    provider_name: str,
    raw_cfg: dict[str, Any],
    model_type: str | None,
) -> tuple[str | None, str | None]:
    """Return the shim a model listing is filtered through for *model_type*.

    A provider is one account with several faces: its chat lane can be one
    shim while its ``embeddings`` / ``decisions`` faces name others.  The
    provider's identity shim alone would filter every listing with the chat
    catalogue, hiding the typed faces' models (Cloudflare Workers AI lists
    chat, embeddings and Clef decision models from one search endpoint).

    Args:
        config: The served gateway config.
        provider_name: The runtime provider id.
        raw_cfg: The provider's raw config entry (namespace of its faces).
        model_type: The requested model type, or ``None`` for the identity
            shim (the original behaviour).

    Returns:
        ``(shim_name, error)``.  *error* is a message for an unknown or
        retired model type, or a type the provider does not serve; otherwise
        the shim name may be ``None`` when the face has a bare format.
    """
    identity = getattr(config, "provider_shim_names", {}).get(provider_name)
    if not model_type:
        return identity, None

    desc = next(
        (
            d
            for d in catalogue().model_types()
            if getattr(d, "name", None) == model_type
        ),
        None,
    )
    if desc is None:
        hint = catalogue().retired_type_message(model_type)
        return None, hint or f"Unknown model type '{model_type}'"

    entry = raw_cfg if isinstance(raw_cfg, dict) else {}
    if not desc.is_llm:
        return _typed_face_shim(config, provider_name, entry, desc)
    return _llm_face_shim(config, provider_name, entry, identity)


def _face_extract_type(
    requested_type: str | None,
    shim: Any,
    raw_cfg: dict[str, Any],
    ptype: str,
) -> str:
    """The wire format whose model-list envelope the response uses."""
    if not requested_type:
        return ptype
    if shim is not None:
        return shim.format
    if requested_type == "llm":
        return ptype
    desc = next(
        (
            d
            for d in catalogue().model_types()
            if getattr(d, "name", None) == requested_type
        ),
        None,
    )
    if desc is None:
        return requested_type
    face_format = catalogue().face_value(
        raw_cfg if isinstance(raw_cfg, dict) else {},
        desc.config_format_key or f"{requested_type}_format",
        requested_type,
    )
    if isinstance(face_format, str) and face_format:
        return face_format
    return desc.default_format or requested_type


@dataclass(frozen=True)
class _ListingTarget:
    """The resolved face and URL facts one model listing needs."""

    path: str
    url: str
    shim_name: str | None
    shim: Any
    extract_type: str


def _listing_face_info(
    config: Any, provider_name: str, requested_type: str | None
) -> Any:
    """Resolve the typed face's provider info, or the identity lane's."""
    pinfo = config.providers[provider_name]
    if requested_type and requested_type != "llm":
        pool = getattr(config, f"{requested_type}_provider_infos", None)
        candidate = pool.get(provider_name) if isinstance(pool, dict) else None
        if candidate is not None:
            return candidate
    return pinfo


def _listing_transport(
    context: Any,
    provider_name: str,
    requested_type: str | None,
    face_info: Any,
) -> tuple[Any, tuple[dict[str, Any], int] | None]:
    """Return the lane's listing callable, or its operator-facing error."""
    transport = context.transport_for(provider_name, requested_type or None)
    if transport is None:
        return None, (
            {
                "error": context.missing_lane_message(
                    provider_name, requested_type or None
                )
            },
            200,
        )
    list_models = getattr(transport, "list_models", None)
    if not callable(list_models):
        lane = context.provider_transport_name(face_info)
        return None, (
            {
                "error": (
                    f"Provider '{provider_name}' is served over {lane!r}, "
                    "which has no model list. Ask the local agent for its "
                    "models and add them to the gateway config by hand."
                )
            },
            200,
        )
    return list_models, None


def _listing_target(
    config: Any,
    provider_name: str,
    requested_type: str | None,
    face_info: Any,
    ptype: str,
) -> tuple[_ListingTarget | None, tuple[dict[str, Any], int] | None]:
    """Resolve the shim, extraction dialect, path and display URL."""
    raw_cfg = getattr(config, "_raw_providers", {}).get(provider_name, {})
    shim_name, type_error = _model_type_shim(
        config, provider_name, raw_cfg, requested_type
    )
    if type_error is not None:
        return None, ({"error": type_error}, 400)
    explicit_path = _resolve_models_path(
        raw_cfg, config, provider_name, shim_name or "" if requested_type else None
    )
    shim = get_shim(shim_name) if shim_name else None
    extract_type = _face_extract_type(requested_type, shim, raw_cfg, ptype)
    path = explicit_path or catalogue().default_models_path(extract_type)
    url = (
        path
        if path.startswith(("https://", "http://"))
        else f"{face_info.base_url}{path}"
    )
    return _ListingTarget(path, url, shim_name, shim, extract_type), None


def _listing_error(resp: Any, provider_name: str) -> tuple[dict[str, Any], int] | None:
    """Translate a failed lane response without losing process-lane guidance."""
    meta = resp.meta if isinstance(resp.meta, dict) else {}
    lane_error = meta.get("admin_error")
    if (
        resp.status_code >= 400
        and isinstance(lane_error, dict)
        and isinstance(lane_error.get("error"), str)
    ):
        # A process lane can give a more useful answer than an HTTP status: an
        # unsigned-in local agent needs a host sign-in, not generic HTTP wording.
        # Do not pass through the rest of its private metadata.
        return {
            key: lane_error[key]
            for key in ("error", "needs_sign_in", "code")
            if key in lane_error
        }, 200
    if resp.status_code >= 400:
        logger.warning(
            "Upstream %s returned %d for model listing", provider_name, resp.status_code
        )
        return (
            {
                "error": (
                    f"Upstream returned HTTP {resp.status_code}. "
                    "This provider may not support model listing."
                )
            },
            200,
        )
    return None


def _listing_success(
    resp: Any,
    provider_name: str,
    ptype: str,
    target: _ListingTarget,
    face_info: Any = None,
) -> tuple[dict[str, Any], int]:
    """Decode a successful response and apply the face's model-id transform."""
    try:
        body = (
            resp.body if resp.body is not None else json.loads(resp.raw_content or b"")
        )
    except Exception:
        return {"error": "Upstream returned non-JSON response"}, 200

    shim = target.shim
    id_field = (
        shim.connection.model_id_field
        if shim and shim.connection.model_id_field
        else None
    )
    model_ids, upstream_map = _extract_model_ids(
        body, target.extract_type, target.shim_name, id_field
    )
    # A vendor's listing may publish input modalities; record them for the
    # capability cache and hand them to the admin panel so adding these
    # models can preload the `vision` capability (#capabilities).
    measured = catalogue().model_capabilities(body)
    if face_info is not None:
        catalogue().record_model_capabilities(provider_name, face_info, measured)
    result: dict[str, Any] = {
        "provider": provider_name,
        "api_standard": ptype,
        "models": model_ids,
    }
    if upstream_map:
        result["upstream_map"] = upstream_map
    capabilities: dict[str, list[str]] = {}
    for model_id in model_ids:
        raw = upstream_map.get(model_id, model_id)
        found = measured.get(raw)
        if found is None:
            found = catalogue().vendor_model_capabilities(
                shim_name=target.shim_name,
                provider_type=ptype,
                provider_name=provider_name,
                model=raw,
            )
        if found is not None:
            capabilities[model_id] = found
    if capabilities:
        result["capabilities"] = capabilities
    return result, 200


async def discover_upstream_models(
    request: Any,
    provider_name: str,
    requested_type: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Fetch one provider's model list as ``(payload, status_code)``.

    Shared by the model-fetch route and vendor registration, which both read a
    provider's catalogue through the same transport, shim transform and error
    wording.  A failure is a payload with an ``error`` key and its status, not
    an HTTP exception, so a caller can report it beside what it wrote.

    Args:
        request: The admin request (its app supplies the services).
        provider_name: The runtime provider id.
        requested_type: The model type whose face dials, or ``None`` for the
            provider's identity lane.

    Returns:
        The response payload and its HTTP status code.
    """
    config = _get_gateway_config(request)
    if config is None:
        return {"error": "Gateway config not loaded"}, 500
    if provider_name not in config.providers:
        return {"error": f"Provider '{provider_name}' not found"}, 404

    ptype = config.provider_types.get(provider_name, "unknown")
    # A typed face can sit on another host and credential scope than the
    # provider's identity lane; its resolved ProviderInfo is what the listing
    # must dial (its base_url, headers and path resolver already fold in the
    # face block and shim).
    face_info = _listing_face_info(config, provider_name, requested_type)
    # A token_command provider whose initial fetch has not completed still
    # holds the pending sentinel.  Sending it would come back as an upstream
    # 401 that reads as "this provider may not support model listing", so
    # report the real state instead.  Asked of ``credentials_pending`` rather
    # than ``ready``: a provider that is merely cooling down can still list.
    if face_info.credentials_pending:
        return (
            {
                "error": (
                    "Provider is still starting up — its API key has not been "
                    "fetched yet. Retry in a moment."
                )
            },
            200,
        )

    # Model listing is a transport capability, not an HTTP-only admin feature.
    context = admin_context(request)
    list_models, error = _listing_transport(
        context, provider_name, requested_type, face_info
    )
    if error is not None:
        return error
    target, error = _listing_target(
        config, provider_name, requested_type, face_info, ptype
    )
    if error is not None:
        return error
    assert target is not None

    try:
        resp = await list_models(face_info, target.path, timeout=10.0)
    except Exception as exc:
        logger.warning("Failed to fetch models from %s: %s", provider_name, exc)
        return {"error": _format_connection_error(exc, target.url)}, 200
    error = _listing_error(resp, provider_name)
    if error is not None:
        return error
    return _listing_success(resp, provider_name, ptype, target, face_info)


async def fetch_upstream_models(
    request: Any, name: str | None = None, **kwargs: Any
) -> Response:
    """Fetch the model list from an upstream provider's /v1/models endpoint.

    Args:
        request: The admin request.
        name: The runtime provider id.  A group channel's id carries a slash,
            so its route passes the compiled id explicitly rather than through
            ``<name>``, which cannot match one.
    """
    provider_name = name or request.path_params["name"]
    payload, status = await discover_upstream_models(
        request, provider_name, _qp(request, "model_type")
    )
    return JSONResponse(payload, status_code=status)


async def check_routing_loops(request: Any) -> Response:
    """Return any detected routing loops in the current config."""
    config = admin_context(request).served_config()
    if config is None:
        return JSONResponse({"warnings": []})

    providers = {
        name: info.base_url
        for name, info in getattr(config, "providers", {}).items()
        if getattr(info, "base_url", None)
    }
    warnings = catalogue().detect_routing_loops(
        config.models,
        config.model_upstream_names,
        providers=providers,
        host=getattr(config, "host", "0.0.0.0"),
        port=getattr(config, "port", 8765),
    )
    return JSONResponse({"warnings": warnings})
