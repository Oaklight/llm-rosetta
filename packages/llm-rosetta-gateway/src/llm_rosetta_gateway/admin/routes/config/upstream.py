"""Upstream model discovery and bulk add, plus routing-loop checks."""

from __future__ import annotations

import json
import logging
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import admin_context, catalogue
from llm_rosetta.api import get_model_list_transform, get_shim

from .._shared import (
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
    config = _get_gateway_config(request)
    if config is None:
        return JSONResponse({"error": "Gateway config not loaded"}, status_code=500)

    if provider_name not in config.providers:
        return JSONResponse(
            {"error": f"Provider '{provider_name}' not found"}, status_code=404
        )

    pinfo = config.providers[provider_name]
    ptype = config.provider_types.get(provider_name, "unknown")

    # A token_command provider whose initial fetch has not completed still
    # holds the pending sentinel.  Sending it would come back as an upstream
    # 401 that reads as "this provider may not support model listing", so
    # report the real state instead.  Asked of ``credentials_pending`` rather
    # than ``ready``: a provider that is merely cooling down can still list.
    if pinfo.credentials_pending:
        return JSONResponse(
            {
                "error": (
                    "Provider is still starting up — its API key has not been "
                    "fetched yet. Retry in a moment."
                )
            }
        )

    # Model listing is a transport capability, not an HTTP-only admin
    # feature.  The route asks the provider's lane for it, so HTTP and a
    # process lane take the same path; a lane that cannot list says so in its
    # own answer.
    transport = admin_context(request).transport_for(provider_name)
    if transport is None:
        return JSONResponse(
            {"error": admin_context(request).missing_lane_message(provider_name)}
        )
    list_models = getattr(transport, "list_models", None)
    if not callable(list_models):
        lane = admin_context(request).provider_transport_name(pinfo)
        return JSONResponse(
            {
                "error": (
                    f"Provider '{provider_name}' is served over {lane!r}, "
                    "which has no model list. Ask the local agent for its "
                    "models and add them to the gateway config by hand."
                )
            }
        )

    # Explicit ``models_path`` in the provider config takes precedence
    # (e.g. ``/v1/models`` for Jina).  A lane may ignore the URL and read its
    # own catalogue; the HTTP lane appends it to ``base_url``.
    raw_cfg = getattr(config, "_raw_providers", {}).get(provider_name, {})
    explicit_path = _resolve_models_path(raw_cfg, config, provider_name)
    path = explicit_path or catalogue().default_models_path(ptype)
    models_url = (
        path if path.startswith(("https://", "http://")) else f"{pinfo.base_url}{path}"
    )

    try:
        resp = await list_models(pinfo, path, timeout=10.0)
    except Exception as exc:
        logger.warning("Failed to fetch models from %s: %s", provider_name, exc)
        msg = _format_connection_error(exc, models_url)
        return JSONResponse({"error": msg})  # 200 so reverse proxies don't intercept

    if resp.status_code >= 400:
        logger.warning(
            "Upstream %s returned %d for model listing", provider_name, resp.status_code
        )
        return JSONResponse(
            {
                "error": (
                    f"Upstream returned HTTP {resp.status_code}. "
                    "This provider may not support model listing."
                ),
            },
        )

    try:
        body = (
            resp.body if resp.body is not None else json.loads(resp.raw_content or b"")
        )
    except Exception:
        return JSONResponse(
            {"error": "Upstream returned non-JSON response"},
        )

    # Resolve model_id_field from shim (e.g. "internal_id" instead of "model")
    shim_name = config.provider_shim_names.get(provider_name)
    shim = get_shim(shim_name) if shim_name else None
    id_field = (
        shim.connection.model_id_field
        if shim and shim.connection.model_id_field
        else None
    )

    model_ids, upstream_map = _extract_model_ids(body, ptype, shim_name, id_field)

    result: dict[str, Any] = {
        "provider": provider_name,
        "api_standard": ptype,
        "models": model_ids,
    }
    if upstream_map:
        result["upstream_map"] = upstream_map
    return JSONResponse(result)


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
