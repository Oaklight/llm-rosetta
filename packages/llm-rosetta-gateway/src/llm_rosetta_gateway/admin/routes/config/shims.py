"""Shim tuning: disabled names, cache knobs, reload and update checks."""

from __future__ import annotations

import logging
import time
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response

from ....admin_api import admin_context, catalogue
from .._shared import (
    _get_config_io,
    _install_shim_report,
    _get_config_path,
    _reload_gateway_config,
    config_mutate,
    parse_json_body,
)

logger = logging.getLogger("llm-rosetta-gateway")


def _shim_status_payload(request: Any) -> dict[str, Any]:
    """Return the last shim-source report as a JSON-safe dict."""
    report = admin_context(request).shim_source_report()
    if report is None:
        return {
            "sources": [],
            "total_shims": 0,
            "rebuilt_at": 0.0,
            "failure_count": 0,
        }
    return report.to_dict()


def _validate_shim_sources_body(
    body: dict[str, Any], config_path: str
) -> Response | None:
    """Validate a shim-tuning PUT body; return an error response, or ``None``.

    This route owns only the knobs that regulate a loaded shim.  Sources and
    install selectors belong to ``extensions``; a body carrying one is refused
    rather than silently writing to the wrong section.  The knobs are checked
    with the same parser the loader uses, so a bad value cannot land on disk.
    """
    extra = set(body) - {"disabled", "cache_dir", "remote_ttl", "strict"}
    if extra:
        return JSONResponse(
            {
                "error": "'sources' and 'install' belong to "
                "'/admin/api/config/extensions'; this route only writes shim "
                "tuning and 'shims.disabled'",
                "reason": "bad_body",
            },
            status_code=400,
        )
    disabled = body.get("disabled")
    if disabled is not None and (
        not isinstance(disabled, list) or any(not isinstance(n, str) for n in disabled)
    ):
        return JSONResponse(
            {"error": "'disabled' must be an array of shim names"}, status_code=400
        )
    try:
        catalogue().resolve_source_config({}, config_path, shims_section=body)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return None


def _merge_shim_sources_body(
    section: dict[str, Any], body: dict[str, Any]
) -> dict[str, Any]:
    """Merge a validated PUT body into the ``shims`` section.

    A key absent from *body* is left alone; a present ``null`` clears an
    optional knob.  Empty sub-keys are dropped so the section stays tidy.
    Sources and install selectors are never written here: they live in the
    ``extensions`` section and are edited through their own route.
    """
    for key in ("disabled",):
        if body.get(key) is not None:
            section[key] = body[key]
    for key, empty in (
        ("cache_dir", ""),
        ("remote_ttl", None),
        ("strict", False),
    ):
        if key not in body:
            continue
        value = body[key]
        if value is None or value == empty:
            section.pop(key, None)
        else:
            section[key] = value
    for key in ("disabled", "cache_dir"):
        if key in section and not section[key]:
            section.pop(key)
    return section


async def put_shim_sources(request: Any) -> Response:
    """Update shim tuning and ``shims.disabled`` (not sources or installs)."""
    body, err = parse_json_body(request)
    if err:
        return err
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    validation_error = _validate_shim_sources_body(body, _get_config_path(request))
    if validation_error is not None:
        return validation_error

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error

        section = ctx.data.get("shims")
        if not isinstance(section, dict):
            section = {}
        section = _merge_shim_sources_body(section, body)
        if section:
            ctx.data["shims"] = section
        else:
            ctx.data.pop("shims", None)

        ctx.commit()

    if ctx.error:
        return ctx.error

    return JSONResponse(
        {
            "ok": True,
            "shims": ctx.data.get("shims", {}),
            "status": _shim_status_payload(request),
        }
    )


async def _refetch_and_reload(
    request: Any, config_path: str
) -> tuple[Response | None, Any]:
    """Re-fetch every remote source, then rebuild the config.

    A forced refetch is real network I/O, so it runs off the event loop (as
    the normal reload path does) instead of blocking every in-flight request.

    Args:
        request: The admin request.
        config_path: The config file the sources are declared in.

    Returns:
        ``(error_response, None)`` when a step failed, else ``(None, config)``
        with the rebuilt gateway config.
    """
    import asyncio
    import functools

    raw = _get_config_io(request).load_raw(config_path)
    try:
        loop = asyncio.get_running_loop()
        report = await loop.run_in_executor(
            None,
            functools.partial(
                catalogue().apply_shim_sources, raw, config_path, force_refresh=True
            ),
        )
    except Exception as exc:
        return JSONResponse(
            {"error": f"Shim reload failed: {exc}"}, status_code=500
        ), None
    _install_shim_report(request, report, catalogue().shims_signature(raw))

    try:
        new_config = await _reload_gateway_config(
            request, config_path, force_shims=True
        )
    except Exception as exc:
        return JSONResponse(
            {"error": f"Shim reload failed: {exc}"}, status_code=500
        ), None
    return None, new_config


async def post_shims_reload(request: Any) -> Response:
    """Re-apply the declared shim sources.

    An optional ``{"refresh": "always"}`` body forces every remote to be
    re-fetched, bypassing its cache and refresh mode.
    """
    body, _err = parse_json_body(request)
    force_refresh = isinstance(body, dict) and body.get("refresh") == "always"
    config_path = _get_config_path(request)

    if force_refresh:
        failure, new_config = await _refetch_and_reload(request, config_path)
        if failure is not None:
            return failure
    else:
        try:
            new_config = await _reload_gateway_config(
                request, config_path, force_shims=True
            )
        except Exception as exc:
            return JSONResponse(
                {"error": f"Shim reload failed: {exc}"}, status_code=500
            )

    return JSONResponse(
        {
            "ok": True,
            "status": _shim_status_payload(request),
            "provider_warnings": admin_context(request).provider_validation_warnings(),
            "providers": list(new_config.providers.keys()),
        }
    )


#: How long a check-updates answer is reused.  One GitHub API call per remote
#: source is cheap but not free: unauthenticated callers get 60 per hour per
#: address, and the settings pane asks on every open.
UPDATE_CHECK_TTL = 300.0


async def post_shims_check_updates(request: Any) -> Response:
    """Report whether each remote source's repository has moved past its pin.

    A remote is pinned to the commit it was fetched at, so this is one HEAD
    lookup per source.  The answer is cached on the app for
    :data:`UPDATE_CHECK_TTL`; ``{"refresh": true}`` forces a new round of
    lookups (the panel's *Check now*).  A source whose head cannot be read
    carries the error and no verdict, so a rate limit reads as "unknown"
    rather than "up to date".
    """
    report = admin_context(request).shim_source_report()
    if report is None:
        return JSONResponse({"sources": [], "checked_at": 0.0})

    body, _err = parse_json_body(request)
    force = isinstance(body, dict) and bool(body.get("refresh"))
    cached = admin_context(request).shim_update_check()
    now = time.time()
    if not force and isinstance(cached, dict):
        checked_at = cached.get("checked_at") or 0.0
        if now - float(checked_at) < UPDATE_CHECK_TTL:
            return JSONResponse(cached)

    import asyncio
    import functools

    # The check rides the same transport as the fetch it describes: a
    # deployment that reaches GitHub only through server.proxy would otherwise
    # read "Check failed" on every badge while its shims load fine.
    config = admin_context(request).served_config()
    proxy = getattr(config, "proxy", None)

    loop = asyncio.get_running_loop()
    entries = await loop.run_in_executor(
        None, functools.partial(catalogue().check_source_updates, report, proxy=proxy)
    )
    payload = {"sources": entries, "checked_at": now}
    admin_context(request).set_shim_update_check(payload)
    return JSONResponse(payload)


async def reload_config(request: Any) -> Response:
    """Force hot-reload of the config from disk."""
    config_path = _get_config_path(request)

    try:
        new_config = await _reload_gateway_config(request, config_path)
    except Exception as exc:
        return JSONResponse({"error": f"Reload failed: {exc}"}, status_code=500)

    return JSONResponse(
        {
            "ok": True,
            "providers": list(new_config.providers.keys()),
            "models": list(new_config.models),
            "provider_warnings": admin_context(request).provider_validation_warnings(),
        }
    )
