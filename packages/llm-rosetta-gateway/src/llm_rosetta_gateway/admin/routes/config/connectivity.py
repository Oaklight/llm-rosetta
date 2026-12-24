"""Outbound connectivity exposure: status, config save, start and stop.

The exposure is the gateway listener made reachable through a tunnel.  It
reaches the admin panel as well as the API, so the admission rules require a
strong admin password and protected API; the same rules guard startup and
every action here.  A save goes through ``config_mutate`` and the live manager
is restarted, so the panel shows the actual exposure state without a process
restart.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import admin_context

from .._shared import config_mutate, parse_json_body


async def get_connectivity(request: Any) -> Response:
    """Return exposure status, the safe config view and refusal reasons."""
    return JSONResponse(admin_context(request).connectivity_view())


async def put_connectivity(request: Any) -> Response:
    """Save the ``connectivity`` section and apply it to the live manager."""
    body, err = parse_json_body(request)
    if err:
        return err
    if not isinstance(body, dict):
        return JSONResponse({"error": "The body must be an object"}, status_code=400)
    ctx = admin_context(request)
    try:
        normalized = ctx.validate_connectivity_section(body)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)

    async with config_mutate(request) as mutation:
        if mutation.error:
            return mutation.error
        if normalized is None:
            mutation.data.pop("connectivity", None)
        else:
            mutation.data["connectivity"] = normalized
        mutation.commit()
    if mutation.error:
        return mutation.error

    try:
        view = await ctx.connectivity_apply()
    except ValueError as exc:
        return JSONResponse(
            {"error": str(exc), "saved": True, "reloaded": True}, status_code=400
        )
    except RuntimeError as exc:
        return JSONResponse(
            {"error": str(exc), "saved": True, "reloaded": True}, status_code=502
        )
    return JSONResponse({"ok": True, **view})


async def post_connectivity_start(request: Any) -> Response:
    """Start exposure from the configured provider."""
    try:
        view = await admin_context(request).connectivity_start()
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    return JSONResponse({"ok": True, **view})


async def post_connectivity_stop(request: Any) -> Response:
    """Stop exposure without changing the config."""
    try:
        view = await admin_context(request).connectivity_stop()
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    return JSONResponse({"ok": True, **view})


async def post_connectivity_install_cloudflared(request: Any) -> Response:
    """Install or update the pinned cloudflared release."""
    try:
        view = await admin_context(request).connectivity_install_cloudflared()
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    return JSONResponse({"ok": True, **view})
