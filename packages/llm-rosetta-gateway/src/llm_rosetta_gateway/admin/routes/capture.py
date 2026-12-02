"""In-memory content capture route handlers.

Provides admin API handlers for enabling/disabling content capture and
retrieving captured request/response flows.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import admin_context


async def get_capture_status(request: Any) -> Response:
    """Return current capture status."""
    state: Any = admin_context(request).capture_state()
    return JSONResponse(state.status())


async def enable_capture(request: Any) -> Response:
    """Enable content capture for the next N requests."""
    state: Any = admin_context(request).capture_state()
    try:
        body = request.json()
    except Exception:
        body = {}
    requests = int(body.get("requests", 5))
    requests = max(1, min(requests, 100))  # clamp to [1, 100]
    response = JSONResponse(state.enable(requests))
    await admin_context(request).record_capture_change("enabled", requests=requests)
    return response


async def disable_capture(request: Any) -> Response:
    """Disable content capture."""
    context = admin_context(request)
    state: Any = context.capture_state()
    response = JSONResponse(state.disable())
    await context.record_capture_change("disabled")
    return response


async def get_capture_results(request: Any) -> Response:
    """Return capture result summaries (no bodies)."""
    state: Any = admin_context(request).capture_state()
    summaries = [r.summary() for r in state.results]
    return JSONResponse({"results": summaries, "total": len(summaries)})


async def get_capture_result(request: Any, **kwargs: Any) -> Response:
    """Return a single capture result by index (full detail)."""
    state: Any = admin_context(request).capture_state()
    try:
        index = int(request.path_params["index"])
    except (ValueError, TypeError, KeyError):
        return JSONResponse({"error": "Invalid index"}, status_code=400)

    if index < 0 or index >= len(state.results):
        return JSONResponse({"error": "Index out of range"}, status_code=404)

    return JSONResponse(state.results[index].to_dict())


async def clear_capture_results(request: Any) -> Response:
    """Clear all capture results."""
    context = admin_context(request)
    state: Any = context.capture_state()
    cleared = len(state.results)
    state.clear_results()
    await context.record_capture_change("results_cleared", cleared=cleared)
    return JSONResponse({"ok": True})
