"""Background job routes: list, inspect, cancel, retry."""

from __future__ import annotations

from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import admin_context

from ._shared import _qp


def _manager(request: Any) -> Any:
    """The job manager, or ``None`` when this app has no persistence."""
    return admin_context(request).job_manager()


def _unavailable() -> Response:
    return JSONResponse(
        {"error": "Background jobs require persistence"}, status_code=400
    )


def _job_id(request: Any, kwargs: dict[str, Any]) -> str:
    return kwargs.get("job_id") or request.path_params["job_id"]


async def get_jobs(request: Any) -> Response:
    """List jobs newest first, with the active count for the tab badge."""
    manager = _manager(request)
    if manager is None:
        return _unavailable()
    try:
        limit = int(_qp(request, "limit", "50"))
        offset = int(_qp(request, "offset", "0"))
    except ValueError:
        return JSONResponse(
            {"error": "limit and offset must be integers"}, status_code=400
        )
    category = _qp(request, "category") or None
    if category not in (None, "requests", "ops"):
        return JSONResponse(
            {"error": "category must be requests or ops"}, status_code=400
        )
    status = _qp(request, "status") or None
    statuses: tuple[str, ...] | None = None
    # The board's "active" view is the two in-flight states; a comma-separated
    # list lets one page fetch both while its total still matches the filter.
    if status and "," in status:
        parts = tuple(part.strip() for part in status.split(",") if part.strip())
        if parts:
            statuses = parts
            status = None
    jobs, total = await manager.store.list_jobs(
        status=status,
        statuses=statuses,
        kind=_qp(request, "kind") or None,
        category=category,
        limit=max(1, min(limit, 200)),
        offset=max(0, offset),
    )
    return JSONResponse(
        {
            "jobs": [job.to_payload() for job in jobs],
            "total": total,
            "active": await manager.store.active_count(category=category),
        }
    )


async def get_job(request: Any, **kwargs: Any) -> Response:
    """Return one job, including its result or error."""
    manager = _manager(request)
    if manager is None:
        return _unavailable()
    job = await manager.store.get(_job_id(request, kwargs))
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return JSONResponse(job.to_payload())


async def cancel_job(request: Any, **kwargs: Any) -> Response:
    """Cancel a queued job, or ask a running one to stop at its checkpoint."""
    manager = _manager(request)
    if manager is None:
        return _unavailable()
    job_id = _job_id(request, kwargs)
    found, status = await manager.cancel(job_id)
    if not found:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    await admin_context(request).record_job_action(job_id, "cancelled")
    return JSONResponse({"ok": True, "status": status})


async def retry_job(request: Any, **kwargs: Any) -> Response:
    """Queue a failed job again from the start."""
    manager = _manager(request)
    if manager is None:
        return _unavailable()
    job_id = _job_id(request, kwargs)
    try:
        ok = await manager.store.retry(job_id)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    if not ok:
        return JSONResponse(
            {"error": "Only a failed job can be retried"}, status_code=409
        )
    manager.wake()
    await admin_context(request).record_job_action(job_id, "retried")
    return JSONResponse({"ok": True, "status": "queued"})
