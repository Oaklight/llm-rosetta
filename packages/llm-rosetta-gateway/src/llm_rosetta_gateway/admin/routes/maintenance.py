"""The maintenance surface: what the deferred steps did, and re-running one.

The five repairs that run after the socket is open each report a
:class:`~llm_rosetta_gateway.observability.maintenance.StepResult` — what changed, how
long it took, and why it failed if it did — and those results are what this
serves, so "did the backfills run" is a request rather than a log search.

A re-run runs on the job envelope, not inline: a repair over a large store
blocks the admin request for seconds to minutes, leaves no progress and cannot
be cancelled.  All three ``POST`` routes therefore enqueue a ``data.backfill``
job and answer ``202`` with the job the Jobs board will show.  The two
single-purpose routes that predate this surface
(``/admin/api/keys/backfill-last-used`` and
``/admin/api/error-dumps/backfill-log-ids``) name a step rather than take one;
they used to answer ``{"updated": n}`` because the panel's buttons read that
field, which a queued job cannot know yet — the buttons now read the job id
and refresh when it finishes.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from ...admin_api import admin_context


def _result_payload(result: Any) -> dict[str, Any]:
    return {
        "name": result.name,
        "store": result.store,
        "ok": result.ok,
        "changed": result.changed,
        "seconds": round(result.seconds, 3),
        "error": result.error,
    }


def _step_payload(registry: Any, name: str) -> dict[str, Any]:
    """One step as the surface reports it, run or not."""
    step = next(step for step in registry.steps if step.name == name)
    payload: dict[str, Any] = {
        "name": step.name,
        "description": step.description,
        "store": step.store,
        "ran": False,
    }
    for result in registry.results:
        if result.name == name:
            payload.update(_result_payload(result))
            payload["ran"] = True
    return payload


def _accepted(job: Any) -> Response:
    """The 202 a queued step returns, with the job the board will show."""
    return JSONResponse(
        {"ok": True, "accepted": True, "job_id": job.id, "job": job.to_payload()},
        status_code=202,
    )


_LOAD_TIME = (
    "'{name}' runs when a config is loaded, not on demand: its result belongs "
    "to the document that was read"
)


def _refusal(
    ctx: Any,
    manager: Any,
    name: str,
    *,
    unknown_status: int,
    unknown_message: str,
) -> Response | None:
    """The answer that keeps *name* from being queued, or ``None`` to queue it.

    Checked in the order an operator can act on: a name no registry owns is
    not found; a load-time step would correct the document a previous load
    read; with no persistence there is no worker to queue on.
    """
    is_load_time = ctx.step_is_load_time(name)
    if is_load_time is None:
        return JSONResponse({"error": unknown_message}, status_code=unknown_status)
    if is_load_time:
        return JSONResponse({"error": _LOAD_TIME.format(name=name)}, status_code=409)
    if manager is None:
        return JSONResponse({"error": "No persistence configured"}, status_code=400)
    return None


async def get_maintenance(request: Any, **kwargs: Any) -> Response:
    """What every step of every registry did, with the ones that never ran marked.

    One surface for all of them — the schema of each store, the repairs that run
    after startup, and the steps that correct a config as it loads — which is
    what the epic meant by not having to know which mechanism lives where.
    """
    return JSONResponse(
        {
            "registries": [
                {
                    "name": registry.name,
                    "policy": registry.policy.value,
                    "steps": [
                        _step_payload(registry, step.name) for step in registry.steps
                    ],
                }
                for registry in admin_context(request).maintenance_registries()
            ],
        }
    )


async def post_maintenance_run(request: Any, **kwargs: Any) -> Response:
    """Queue one deferred step by name.

    Deferred steps are the ones that are safe to repeat — each one's own
    ``WHERE`` clause stops it matching once it has run, which is what makes the
    idempotence property assertable — so re-running one is always allowed.  It
    runs on the job envelope so the request does not wait for it: the answer is
    the queued job, and the step's result is on the board when it finishes.
    """
    name = kwargs.get("name") or request.path_params["name"]
    ctx = admin_context(request)
    manager = ctx.job_manager()
    refusal = _refusal(
        ctx,
        manager,
        name,
        unknown_status=404,
        unknown_message=f"No maintenance step named '{name}'",
    )
    if refusal is not None:
        return refusal
    return _accepted(await ctx.enqueue_backfill(manager, name))


async def backfill_keys_last_used(request: Any, **kwargs: Any) -> Response:
    """The keys tab's button: queue the key step and answer with its job."""
    ctx = admin_context(request)
    manager = ctx.job_manager()
    if manager is None:
        return JSONResponse({"error": "No persistence configured"}, status_code=400)
    refusal = _refusal(
        ctx,
        manager,
        "api_keys.backfill_last_used",
        unknown_status=400,
        unknown_message="No key store configured",
    )
    if refusal is not None:
        return refusal
    return _accepted(await ctx.enqueue_backfill(manager, "api_keys.backfill_last_used"))


async def backfill_dump_log_ids(request: Any, **kwargs: Any) -> Response:
    """The logs tab's button: queue the dump step and answer with its job."""
    ctx = admin_context(request)
    manager = ctx.job_manager()
    if manager is None:
        return JSONResponse({"error": "No persistence configured"}, status_code=400)
    refusal = _refusal(
        ctx,
        manager,
        "error_dumps.backfill_log_ids",
        unknown_status=400,
        unknown_message="No persistence configured",
    )
    if refusal is not None:
        return refusal
    return _accepted(
        await ctx.enqueue_backfill(manager, "error_dumps.backfill_log_ids")
    )
