"""The data-mutation handlers: physical work for the destructive operations.

Each handler runs the matching :mod:`~llm_rosetta_gateway.ops.data` class with
its self as the job context, so the audit record, its event type and its
message stay exactly what the inline path wrote; only the scheduling changed.

The handlers are built from an ops context rather than importing one, because
the context is per-app state (stores, metrics, the ops log) and a module-level
singleton would tie two apps — or a test and the app — to one another.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from ..registry import Handler


def data_handlers(
    ops_ctx: Any,
    *,
    backfill_runner: Callable[[str], Awaitable[Any]] | None = None,
) -> dict[str, Handler]:
    """Bind the data operations to *ops_ctx* and return kind -> handler.

    Args:
        ops_ctx: The app's ops context; supplies the stores and the audit log.
        backfill_runner: Runs one maintenance step by name through the app's
            maintenance registries.  It is injected rather than imported so
            ``jobs`` keeps no dependency on ``app`` — and so a deployment or a
            test can bind the same handler to a different registry.
    """
    from ...ops.data import (
        OpsBackfillStep,
        OpsCleanupData,
        OpsClearData,
        OpsClearOpsLog,
        OpsDeleteErrorDumps,
        OpsRebuildMetrics,
        OpsTrimData,
        OpsVacuum,
    )

    async def clear(ctx: Any) -> dict[str, Any]:
        table = ctx.job.payload.get("table", "request_log")
        end = ctx.job.payload.get("end")
        if end is None:
            end = await ctx.hidden_end(table)
        if table == "ops_log":
            return await OpsClearOpsLog(ops_ctx, job=ctx, end=end).execute()
        return await OpsClearData(ops_ctx, table=table, job=ctx, end=end).execute()

    async def cleanup(ctx: Any) -> dict[str, Any]:
        payload = ctx.job.payload
        return await OpsCleanupData(
            ops_ctx,
            mode=payload.get("mode", "age"),
            tables=tuple(payload.get("tables") or ()),
            max_age_days=payload.get("max_age_days"),
            before=payload.get("before"),
            start=payload.get("start"),
            end=payload.get("end"),
            cutoff=payload.get("cutoff"),
            job=ctx,
            # The weekly sweep runs unattended; a VACUUM would hold the
            # request-log writer for its whole run.
            allow_vacuum=payload.get("source") != "periodic",
        ).execute()

    async def trim(ctx: Any) -> dict[str, Any]:
        return await OpsTrimData(ops_ctx, job=ctx).execute()

    async def vacuum(ctx: Any) -> dict[str, Any]:
        return await OpsVacuum(ops_ctx, job=ctx).execute()

    async def rebuild(ctx: Any) -> dict[str, Any]:
        return await OpsRebuildMetrics(ops_ctx, job=ctx).execute()

    async def delete_dumps(ctx: Any) -> dict[str, Any]:
        return await OpsDeleteErrorDumps(
            ops_ctx, ids=ctx.job.payload.get("ids") or (), job=ctx
        ).execute()

    async def backfill(ctx: Any) -> dict[str, Any]:
        step = ctx.job.payload.get("step")
        if not isinstance(step, str) or not step:
            raise ValueError("data.backfill payload carries no step name")
        if backfill_runner is None:
            raise RuntimeError("no maintenance runner is bound to this manager")
        # The step API produces one number at the end (``StepResult.changed``),
        # so the job reports a single unit: there is nothing inside the step
        # to count, and a percentage would be invented.  Cancellation is
        # therefore between steps, not inside one — the call below runs to
        # completion before the next checkpoint.
        await ctx.progress(0, total=1, unit="step")
        await ctx.checkpoint()
        result = await OpsBackfillStep(
            ops_ctx, step=step, runner=backfill_runner
        ).execute()
        await ctx.checkpoint()
        await ctx.progress(1, total=1, unit="step")
        return {
            "step": step,
            "store": result.store,
            "changed": result.changed,
            "seconds": round(result.seconds, 3),
        }

    return {
        "data.clear": clear,
        "data.cleanup": cleanup,
        "data.trim": trim,
        "data.vacuum": vacuum,
        "data.rebuild": rebuild,
        "data.delete_dumps": delete_dumps,
        "data.backfill": backfill,
    }
