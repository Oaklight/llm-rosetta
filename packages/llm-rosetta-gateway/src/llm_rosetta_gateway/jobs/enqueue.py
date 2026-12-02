"""From an admin request to a job and the ranges it hides.

Two rules live here, and nowhere else:

* **Enqueue is the moment the operator's view changes.**  The hidden ranges are
  computed from the same bounds the handler will delete by, so "what I can see"
  and "what the job is about to remove" cannot drift while the job waits.
* **The payload carries those bounds.**  A cleanup computes its cutoff once,
  here, and the handler uses the payload's value; recomputing it at run time
  would hide up to the enqueue time and delete up to the run time, leaving rows
  invisible in between.

Dedupe keys are per operation: a second click while the first is queued returns
the running job instead of stacking another one.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any

from .model import (
    JOB_QUEUED,
    PRIORITY_DEFAULT,
    PRIORITY_INTERACTIVE,
    PRIORITY_MAINTENANCE,
    Job,
)

CLEAR_KIND = "data.clear"
CLEANUP_KIND = "data.cleanup"
TRIM_KIND = "data.trim"
VACUUM_KIND = "data.vacuum"
REBUILD_KIND = "data.rebuild"
DELETE_DUMPS_KIND = "data.delete_dumps"
BACKFILL_KIND = "data.backfill"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _age_cutoff(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


async def enqueue_clear(manager: Any, table: str, *, source: str = "admin") -> Job:
    """Hide *table* up to the enqueue instant and queue its deletion.

    The cutoff is recorded in the payload, and the handler deletes by it.  A
    clear therefore removes exactly the rows it hid: a row written while the
    job waited, or between a cancel and a Retry, stays visible and survives.
    A second click while the first clear is still queued is the same request
    with a later cutoff, so it extends that job's window; once the job is
    running its cutoff stands.
    """
    end = _now()
    job = await manager.enqueue(
        CLEAR_KIND,
        {"table": table, "source": source, "end": end},
        priority=PRIORITY_INTERACTIVE,
        dedupe_key=f"clear:{table}",
        hidden_ranges=[(table, "", end)],
    )
    previous = job.payload.get("end")
    if not isinstance(previous, str) and job.status == JOB_QUEUED:
        # A legacy payload has no cutoff; its range row still knows the bound.
        previous = await manager.store.hidden_end(job.id, table)
    if (
        job.status == JOB_QUEUED
        and job.payload.get("table") == table
        and isinstance(previous, str)
        and previous < end
        and await manager.store.extend_clear_window(job.id, table=table, end=end)
    ):
        return await manager.store.get(job.id) or job
    return job


async def enqueue_cleanup(
    manager: Any,
    *,
    mode: str,
    tables: tuple[str, ...],
    max_age_days: int | None = None,
    before: str | None = None,
    start: str | None = None,
    end: str | None = None,
    source: str = "admin",
) -> Job:
    """Hide the rows a cleanup will remove and queue the removal.

    ``mode`` is ``age`` (older than *max_age_days*), ``before`` (older than
    *before*) or ``range`` (``[start, end)``).
    """
    payload: dict[str, Any] = {
        "mode": mode,
        "tables": list(tables),
        "source": source,
    }
    if mode == "age":
        days = max_age_days or 90
        cutoff = _age_cutoff(days)
        payload.update(max_age_days=days, cutoff=cutoff)
        ranges = [(table, "", cutoff) for table in tables]
        key = f"cleanup:age:{days}:{','.join(tables)}"
    elif mode == "before":
        payload["before"] = before
        ranges = [(table, "", before or "") for table in tables]
        key = f"cleanup:before:{before}:{','.join(tables)}"
    elif mode == "range":
        payload.update(start=start, end=end)
        ranges = [(table, start or "", end or "") for table in tables]
        key = f"cleanup:range:{start}:{end}:{','.join(tables)}"
    else:
        raise ValueError(f"unknown cleanup mode {mode!r}")

    return await manager.enqueue(
        CLEANUP_KIND,
        payload,
        priority=PRIORITY_INTERACTIVE,
        dedupe_key=key,
        hidden_ranges=ranges,
    )


async def enqueue_trim(manager: Any, *, source: str = "admin") -> Job:
    """Queue a trim to the retention caps.

    No range is hidden: the target set is not one time window — ops_log trims
    informational and warning rows to two different caps — and the operation
    is disk maintenance rather than a data loss the operator asked for.
    """
    return await manager.enqueue(
        TRIM_KIND,
        {"source": source},
        priority=PRIORITY_DEFAULT,
        dedupe_key="trim",
    )


async def enqueue_vacuum(manager: Any, *, source: str = "admin") -> Job:
    """Queue a VACUUM.  It cannot be preempted once started, so it runs last."""
    return await manager.enqueue(
        VACUUM_KIND,
        {"source": source},
        priority=PRIORITY_MAINTENANCE,
        dedupe_key="vacuum",
    )


async def enqueue_rebuild(manager: Any, *, source: str = "admin") -> Job:
    """Queue a counter rebuild from the visible log."""
    return await manager.enqueue(
        REBUILD_KIND,
        {"source": source},
        priority=PRIORITY_MAINTENANCE,
        dedupe_key="rebuild",
    )


async def enqueue_delete_dumps(manager: Any, ids: Any, *, source: str = "admin") -> Job:
    """Queue the deletion of the selected error dumps.

    The selection is an arbitrary id set, which the time-range store cannot
    express, so this job hides no range: the panel removes the rows from its
    own view and the worker deletes them within seconds.  The dedupe key is the
    id set itself, so clicking the same selection twice while the first job is
    active returns that job instead of queueing a duplicate; a different
    selection is a new job.
    """
    ordered = sorted({str(dump_id) for dump_id in ids})
    digest = hashlib.sha1(",".join(ordered).encode("utf-8")).hexdigest()
    return await manager.enqueue(
        DELETE_DUMPS_KIND,
        {"ids": ordered, "source": source},
        priority=PRIORITY_INTERACTIVE,
        dedupe_key=f"delete_dumps:{digest}",
    )


async def enqueue_backfill(manager: Any, step: str, *, source: str = "admin") -> Job:
    """Queue one maintenance step as a manual repair.

    The steps are idempotent — each one's own ``WHERE`` stops it matching once
    it has run — which is what makes a re-run safe to queue at any time.  The
    payload carries the step name, and the worker resolves it through the same
    registry the startup pass runs, so the two paths cannot drift.

    One active job per step: a second click while the first is queued or
    running returns that job instead of stacking another full scan behind it.
    """
    return await manager.enqueue(
        BACKFILL_KIND,
        {"step": step, "source": source},
        priority=PRIORITY_INTERACTIVE,
        dedupe_key=f"backfill:{step}",
    )
