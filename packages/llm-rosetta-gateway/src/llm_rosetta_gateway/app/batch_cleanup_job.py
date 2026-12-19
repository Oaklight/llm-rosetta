"""The handler that purges expired batch results (#2000).

A batch result is written once and kept for its dialect's retention window.
The expiry is written on each file, so the purge is a scan and not a query:
files past their deadline are removed, and a client job whose retention has
passed loses its mapping row and its item rows with it.  That last step is
what makes an expired batch answer ``404`` instead of materializing again
from rows that should no longer exist.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

from ..jobs.model import BATCH_CLEANUP_KIND
from ..jobs.registry import Handler


def _cutoff(days: int) -> str:
    """The ISO instant *days* before now."""
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


async def run_cleanup(app: Any) -> dict[str, Any]:
    """Purge expired result files, then expired finished client jobs.

    Returns:
        How many files and how many job rows were removed.
    """
    from .batch_cross_routes import file_store, job_store

    results = app.gateway_config.batch.results
    files = file_store(app)
    removed_files = files.purge_expired(
        int(time.time()), default_ttl_days=results.ttl_days
    )
    jobs = job_store(app)
    removed_jobs = await jobs.purge_expired(
        lambda dialect: _cutoff(results.ttl_for(dialect))
    )
    return {"files": removed_files, "jobs": removed_jobs}


def batch_cleanup_handlers(app: Any) -> dict[str, Handler]:
    """Bind the expired-result purge to *app* and return kind -> handler."""

    async def cleanup(_ctx: Any) -> dict[str, Any]:
        return await run_cleanup(app)

    return {BATCH_CLEANUP_KIND: cleanup}
