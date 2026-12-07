"""Periodic background tasks: token rotation, cleanup and metric flush."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    pass

from llm_rosetta_gateway._vendor.httpserver import (
    App,
)

from ..observability.logging import get_logger
from ..ops import OpsContext, OpsGatewayShutdown


logger = get_logger()

_DEFAULT_TOKEN_ROTATE_SECONDS = 15 * 60


async def _periodic_token_rotation(app: App) -> None:
    """Periodically rotate the internal token in the background."""
    config = getattr(app, "gateway_config", None)
    interval = _DEFAULT_TOKEN_ROTATE_SECONDS
    if config is not None:
        interval = getattr(config, "token_rotate_seconds", 0) or interval
    while True:
        await asyncio.sleep(interval)
        auth_state = getattr(app, "auth_state", None)
        if auth_state is None:
            continue
        auth_state.rotate_internal_token()
        app.internal_token = auth_state.internal_token  # type: ignore
        logger.debug("Background token rotation completed")


_FLUSH_METRICS_INTERVAL = 30  # seconds


_SWEEP_INTERVAL = 60  # seconds


async def _periodic_sweep(app: App) -> None:
    """Periodically let each transport give back what nobody is using.

    A transport that holds upstream state — the ACP lane's agent sessions —
    expires it on its own schedule, but only when a request arrives.  An idle
    gateway would otherwise keep every such session alive until traffic came
    back, which is exactly when nobody is there to notice the cost.  A
    transport without a ``sweep`` has nothing to give back and is skipped.
    """
    while True:
        await asyncio.sleep(_SWEEP_INTERVAL)
        transports = dict(getattr(app, "transports", {}) or {})
        for transport in transports.values():
            sweep = getattr(transport, "sweep", None)
            if sweep is None:
                continue
            try:
                await sweep()
            except Exception as exc:  # noqa: BLE001 - a sweep must not die
                logger.warning("Periodic transport sweep failed: %s", exc)


_CLEANUP_INTERVAL = 7 * 24 * 3600  # weekly


_CLEANUP_INITIAL_DELAY = 120  # seconds


async def _periodic_cleanup(app: App) -> None:
    """Periodically queue a cleanup of records older than max_age_days.

    The work itself is a job: it hides its ranges, deletes in batches and
    reports progress on the board, instead of running a multi-second delete
    inside this loop where nothing can see it.
    """
    await asyncio.sleep(_CLEANUP_INITIAL_DELAY)
    while True:
        try:
            jobs = getattr(app, "jobs", None)
            config = getattr(app, "gateway_config", None)
            if jobs is not None and config is not None:
                from ..jobs.enqueue import CLEANUP_KIND, enqueue_cleanup
                from ..jobs.model import JOB_SUCCEEDED

                raw_cfg = getattr(config, "_raw", {})
                server = raw_cfg.get("server", {}) if isinstance(raw_cfg, dict) else {}
                rl_age = int((server.get("request_log") or {}).get("max_age_days", 90))
                ol_age = int((server.get("ops_log") or {}).get("max_age_days", 90))

                # The two ages can differ, and then this task queues two
                # passes over different table sets.  Ask per set: one success
                # must not answer for the other, or a failed ops-log sweep is
                # deferred for a week by the request-log pass.
                passes: list[tuple[tuple[str, ...], int]] = [
                    (("request_log", "error_dumps"), rl_age)
                ]
                if ol_age != rl_age:
                    passes.append((("ops_log",), ol_age))

                # The jobs table outlives this task.  Without this check every
                # restart queues another cleanup two minutes later, however
                # recently the last one finished.  Only a *successful periodic*
                # pass counts: a failed or cancelled one did not do the work,
                # and a small manual range delete is not the weekly sweep.
                # Sleep the remainder of the interval rather than a whole one,
                # so a wake that lands milliseconds early is not doubled.
                # Wake at the earliest due pass and rerun both; rerunning the
                # other pass early is harmless and keeps the schedule simple.
                waits: list[float] = []
                for tables, _ in passes:
                    last = await jobs.store.last_job_at(
                        CLEANUP_KIND,
                        status=JOB_SUCCEEDED,
                        source="periodic",
                        tables=tables,
                    )
                    if last is None:
                        waits.append(0.0)
                        continue
                    try:
                        due = datetime.fromisoformat(last) + timedelta(
                            seconds=_CLEANUP_INTERVAL
                        )
                    except ValueError:
                        waits.append(0.0)
                        continue
                    waits.append((due - datetime.now(timezone.utc)).total_seconds())

                wait = min(waits)
                if wait > 0:
                    logger.debug("Periodic cleanup deferred for %.0fs", wait)
                    await asyncio.sleep(wait)
                    continue

                queued = None
                for tables, age in passes:
                    queued = await enqueue_cleanup(
                        jobs,
                        mode="age",
                        tables=tables,
                        max_age_days=age,
                        source="periodic",
                    )
                assert queued is not None  # passes is never empty
                logger.info("Periodic cleanup queued as job %s", queued.id)
        except Exception as exc:
            logger.warning("Periodic cleanup failed: %s", exc)
        await asyncio.sleep(_CLEANUP_INTERVAL)


_BATCH_CLEANUP_INITIAL_DELAY = 300  # seconds

#: How long a disabled purge waits before asking again; the setting may change
#: on a hot reload, so this is a poll, not a shutdown.
_BATCH_CLEANUP_DISABLED_POLL = 3600


async def _periodic_batch_cleanup(app: App) -> None:
    """Queue the purge of expired batch results (#2000).

    The job row survives a restart, so the schedule is anchored on the last
    successful periodic pass rather than on this process's lifetime.  A
    failed or cancelled pass does not count, and the sleep is the remainder
    of the interval, so a wake that lands milliseconds early cannot double
    the gap.
    """
    await asyncio.sleep(_BATCH_CLEANUP_INITIAL_DELAY)
    while True:
        interval = _BATCH_CLEANUP_DISABLED_POLL
        try:
            config = getattr(app, "gateway_config", None)
            settings = getattr(getattr(config, "batch", None), "cleanup", None)
            if settings is None or not settings.enabled:
                await asyncio.sleep(_BATCH_CLEANUP_DISABLED_POLL)
                continue
            interval = max(1, int(settings.interval_hours)) * 3600
            jobs = getattr(app, "jobs", None)
            if jobs is None:
                await asyncio.sleep(interval)
                continue

            from ..jobs.model import JOB_SUCCEEDED, PRIORITY_MAINTENANCE
            from .batch_cleanup_job import BATCH_CLEANUP_KIND

            last = await jobs.store.last_job_at(
                BATCH_CLEANUP_KIND, status=JOB_SUCCEEDED, source="periodic"
            )
            wait = 0.0
            if last is not None:
                try:
                    due = datetime.fromisoformat(last) + timedelta(seconds=interval)
                    wait = (due - datetime.now(timezone.utc)).total_seconds()
                except ValueError:
                    wait = 0.0
            if wait > 0:
                logger.debug("Periodic batch cleanup deferred for %.0fs", wait)
                await asyncio.sleep(wait)
                continue

            job = await jobs.enqueue(
                BATCH_CLEANUP_KIND,
                {"source": "periodic"},
                priority=PRIORITY_MAINTENANCE,
                dedupe_key="batch.cleanup:periodic",
            )
            logger.info("Periodic batch cleanup queued as job %s", job.id)
        except Exception as exc:
            logger.warning("Periodic batch cleanup failed: %s", exc)
        await asyncio.sleep(interval)


async def _save_progress(app: App) -> None:
    """Save the counters, then move the watermarks they belong beside.

    The counter watermark is written by ``save_progress`` in the same unit as
    the counters, so a completed save says "the counters account for every row
    on disk at this moment" and the next start does not rescan them.  The
    backfill watermark moves only when a pass in this process completed
    (:meth:`DeferredStartup.backfill_mark_is_current`): rows written while
    serving are already correct in the columns the repairs fill, so moving
    past them costs nothing, but a cancelled or failed pass must not be skipped.
    """
    persistence = getattr(app, "persistence", None)
    metrics = getattr(app, "metrics", None)
    if persistence is None or metrics is None:
        return
    await persistence.save_progress(metrics)
    deferred = getattr(app, "deferred_startup", None)
    if deferred is not None and deferred.backfill_mark_is_current():
        await persistence.advance_backfill_watermarks()


async def _periodic_flush(app: App) -> None:
    """Periodically flush metrics counters to disk."""
    last_queued_rebuild: str | None = None
    while True:
        await asyncio.sleep(_FLUSH_METRICS_INTERVAL)
        persistence = getattr(app, "persistence", None)
        if persistence is None:
            continue
        metrics = getattr(app, "metrics", None)
        if metrics is not None:
            try:
                # Peek, do not clear: the flag is a request, and only a
                # rebuild that scanned the log after the request may answer
                # it.  Clearing here lost the request when the enqueue raised
                # and when a running rebuild deduplicated the enqueue.  The
                # rebuild job clears the token it captured, so a request that
                # arrives mid-scan stays behind.
                token = await persistence.rebuild_flag_token()
                if token is not None:
                    jobs = getattr(app, "jobs", None)
                    if jobs is not None:
                        from ..jobs.enqueue import enqueue_rebuild

                        job = await enqueue_rebuild(jobs, source="persistence")
                        if job.id != last_queued_rebuild:
                            # One info line per rebuild, not one per flush:
                            # the flag stands until that job answers it, and
                            # every pass before then deduplicates onto it.
                            logger.info(
                                "Rebuild flag detected; queued as job %s", job.id
                            )
                            last_queued_rebuild = job.id
                        else:
                            logger.debug("Rebuild already queued as job %s", job.id)
                    else:
                        # No worker (in-memory mode): rebuild here, streaming so
                        # the table is not materialised.
                        logger.info(
                            "Rebuild flag detected (external cleanup), "
                            "rebuilding counters"
                        )
                        await metrics.rebuild_from_stream(
                            persistence.iter_log_rows_for_rebuild()
                        )
                        await persistence.clear_rebuild_flag(token)
                jobs = getattr(app, "jobs", None)
                if jobs is not None:
                    await jobs.maybe_prune()
                await _save_progress(app)
            except Exception as exc:
                logger.warning("Failed to flush metrics: %s", exc)


async def _flush_now(app: App) -> None:
    """Final async flush on shutdown."""
    persistence = getattr(app, "persistence", None)
    if persistence is None:
        return

    metrics = getattr(app, "metrics", None)
    if metrics is not None:
        try:
            await _save_progress(app)
        except Exception as exc:
            logger.warning("Shutdown: failed to flush metrics: %s", exc)

    # Record shutdown event (skip pruning to avoid latency before close)
    ops_log = getattr(app, "ops_log", None)
    if ops_log is not None:
        await OpsGatewayShutdown(OpsContext(ops_log=ops_log)).execute()

    await persistence.close()

    keystore = getattr(app, "keystore", None)
    if keystore is not None:
        await keystore.close()

    logger.info("Persistence flushed and closed on shutdown")
