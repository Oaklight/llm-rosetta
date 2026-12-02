"""The manual backfill job: one step, one audit row, cancellable before it runs.

A re-run used to run inline in the admin request.  These tests drive the job
envelope end to end — a real store, a real worker, a real ops log — so the
guarantees the endpoints rely on are the ones actually made: the step runs,
the job reports one unit, one audit record is written whether the step
succeeds or fails, and a cancel that lands before the run leaves the store
untouched.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta_gateway.app.admin_maintenance import run_step
from llm_rosetta_gateway.jobs import (
    JOB_CANCELLED,
    JOB_FAILED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
    JobManager,
)
from llm_rosetta_gateway.jobs.enqueue import enqueue_backfill
from llm_rosetta_gateway.jobs.handlers.data import data_handlers
from llm_rosetta_gateway.observability.metrics import MetricsCollector
from llm_rosetta_gateway.observability.ops_log import EVENT_DATA_BACKFILLED, OpsLog
from llm_rosetta_gateway.observability.persistence import PersistenceManager
from llm_rosetta_gateway.observability.request_log import RequestLog
from llm_rosetta_gateway.ops.base import OpsContext

STEP = "request_log.backfill_total_tokens"


class _App:
    """The stores a maintenance registry reads; only persistence is used here."""

    def __init__(self, persistence: Any) -> None:
        self.persistence = persistence
        self.keystore = None
        self.gateway_config = None


@pytest.fixture
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), success_max=1000)
    yield manager
    await manager.close()


@pytest.fixture
def step_store():
    store = MagicMock()
    store.db_path = "/tmp/gateway.db"
    store.backfill_total_tokens = AsyncMock(return_value=7)
    return store


@pytest.fixture
def ops(pm):
    return OpsContext(
        ops_log=OpsLog(persistence=pm),
        request_log=RequestLog(persistence=pm),
        metrics=MetricsCollector(),
        persistence=pm,
    )


@pytest.fixture
def manager(pm, ops, step_store):
    app = _App(step_store)

    async def runner(name: str) -> Any:
        return await run_step(app, name)

    return JobManager(pm, handlers=data_handlers(ops, backfill_runner=runner))


async def _backfill_rows(pm: PersistenceManager) -> list[dict[str, Any]]:
    entries, _ = await pm.query_ops_log_entries(limit=10)
    return [entry for entry in entries if entry["event_type"] == EVENT_DATA_BACKFILLED]


async def test_a_manual_backfill_runs_the_step_and_audits_it_once(
    pm, manager, step_store
):
    job = await enqueue_backfill(manager, STEP)

    assert job.payload["step"] == STEP
    assert job.payload["source"] == "admin"

    await manager.drain()
    done = await manager.store.get(job.id)
    assert done is not None

    assert done.status == JOB_SUCCEEDED
    assert done.result["step"] == STEP
    assert done.result["changed"] == 7
    # The step reports one number at the end; the job reports one unit.
    assert (done.progress_done, done.progress_total, done.progress_unit) == (
        1,
        1,
        "step",
    )
    step_store.backfill_total_tokens.assert_awaited_once()

    rows = await _backfill_rows(pm)
    assert len(rows) == 1
    assert rows[0]["severity"] == "info"
    assert rows[0]["details"]["step"] == STEP
    assert rows[0]["details"]["changed"] == 7
    assert rows[0]["details"]["store"] == "gateway.db"


async def test_a_failing_step_fails_the_job_and_is_still_audited_once(
    pm, manager, step_store
):
    step_store.backfill_total_tokens = AsyncMock(
        side_effect=RuntimeError("database is locked")
    )
    job = await enqueue_backfill(manager, STEP)

    await manager.drain()
    done = await manager.store.get(job.id)
    assert done is not None

    assert done.status == JOB_FAILED
    assert "database is locked" in (done.error or "")

    rows = await _backfill_rows(pm)
    assert len(rows) == 1
    assert rows[0]["severity"] == "warning"
    assert "database is locked" in rows[0]["details"]["step_error"]


async def test_a_second_click_while_queued_returns_the_same_job(manager):
    first = await enqueue_backfill(manager, STEP)
    second = await enqueue_backfill(manager, STEP)

    assert second.id == first.id


async def test_a_cancel_before_the_run_leaves_the_step_untouched(pm, ops, step_store):
    calls: list[str] = []
    app = _App(step_store)

    async def runner(name: str) -> Any:
        calls.append(name)
        return await run_step(app, name)

    manager = JobManager(pm, handlers=data_handlers(ops, backfill_runner=runner))
    job = await enqueue_backfill(manager, STEP)

    found, status = await manager.cancel(job.id)
    assert (found, status) == (True, JOB_CANCELLED)

    await manager.drain()
    done = await manager.store.get(job.id)
    assert done is not None

    assert done.status == JOB_CANCELLED
    assert calls == []
    assert await _backfill_rows(pm) == []


async def test_a_cancel_during_the_run_is_recorded_when_the_step_returns(
    pm, ops, step_store
):
    """The step cannot be recalled; the job still reports what the operator asked."""
    started = asyncio.Event()
    release = asyncio.Event()
    app = _App(step_store)

    async def runner(name: str) -> Any:
        started.set()
        await release.wait()
        return await run_step(app, name)

    manager = JobManager(pm, handlers=data_handlers(ops, backfill_runner=runner))
    job = await enqueue_backfill(manager, STEP)
    drain = asyncio.create_task(manager.drain())
    await asyncio.wait_for(started.wait(), timeout=5)

    found, status = await manager.cancel(job.id)
    assert (found, status) == (True, JOB_RUNNING)

    release.set()
    await drain
    done = await manager.store.get(job.id)
    assert done is not None

    assert done.status == JOB_CANCELLED
    # The step ran to completion: the registry and the audit row say so even
    # though the job's own state is `cancelled`.
    step_store.backfill_total_tokens.assert_awaited_once()
    assert len(await _backfill_rows(pm)) == 1


async def test_a_payload_without_a_step_fails_cleanly(pm, ops):
    manager = JobManager(pm, handlers=data_handlers(ops))

    job = await manager.enqueue("data.backfill", {})
    await manager.drain()
    done = await manager.store.get(job.id)
    assert done is not None

    assert done.status == JOB_FAILED
    assert "step name" in (done.error or "")


async def test_a_manager_without_a_runner_fails_the_job(pm, ops):
    """A wiring error is recorded on the job, not raised into the lane."""
    manager = JobManager(pm, handlers=data_handlers(ops))

    job = await manager.enqueue("data.backfill", {"step": STEP})
    await manager.drain()
    done = await manager.store.get(job.id)
    assert done is not None

    assert done.status == JOB_FAILED
    assert "no maintenance runner" in (done.error or "")
