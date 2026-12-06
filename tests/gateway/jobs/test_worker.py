"""The worker: run a handler, record how it ended, and stop when asked."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import pytest

from llm_rosetta_gateway.jobs import (
    JOB_CANCELLED,
    JOB_FAILED,
    JOB_QUEUED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
    JobCancelled,
    JobManager,
    LeaseLost,
)
from llm_rosetta_gateway.observability.persistence import PersistenceManager


@pytest.fixture
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), success_max=1000)
    yield manager
    await manager.close()


async def _ok(ctx):
    await ctx.progress(1, total=1, unit="rows")
    return {"deleted": 1}


async def _boom(ctx):
    raise ValueError("upstream exploded")


async def _slow_until_cancelled(ctx):
    while True:
        await ctx.checkpoint()
        await asyncio.sleep(0.005)


async def _block_forever(ctx):
    await asyncio.Event().wait()


async def _wait_status(store, job_id, expected, *, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = await store.get(job_id)
        if job is not None and job.status == expected:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} never reached {expected}")


async def test_run_once_executes_the_handler(pm):
    manager = JobManager(pm, handlers={"demo.ok": _ok})
    job = await manager.enqueue("demo.ok")

    ran = await manager.run_once()

    assert ran is not None and ran.id == job.id
    finished = await manager.store.get(job.id)
    assert finished is not None
    assert finished.status == JOB_SUCCEEDED
    assert finished.result == {"deleted": 1}
    assert finished.progress_done == 1


async def test_dedupe_key_lookup_returns_the_newest_row(pm):
    """A terminal row keeps its key, so a later enqueue is a second row."""
    manager = JobManager(pm, handlers={"demo.ok": _ok})
    first = await manager.enqueue("demo.ok", dedupe_key="external:1")
    assert await manager.store.get_by_dedupe_key("external:1") == first

    await manager.run_once()
    finished_first = await manager.store.get(first.id)
    assert finished_first is not None and finished_first.status == JOB_SUCCEEDED
    second = await manager.enqueue("demo.ok", dedupe_key="external:1")
    assert second.id != first.id

    newest = await manager.store.get_by_dedupe_key("external:1")
    assert newest is not None and newest.id == second.id
    assert await manager.store.get_by_dedupe_key("external:missing") is None


async def test_an_unknown_kind_fails_cleanly(pm):
    manager = JobManager(pm)
    job = await manager.enqueue("demo.missing")

    await manager.run_once()

    finished = await manager.store.get(job.id)
    assert finished is not None
    assert finished.status == JOB_FAILED
    assert "demo.missing" in (finished.error or "")


async def test_a_raising_handler_fails_the_job(pm):
    manager = JobManager(pm, handlers={"demo.boom": _boom})
    job = await manager.enqueue("demo.boom")

    await manager.run_once()

    finished = await manager.store.get(job.id)
    assert finished is not None
    assert finished is not None
    assert finished.status == JOB_FAILED
    assert finished.error == "upstream exploded"


async def test_a_handler_stops_at_its_next_checkpoint(pm):
    manager = JobManager(pm, handlers={"demo.slow": _slow_until_cancelled})
    await manager.start()
    try:
        job = await manager.enqueue("demo.slow")
        await _wait_status(manager.store, job.id, JOB_RUNNING)

        found, status = await manager.cancel(job.id)
        assert (found, status) == (True, JOB_RUNNING)
        await _wait_status(manager.store, job.id, JOB_CANCELLED)
    finally:
        await manager.stop()


async def test_shutdown_puts_a_running_job_back_in_the_queue(pm):
    manager = JobManager(pm, handlers={"demo.block": _block_forever})
    await manager.start()
    job = await manager.enqueue("demo.block")
    await _wait_status(manager.store, job.id, JOB_RUNNING)

    await manager.stop()

    recovered = await manager.store.get(job.id)
    assert recovered is not None
    assert recovered.status == JOB_QUEUED
    assert recovered.attempts == 0


async def test_start_recovers_a_job_interrupted_by_the_last_process(pm):
    first = JobManager(pm)
    job = await first.enqueue("demo.ok")
    await first.store.claim("sqlite", "dead-process")
    # The process died holding the lease, so the claim never finished and the
    # lease eventually lapsed.
    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    await pm.connection.execute(
        "UPDATE jobs SET lease_expires_at = ? WHERE id = ?", (past, job.id)
    )
    await pm.connection.commit()

    second = JobManager(pm, handlers={"demo.ok": _ok})
    await second.start()
    try:
        assert second.recovered == 1
        await _wait_status(second.store, job.id, JOB_SUCCEEDED)
    finally:
        await second.stop()


async def test_a_lane_survives_a_failing_claim(pm, monkeypatch):
    """A transient database error must not end the queue until a restart.

    A dead lane is invisible on the board: the jobs stay `queued` with nothing
    to click and no error anywhere the operator looks.
    """
    manager = JobManager(pm, handlers={"demo.ok": _ok})
    real_claim = manager.store.claim
    calls = {"n": 0}

    async def flaky(lane, owner, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database is locked")
        return await real_claim(lane, owner, **kwargs)

    monkeypatch.setattr(manager.store, "claim", flaky)
    monkeypatch.setattr("llm_rosetta_gateway.jobs.worker._CLAIM_RETRY_SECONDS", 0.01)
    job = await manager.enqueue("demo.ok")

    await manager.start()
    try:
        await _wait_status(manager.store, job.id, "succeeded", timeout=5)
    finally:
        await manager.stop()


async def test_a_wake_that_lands_during_claim_is_not_lost(pm, monkeypatch):
    """The wait must not clear an event the claim raced with.

    A retry can land while the lane is inside `claim()`; clearing the event
    after the claim drops it and the job then waits out the whole poll.
    """
    manager = JobManager(pm, handlers={"demo.ok": _ok}, wait_seconds=2.0)
    real_claim = manager.store.claim
    fired = {"done": False}
    job_id: dict[str, str] = {}

    async def claim_that_races(lane, owner, **kwargs):
        job = await real_claim(lane, owner, **kwargs)
        if job is None and not fired["done"]:
            fired["done"] = True
            enqueued = await manager.store.enqueue("demo.ok")
            job_id["id"] = enqueued.id
            manager.wake()
        return job

    monkeypatch.setattr(manager.store, "claim", claim_that_races)
    await manager.start()
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and "id" not in job_id:
            await asyncio.sleep(0.01)
        assert "id" in job_id, "the racing enqueue never ran"
        await _wait_status(manager.store, job_id["id"], "succeeded", timeout=1.0)
    finally:
        await manager.stop()


def test_a_manager_without_a_database_file_guards_nothing():
    """No file means no peer to fence off: no lock, and no path to invent."""
    manager = JobManager(object())

    assert manager._data_dir() is None


async def test_a_second_manager_does_not_steal_a_live_lease(pm):
    """Startup recovery takes foreign leases only when it owns the queue.

    A second gateway on the same data directory is the case the lock exists
    for: taking its peer's live job would run a destructive handler twice.
    """
    first = JobManager(pm, handlers={"demo.ok": _ok})
    await first.start()
    try:
        job = await first.store.enqueue("data.clear", lane="network")
        await pm.connection.execute(
            "UPDATE jobs SET status = 'running', lease_owner = 'other-process', "
            "lease_expires_at = '9999-01-01T00:00:00+00:00' WHERE id = ?",
            (job.id,),
        )
        await pm.connection.commit()

        second = JobManager(pm, handlers={"demo.ok": _ok})
        await second.start()
        try:
            assert second.recovered == 0
            still_running = await second.store.get(job.id)
            assert still_running is not None and still_running.status == "running"
        finally:
            await second.stop()
    finally:
        await first.stop()

    # With the first gone the lock is free, and the next start may take it.
    third = JobManager(pm, handlers={"demo.ok": _ok})
    await third.start()
    try:
        assert third.recovered == 1
        requeued = await third.store.get(job.id)
        assert requeued is not None and requeued.status == "queued"
    finally:
        await third.stop()


async def test_the_sweep_leaves_this_process_own_job_alone(pm):
    """A heartbeat stall is not an interrupted run.

    The handler here has no checkpoint, so nothing stops it when its lease
    lapses; the sweep has to recognise the row as busy rather than hand the
    same destructive work to a second copy.
    """
    started = asyncio.Event()
    release = asyncio.Event()

    async def _blocking(ctx):
        started.set()
        await release.wait()
        return {"deleted": 1}

    manager = JobManager(pm, handlers={"demo.block": _blocking}, recovery_interval=0.02)
    await manager.start()
    try:
        job = await manager.enqueue("demo.block")
        await asyncio.wait_for(started.wait(), timeout=1)
        await pm.connection.execute(
            "UPDATE jobs SET lease_expires_at = '2000-01-01T00:00:00+00:00' "
            "WHERE id = ?",
            (job.id,),
        )
        await pm.connection.commit()

        await asyncio.sleep(0.2)  # several sweeps
        during = await manager.store.get(job.id)
        assert during is not None and during.status == "running"

        release.set()
        await _wait_status(manager.store, job.id, "succeeded", timeout=2)
        finished = await manager.store.get(job.id)
        assert finished is not None and finished.attempts == 1
    finally:
        await manager.stop()


async def test_a_stalled_run_is_swept_while_the_process_is_up(pm):
    """Recovery is not only a startup step.

    The row sits in the `network` lane so the sqlite lane cannot claim it and
    the assertion stays about the sweep rather than the worker.
    """
    manager = JobManager(pm, handlers={"demo.ok": _ok}, recovery_interval=0.02)
    await manager.start()
    try:
        job = await manager.store.enqueue("demo.ok", lane="network")
        await pm.connection.execute(
            "UPDATE jobs SET status = 'running', lease_owner = 'dead', "
            "lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE id = ?",
            (job.id,),
        )
        await pm.connection.commit()
        await _wait_status(manager.store, job.id, "queued", timeout=5)
    finally:
        await manager.stop()


async def test_drain_runs_every_queued_job(pm):
    manager = JobManager(pm, handlers={"demo.ok": _ok})
    for _ in range(3):
        await manager.enqueue("demo.ok")

    assert await manager.drain() == 3
    assert await manager.store.active_count() == 0


async def test_checkpoint_raises_once_cancelled():
    manager = JobManager(object())
    # A context whose cancel event is already set: the first checkpoint stops.
    job = await _context_job(manager)

    await job.checkpoint()
    job._cancel.set()
    with pytest.raises(JobCancelled):
        await job.checkpoint()


async def test_start_repairs_an_orphaned_range(pm):
    manager = JobManager(pm)
    job = await manager.enqueue(
        "data.clear", hidden_ranges=[("request_log", "", "9999-01-01")]
    )
    await pm.connection.execute("DELETE FROM jobs WHERE id = ?", (job.id,))
    await pm.connection.commit()

    await manager.start()
    try:
        assert manager.orphaned_ranges == 1
        assert pm.visibility.ranges("request_log") == []
    finally:
        await manager.stop()


async def test_pruning_finished_jobs_happens_at_most_once_per_interval(pm):
    manager = JobManager(pm, handlers={"demo.ok": _ok})
    for _ in range(3):
        await manager.enqueue("demo.ok")
    await manager.drain()

    assert await manager.maybe_prune(interval=3600, keep=0) == 3
    assert await manager.maybe_prune(interval=3600, keep=0) == 0


async def _context_job(manager):
    """A JobContext over a harmless stand-in store."""
    from llm_rosetta_gateway.jobs.model import Job
    from llm_rosetta_gateway.jobs.worker import JobContext

    class _Store:
        async def set_progress(self, *args, **kwargs):
            return None

        async def heartbeat(self, *args, **kwargs):
            return True

    job = Job(
        id="j",
        kind="demo",
        payload={},
        lane="sqlite",
        status=JOB_RUNNING,
        priority=100,
        created_at="2026-01-01T00:00:00+00:00",
    )
    return JobContext(
        job,
        cast(Any, _Store()),
        owner=manager.owner,
        cancel=asyncio.Event(),
    )


async def test_a_lost_lease_is_remembered_by_every_later_checkpoint():
    """A loss must not be swallowed by the heartbeat throttle.

    The checkpoint is the handler's own safety gate, and a handler is free to
    catch the first exception and call again inside the 15 s window.
    """
    from llm_rosetta_gateway.jobs.model import Job
    from llm_rosetta_gateway.jobs.worker import JobContext

    class _Store:
        async def set_progress(self, *args, **kwargs):
            return None

        async def heartbeat(self, *args, **kwargs):
            return False

    job = Job(
        id="j",
        kind="demo",
        payload={},
        lane="sqlite",
        status=JOB_RUNNING,
        priority=100,
        created_at="2026-01-01T00:00:00+00:00",
    )
    ctx = JobContext(
        job,
        cast(Any, _Store()),
        owner="owner",
        cancel=asyncio.Event(),
    )

    # The forced call is the one that reaches the store and learns the row
    # moved; the checkpoint that follows is inside the throttle window.
    with pytest.raises(LeaseLost):
        await ctx.heartbeat(force=True)
    with pytest.raises(LeaseLost):
        await ctx.checkpoint()


async def test_a_lost_lease_stops_the_handler(manager=None):
    """A heartbeat that says the lease is gone is not a warning."""
    from llm_rosetta_gateway.jobs.model import Job
    from llm_rosetta_gateway.jobs.worker import JobContext

    class _Store:
        async def set_progress(self, *args, **kwargs):
            return None

        async def heartbeat(self, *args, **kwargs):
            return False

    job = Job(
        id="j",
        kind="demo",
        payload={},
        lane="sqlite",
        status=JOB_RUNNING,
        priority=100,
        created_at="2026-01-01T00:00:00+00:00",
    )
    ctx = JobContext(
        job,
        cast(Any, _Store()),
        owner="owner",
        cancel=asyncio.Event(),
        heartbeat_interval=0,
    )

    with pytest.raises(LeaseLost):
        await ctx.checkpoint()
