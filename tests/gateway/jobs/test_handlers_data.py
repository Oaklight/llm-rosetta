"""The data jobs: hide at enqueue, delete in the worker, audit once.

These are the end-to-end tests for slice 3 — the behaviour the operator sees.
They run a real store, a real ops context and a real worker, so a change that
breaks "the rows disappear now and are deleted later" fails here rather than in
production.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from llm_rosetta_gateway.jobs import JobManager
from llm_rosetta_gateway.jobs.enqueue import (
    enqueue_cleanup,
    enqueue_clear,
    enqueue_delete_dumps,
    enqueue_rebuild,
    enqueue_trim,
    enqueue_vacuum,
)
from llm_rosetta_gateway.jobs.handlers.data import data_handlers
from llm_rosetta_gateway.observability.metrics import MetricsCollector
from llm_rosetta_gateway.observability.ops_log import OpsLog
from llm_rosetta_gateway.observability.persistence import PersistenceManager
from llm_rosetta_gateway.observability.request_log import RequestLog
from llm_rosetta_gateway.ops.base import OpsContext


def _ago(**kwargs: Any) -> str:
    return (datetime.now(timezone.utc) - timedelta(**kwargs)).isoformat()


def _log_row(entry_id: str, timestamp: str) -> dict[str, Any]:
    return {
        "id": entry_id,
        "timestamp": timestamp,
        "model": "m",
        "source_provider": "openai",
        "target_provider": "messages",
        "is_stream": False,
        "status_code": 200,
        "duration_ms": 1.0,
        "api_key_label": "k",
        "total_tokens": 10,
        "model_type": "llm",
    }


@pytest.fixture
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), success_max=1000)
    yield manager
    await manager.close()


@pytest.fixture
def ops(pm):
    return OpsContext(
        ops_log=OpsLog(persistence=pm),
        request_log=RequestLog(persistence=pm),
        metrics=MetricsCollector(),
        persistence=pm,
    )


@pytest.fixture
def manager(pm, ops):
    return JobManager(pm, handlers=data_handlers(ops))


async def _seed(pm: PersistenceManager, *, days: tuple[float, ...] = (0.1, 2, 40)):
    await pm.insert_log_entries(
        [_log_row(f"r{index}", _ago(days=age)) for index, age in enumerate(days)]
    )


async def test_clear_hides_at_once_and_deletes_in_the_worker(pm, ops, manager):
    await _seed(pm)
    job = await enqueue_clear(manager, "request_log")

    # The operator's view changed before any deletion happened.
    assert (await pm.query_log_entries(limit=10))[1] == 0
    assert await pm.count_log_entries(include_hidden=True) == 3
    assert (await manager.store.get(job.id)).status == "queued"

    await manager.drain()

    assert await pm.count_log_entries(include_hidden=True) == 0
    assert pm.visibility.ranges("request_log") == []
    entries, _ = await pm.query_ops_log_entries(limit=10)
    cleared = [e for e in entries if e["event_type"] == "data_cleared"]
    assert cleared and cleared[0]["details"]["deleted"] == 3
    assert await pm.check_and_clear_rebuild_flag() is True


async def test_cleanup_age_deletes_only_the_hidden_window(pm, ops, manager):
    await _seed(pm, days=(0.1, 2, 40))
    await enqueue_cleanup(manager, mode="age", tables=("request_log",), max_age_days=30)

    # The forty-day row is older than the cutoff; the other two are not.
    visible, total = await pm.query_log_entries(limit=10)
    assert total == 2
    assert {entry["id"] for entry in visible} == {"r0", "r1"}

    await manager.drain()

    remaining, _ = await pm.query_log_entries(limit=10)
    assert {entry["id"] for entry in remaining} == {"r0", "r1"}
    assert await pm.count_log_entries(include_hidden=True) == 2


async def test_cleanup_range_deletes_only_that_window(pm, ops, manager):
    await _seed(pm, days=(0.1, 2, 40))
    await enqueue_cleanup(
        manager,
        mode="range",
        tables=("request_log",),
        start=_ago(days=3),
        end=_ago(days=1),
    )

    assert (await pm.query_log_entries(limit=10))[1] == 2
    await manager.drain()
    remaining, _ = await pm.query_log_entries(limit=10)
    assert {entry["id"] for entry in remaining} == {"r0", "r2"}


async def test_cancelling_before_the_worker_runs_unhides_everything(pm, ops, manager):
    await _seed(pm)
    job = await enqueue_clear(manager, "request_log")

    await manager.cancel(job.id)

    assert (await pm.query_log_entries(limit=10))[1] == 3
    assert pm.visibility.ranges("request_log") == []
    assert (await manager.store.get(job.id)).status == "cancelled"


async def test_a_clear_does_not_delete_a_row_written_after_it_was_requested(
    pm, ops, manager
):
    """The delete predicate is the hide window, so a later row stays visible."""
    await _seed(pm, days=(0.1,))
    await enqueue_clear(manager, "request_log")
    await pm.insert_log_entries([_log_row("late", _ago(minutes=-1))])

    await manager.drain()

    remaining, total = await pm.query_log_entries(limit=10)
    assert total == 1 and remaining[0]["id"] == "late"
    assert await pm.count_log_entries(include_hidden=True) == 1


async def test_a_retried_clear_keeps_a_row_that_arrived_after_the_failure(
    pm, ops, manager
):
    """Retry re-hides the original window and deletes exactly that window."""
    await _seed(pm, days=(0.1,))
    job = await enqueue_clear(manager, "request_log")
    await manager.store.claim("sqlite", manager.owner)
    await manager.store.finish(job.id, manager.owner, "failed", error="boom")
    await pm.insert_log_entries([_log_row("late", _ago(minutes=-1))])

    assert await manager.store.retry(job.id) is True
    assert (await pm.query_log_entries(limit=10))[1] == 1

    await manager.drain()

    remaining, total = await pm.query_log_entries(limit=10)
    assert total == 1 and remaining[0]["id"] == "late"
    assert pm.visibility.ranges("request_log") == []


async def test_clear_records_the_same_bound_it_hides(pm, ops, manager):
    """The producer invariant: a clear carries both a range and its cutoff."""
    job = await enqueue_clear(manager, "request_log")

    assert job.payload["table"] == "request_log"
    assert job.payload["end"]
    assert pm.visibility.ranges("request_log") == [("", job.payload["end"])]


async def test_a_second_clear_while_queued_extends_the_cutoff(pm, ops, manager):
    """A second click is the same request with a later cutoff, not a no-op."""
    await _seed(pm, days=(0.1,))
    first = await enqueue_clear(manager, "request_log")
    first_end = first.payload["end"]
    # A row at exactly the first cutoff is visible (the range is end-exclusive).
    await pm.insert_log_entries([_log_row("late", first_end)])
    visible, total = await pm.query_log_entries(limit=10)
    assert total == 1 and visible[0]["id"] == "late"

    second = await enqueue_clear(manager, "request_log")

    assert second.id == first.id
    assert second.payload["end"] > first_end
    assert (await pm.query_log_entries(limit=10))[1] == 0
    row = await pm.connection.execute_fetchone(
        "SELECT end_ts FROM hidden_ranges WHERE job_id = ? AND table_name = ?",
        (first.id, "request_log"),
    )
    assert row[0] == second.payload["end"]
    await manager.drain()
    assert await pm.count_log_entries(include_hidden=True) == 0


async def test_a_retry_after_extension_rehides_the_extended_window(pm, ops, manager):
    """An extended clear records the new cutoff in `_hide`, so Retry keeps it."""
    await _seed(pm, days=(0.1,))
    first = await enqueue_clear(manager, "request_log")
    await pm.insert_log_entries([_log_row("late", first.payload["end"])])
    second = await enqueue_clear(manager, "request_log")

    await manager.store.claim("sqlite", manager.owner)
    await manager.store.finish(first.id, manager.owner, "failed", error="boom")
    assert pm.visibility.ranges("request_log") == []
    assert await manager.store.retry(first.id) is True

    assert pm.visibility.ranges("request_log") == [("", second.payload["end"])]
    await manager.drain()
    assert await pm.count_log_entries(include_hidden=True) == 0


async def test_a_second_clear_extends_a_legacy_queued_cutoff(pm, ops, manager):
    """A pre-`end` job still extends from the range row it owns."""
    await _seed(pm, days=(0.1,))
    job = await enqueue_clear(manager, "request_log")
    first_end = job.payload["end"]
    raw = await pm.connection.execute_fetchone(
        "SELECT payload FROM jobs WHERE id = ?", (job.id,)
    )
    payload = json.loads(raw[0])
    payload.pop("end", None)
    await pm.connection.execute(
        "UPDATE jobs SET payload = ? WHERE id = ?", (json.dumps(payload), job.id)
    )
    await pm.connection.commit()
    await pm.insert_log_entries([_log_row("late", first_end)])

    second = await enqueue_clear(manager, "request_log")

    assert second.id == job.id
    assert second.payload["end"] > first_end
    await manager.drain()
    assert await pm.count_log_entries(include_hidden=True) == 0


async def test_extending_a_legacy_clear_records_a_retry_window(pm, ops, manager):
    """A pre-`_hide` job extended while queued can still retry after failure."""
    await _seed(pm, days=(0.1,))
    job = await enqueue_clear(manager, "request_log")
    first_end = job.payload["end"]
    raw = await pm.connection.execute_fetchone(
        "SELECT payload FROM jobs WHERE id = ?", (job.id,)
    )
    payload = json.loads(raw[0])
    payload.pop("end", None)
    payload.pop("_hide", None)
    await pm.connection.execute(
        "UPDATE jobs SET payload = ? WHERE id = ?", (json.dumps(payload), job.id)
    )
    await pm.connection.commit()
    await pm.insert_log_entries([_log_row("late", first_end)])

    second = await enqueue_clear(manager, "request_log")

    assert second.id == job.id
    assert second.payload["end"] > first_end
    await manager.store.claim("sqlite", manager.owner)
    await manager.store.finish(job.id, manager.owner, "failed", error="boom")
    assert pm.visibility.ranges("request_log") == []
    assert await manager.store.retry(job.id) is True
    await manager.drain()
    assert await pm.count_log_entries(include_hidden=True) == 0


async def test_a_legacy_clear_uses_the_window_it_still_owns(pm, ops, manager):
    """A job from before the payload carried `end` deletes by its range row."""
    await _seed(pm, days=(0.1,))
    job = await enqueue_clear(manager, "request_log")
    end = job.payload["end"]
    raw = await pm.connection.execute_fetchone(
        "SELECT payload FROM jobs WHERE id = ?", (job.id,)
    )
    payload = json.loads(raw[0])
    payload.pop("end", None)
    payload.pop("_hide", None)
    await pm.connection.execute(
        "UPDATE jobs SET status = ?, error = 'legacy', payload = ? WHERE id = ?",
        ("failed", json.dumps(payload), job.id),
    )
    await pm.connection.commit()

    assert await manager.store.release_terminal_ranges() == 1
    await pm.insert_log_entries([_log_row("late", end)])
    assert await manager.store.retry(job.id) is True
    await manager.drain()

    remaining, total = await pm.query_log_entries(limit=10)
    assert total == 1 and remaining[0]["id"] == "late"
    assert await pm.count_log_entries(include_hidden=True) == 1


async def test_clearing_the_ops_log_spares_entries_written_after_the_request(
    pm, ops, manager
):
    await pm.insert_ops_log_entries(
        [
            {
                "id": "old",
                "timestamp": _ago(hours=1),
                "event_type": "data_cleared",
                "severity": "info",
                "message": "old",
                "source": "admin",
            }
        ]
    )
    job = await enqueue_clear(manager, "ops_log")
    await pm.insert_ops_log_entries(
        [
            {
                "id": "late",
                "timestamp": job.payload["end"],
                "event_type": "data_cleared",
                "severity": "info",
                "message": "late",
                "source": "admin",
            }
        ]
    )

    await manager.drain()

    entries, _ = await pm.query_ops_log_entries(limit=10)
    ids = {entry["id"] for entry in entries}
    assert "old" not in ids
    assert "late" in ids


async def test_trim_runs_as_a_job(pm, ops, manager):
    await _seed(pm, days=(0.1, 1, 2, 3))
    pm.success_max = 2

    job = await enqueue_trim(manager)
    assert job.kind == "data.trim"
    await manager.drain()

    assert await pm.count_success_entries(include_hidden=True) == 2
    assert (await manager.store.get(job.id)).status == "succeeded"


async def test_rebuild_streams_the_visible_rows(pm, ops, manager):
    await _seed(pm, days=(0.1, 2, 40))
    await pm.add_hidden_range("request_log", _ago(days=1), "", job_id="earlier")

    job = await enqueue_rebuild(manager)
    await manager.drain()

    finished = await manager.store.get(job.id)
    assert finished is not None and finished.status == "succeeded"
    assert finished.result is not None and finished.result["rebuilt_from"] == 2
    assert ops.metrics.total_requests == 2


async def test_vacuum_runs_as_a_job(pm, ops, manager):
    job = await enqueue_vacuum(manager)
    await manager.drain()

    finished = await manager.store.get(job.id)
    assert finished is not None and finished.status == "succeeded"


async def test_clearing_dumps_sweeps_their_bodies(pm, ops, manager):
    await pm.insert_dump_body("hash-1", b"payload", len(b"payload"))
    await pm.insert_error_dump(
        dump_id="d0",
        request_log_id=None,
        timestamp=_ago(hours=1),
        model="m",
        source_provider="openai",
        target_provider="messages",
        provider_name="up",
        status_code=502,
        error_phase="upstream",
        body_hash="hash-1",
        response_text="boom",
        upstream_url="http://example.test",
    )

    await enqueue_clear(manager, "error_dumps")
    assert await pm.count_error_dumps() == 0
    await manager.drain()

    assert await pm.count_error_dumps(include_hidden=True) == 0
    assert await pm.get_dump_body("hash-1") is None


async def test_a_failed_job_releases_its_range_and_a_retry_finishes_it(pm, ops):
    await _seed(pm)

    async def boom(ctx):
        raise RuntimeError("disk full")

    manager = JobManager(pm, handlers={"data.clear": boom})
    job = await enqueue_clear(manager, "request_log")
    await manager.drain()

    finished = await manager.store.get(job.id)
    assert finished is not None and finished.status == "failed"
    assert "disk full" in (finished.error or "")
    assert pm.visibility.ranges("request_log") == []
    assert await pm.count_log_entries() == 3

    # Retrying re-hides the same window and finishes what the first attempt
    # did not delete.
    healthy = JobManager(pm, handlers=data_handlers(ops))
    assert await healthy.store.retry(job.id) is True
    assert len(pm.visibility.ranges("request_log")) == 1
    await healthy.drain()
    assert await pm.count_log_entries(include_hidden=True) == 0
    assert pm.visibility.ranges("request_log") == []


async def _seed_dumps(pm: PersistenceManager, *dump_ids: str, body_hash=None) -> None:
    for dump_id in dump_ids or ("d0", "d1", "d2"):
        await pm.insert_error_dump(
            dump_id=dump_id,
            request_log_id=None,
            timestamp=_ago(days=0.1),
            model="m",
            source_provider="chat_completions",
            target_provider="messages",
            provider_name=None,
            status_code=500,
            error_phase="upstream",
            body_hash=body_hash,
            response_text=None,
            upstream_url=None,
        )


async def test_deleting_a_selection_is_one_job_that_removes_only_those_rows(
    pm, ops, manager
):
    await _seed_dumps(pm, "d0", "d1", "d2")
    job = await enqueue_delete_dumps(manager, ["d2", "d0"])

    assert job.kind == "data.delete_dumps"
    assert job.payload["ids"] == ["d0", "d2"], "the id set is sorted and deduped"
    # An id set is not a time window, so no range is hidden: the rows stay
    # visible until the worker deletes them.
    assert pm.visibility.ranges("error_dumps") == []
    assert (await pm.query_error_dumps())[1] == 3

    await manager.drain()

    entries, total = await pm.query_error_dumps()
    assert total == 1 and entries[0]["id"] == "d1"
    stored = await manager.store.get(job.id)
    assert stored.status == "succeeded"
    assert stored.progress_done == 2 and stored.progress_total == 2
    audit, _ = await pm.query_ops_log_entries(limit=10)
    cleared = [entry for entry in audit if entry["event_type"] == "data_cleared"]
    assert len(cleared) == 1, "one record for the operation, not one per dump"
    assert cleared[0]["details"]["requested"] == 2
    assert cleared[0]["details"]["error_dumps_deleted"] == 2


async def test_the_body_sweep_runs_once_after_the_selection_is_gone(pm, ops, manager):
    await pm.insert_dump_body("h1", b"compressed", 10)
    await _seed_dumps(pm, "d0", "d1", body_hash="h1")
    await _seed_dumps(pm, "keep", body_hash=None)

    await enqueue_delete_dumps(manager, ["d0", "d1"])
    await manager.drain()

    assert await pm.get_dump_body("h1") is None, "the shared body is orphaned"


async def test_the_same_selection_is_one_job_while_it_is_active(pm, ops, manager):
    await _seed_dumps(pm)
    first = await enqueue_delete_dumps(manager, ["d0", "d1"])
    second = await enqueue_delete_dumps(manager, ["d1", "d0"])
    assert second.id == first.id

    third = await enqueue_delete_dumps(manager, ["d2"])
    assert third.id != first.id, "a different selection is a different job"


async def test_cancelling_before_the_worker_runs_keeps_every_dump(pm, ops, manager):
    await _seed_dumps(pm)
    job = await enqueue_delete_dumps(manager, ["d0", "d1"])

    await manager.cancel(job.id)
    await manager.drain()

    assert (await pm.query_error_dumps())[1] == 3
    assert (await manager.store.get(job.id)).status == "cancelled"


async def _big_cleanup(tmp_path, monkeypatch, source: str) -> list[int]:
    """Run an age cleanup over enough rows to earn a VACUUM; count VACUUMs."""
    from llm_rosetta_gateway.observability.persistence import _VACUUM_THRESHOLD

    # The shared fixture caps successes at 1000, which would prune the rows
    # before the cleanup sees them; this manager keeps them all.
    pm = await PersistenceManager.create(str(tmp_path), success_max=100_000)
    ops = OpsContext(
        ops_log=OpsLog(persistence=pm),
        request_log=RequestLog(persistence=pm),
        metrics=MetricsCollector(),
        persistence=pm,
    )
    manager = JobManager(pm, handlers=data_handlers(ops))
    count = _VACUUM_THRESHOLD + 5
    await pm.insert_log_entries(
        [_log_row(f"o{i}", _ago(days=60)) for i in range(count)]
    )
    vacuums: list[int] = []
    original = pm._vacuum

    async def counting() -> bool:
        vacuums.append(1)
        return await original()

    monkeypatch.setattr(pm, "_vacuum", counting)
    try:
        await enqueue_cleanup(
            manager,
            mode="age",
            tables=("request_log",),
            max_age_days=30,
            source=source,
        )
        await manager.drain()
        assert await pm.count_log_entries(include_hidden=True) == 0
    finally:
        await pm.close()
    return vacuums


async def test_the_weekly_cleanup_never_vacuums(tmp_path, monkeypatch):
    # A VACUUM holds the request-log writer for its whole run.
    assert await _big_cleanup(tmp_path, monkeypatch, "periodic") == []


async def test_an_operator_cleanup_still_vacuums_after_a_big_delete(
    tmp_path, monkeypatch
):
    assert await _big_cleanup(tmp_path, monkeypatch, "admin") == [1]


async def test_a_refused_vacuum_logs_the_real_reason(pm, caplog):
    async def boom(sql: str, *a: Any) -> None:
        raise RuntimeError("disk I/O error")

    class _Conn:
        execute = staticmethod(boom)

    pm._conn, real = _Conn(), pm._conn
    try:
        with caplog.at_level("WARNING"):
            assert await pm._vacuum() is False
    finally:
        pm._conn = real
    assert "disk I/O error" in caplog.text
    assert "locked by another connection" not in caplog.text
