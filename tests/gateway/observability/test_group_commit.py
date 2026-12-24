"""Durable group commit of the request-log write path.

The contract under test: a write returns only after the commit that covers it;
writes that queue behind each other share one commit; an idle writer commits
at once (no timer); a failed or cancelled unit never takes a neighbour's rows
with it; a failed commit reaches every caller of its batch.
"""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from llm_rosetta_gateway.observability.persistence import PersistenceManager


def _row(i: int, status: int = 200, **extra):
    d = {
        "id": f"g{i:05d}",
        "timestamp": f"2026-01-01T00:{i // 60 % 60:02d}:{i % 60:02d}.{i % 1000:03d}+00:00",
        "model": "m",
        "source_provider": "chat_completions",
        "target_provider": "chat_completions",
        "is_stream": False,
        "status_code": status,
        "duration_ms": 1.0,
    }
    d.update(extra)
    return d


def _committed_ids(pm) -> set[str]:
    """Rows a second process would see: the durable state."""
    c = sqlite3.connect(str(pm.db_path))
    try:
        return {r[0] for r in c.execute("SELECT id FROM request_log")}
    finally:
        c.close()


def _dump(pm, dump_id: str, log_id: str):
    return pm.insert_error_dump(
        dump_id=dump_id,
        request_log_id=log_id,
        timestamp="2026-01-01T00:00:01+00:00",
        model="m",
        source_provider="chat_completions",
        target_provider="chat_completions",
        provider_name="p",
        status_code=500,
        error_phase="upstream",
        body_hash=None,
        response_text="x",
        upstream_url="http://u",
    )


@pytest.fixture
async def pm(tmp_path):
    p = await PersistenceManager.create(str(tmp_path), backup=False)
    yield p
    await p.close()


class _CommitGate:
    """Wrap ``commit`` so a test can hold it, count it, or make it fail."""

    def __init__(self, pm):
        self.pm = pm
        self.count = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.fail: Exception | None = None
        self._orig = pm._conn.commit
        pm._conn.commit = self._commit

    async def _commit(self):
        self.count += 1
        self.entered.set()
        await self.release.wait()
        if self.fail is not None:
            raise self.fail
        return await self._orig()

    def hold(self):
        self.entered.clear()
        self.release.clear()


async def _until(pred, timeout=2.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        assert loop.time() < end, "condition not reached"
        await asyncio.sleep(0)


class TestIdle:
    async def test_an_idle_write_commits_by_itself_once(self, pm):
        gate = _CommitGate(pm)
        await pm.insert_log_entries([_row(0)])
        assert gate.count == 1
        assert _committed_ids(pm) == {"g00000"}

    async def test_sequential_writes_never_batch(self, pm):
        gate = _CommitGate(pm)
        for i in range(5):
            await pm.insert_log_entries([_row(i)])
        assert gate.count == 5
        assert pm._group.max_batch == 1

    async def test_no_timer_the_write_is_durable_on_return(self, pm):
        await pm.insert_log_entries([_row(0)])
        # visible to another connection the moment the call returns
        assert "g00000" in _committed_ids(pm)


class TestGrouping:
    async def test_writes_queued_behind_a_commit_share_one(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        first = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()  # first is inside its COMMIT
        rest = [
            asyncio.ensure_future(pm.insert_log_entries([_row(i)])) for i in range(1, 9)
        ]
        await _until(lambda: pm._txn_lock.queued == 8)
        gate.release.set()
        await asyncio.gather(first, *rest)
        assert gate.count == 2  # one for the first, one shared by the eight
        assert pm._group.max_batch == 8
        assert _committed_ids(pm) == {f"g{i:05d}" for i in range(9)}

    async def test_no_acknowledgement_before_the_commit(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        t = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        await asyncio.sleep(0.05)
        assert not t.done()
        assert _committed_ids(pm) == set()
        gate.release.set()
        await t
        assert _committed_ids(pm) == {"g00000"}

    async def test_a_queued_unit_is_not_acknowledged_by_a_neighbours_start(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        b = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        await _until(lambda: pm._txn_lock.queued == 1)
        gate.release.set()
        await asyncio.gather(a, b)
        assert gate.count == 2

    async def test_batch_is_bounded(self, tmp_path):
        p = await PersistenceManager.create(str(tmp_path), backup=False)
        p._group._max_units = 4
        gate = _CommitGate(p)
        gate.hold()
        first = asyncio.ensure_future(p.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        rest = [
            asyncio.ensure_future(p.insert_log_entries([_row(i)])) for i in range(1, 13)
        ]
        await _until(lambda: p._txn_lock.queued == 12)
        gate.release.set()
        await asyncio.gather(first, *rest)
        assert p._group.max_batch <= 4
        assert len(_committed_ids(p)) == 13
        await p.close()

    async def test_finalize_joins_the_batch_and_keeps_its_semantics(self, pm):
        await pm.insert_log_entries([_row(0, profile={"a": 1})])
        gate = _CommitGate(pm)
        gate.hold()
        blocker = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        await gate.entered.wait()
        fin = asyncio.ensure_future(
            pm.finalize_entry(
                "g00000",
                profile={"b": 2},
                ttft_ms=12.5,
                usage={"input_tokens": 3, "output_tokens": 4},
            )
        )
        late = asyncio.ensure_future(pm.insert_log_entries([_row(2)]))
        await _until(lambda: pm._txn_lock.queued == 2)
        gate.release.set()
        await asyncio.gather(blocker, fin, late)
        assert gate.count == 2
        e = await pm.get_log_entry("g00000")
        assert e["profile"] == {"a": 1, "b": 2}
        assert e["ttft_ms"] == 12.5
        assert (e["input_tokens"], e["output_tokens"]) == (3, 4)

    async def test_finalize_of_a_missing_row_neither_waits_nor_commits(self, pm):
        gate = _CommitGate(pm)
        await pm.finalize_entry("nope", ttft_ms=1.0)
        assert gate.count == 0


class TestFailureIsolation:
    async def test_a_failing_unit_does_not_roll_back_its_neighbours(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        blocker = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        # a unit that fails *inside* the lock after writing one row of two
        rows = [_row(2), _row(3)]
        rows[1]["duration_ms"] = object()  # sqlite3 cannot bind it
        before = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        bad = asyncio.ensure_future(pm.insert_log_entries(rows))
        after = asyncio.ensure_future(pm.insert_log_entries([_row(4)]))
        await _until(lambda: pm._txn_lock.queued == 3)
        gate.release.set()
        await asyncio.gather(blocker, before, after)
        with pytest.raises(Exception):
            await bad
        ids = _committed_ids(pm)
        assert {"g00000", "g00001", "g00004"} <= ids
        assert not ({"g00002", "g00003"} & ids)  # the failed unit left nothing
        assert (
            pm._group.max_batch == 2
        )  # before + after; the failed unit left the batch

    async def test_a_failing_first_unit_leaves_nothing_pending(self, pm):
        rows = [_row(0), _row(1)]
        rows[1]["duration_ms"] = object()
        with pytest.raises(Exception):
            await pm.insert_log_entries(rows)
        await pm.insert_log_entries([_row(5)])
        assert _committed_ids(pm) == {"g00005"}

    async def test_a_failed_commit_reaches_every_caller_and_rolls_back(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        first = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        rest = [
            asyncio.ensure_future(pm.insert_log_entries([_row(i)])) for i in range(1, 4)
        ]
        await _until(lambda: pm._txn_lock.queued == 3)
        gate.fail = sqlite3.OperationalError("disk I/O error")
        gate.release.set()
        res = await asyncio.gather(first, *rest, return_exceptions=True)
        assert all(isinstance(r, sqlite3.OperationalError) for r in res), res
        assert _committed_ids(pm) == set()
        # the store recovers
        gate.fail = None
        await pm.insert_log_entries([_row(9)])
        assert _committed_ids(pm) == {"g00009"}

    async def test_the_success_count_follows_only_committed_rows(self, tmp_path):
        p = await PersistenceManager.create(
            str(tmp_path), success_max=1000, backup=False
        )
        await p.insert_log_entries([_row(0)])
        assert p._success_count == 1
        gate = _CommitGate(p)
        gate.fail = sqlite3.OperationalError("disk I/O error")
        with pytest.raises(sqlite3.OperationalError):
            await p.insert_log_entries([_row(1)])
        assert p._success_count == 1
        await p.close()


class TestUndo:
    async def test_a_joined_unit_that_wrote_nothing_does_not_wait(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        miss = asyncio.ensure_future(pm.finalize_entry("nope", ttft_ms=1.0))
        b = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        await _until(lambda: pm._txn_lock.queued == 2)
        gate.release.set()
        await asyncio.gather(a, miss, b)
        assert {"g00000", "g00001"} <= _committed_ids(pm)

    async def test_an_unusable_savepoint_fails_the_batch_loudly(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        rows = [_row(2), _row(3)]
        rows[1]["duration_ms"] = object()
        ok = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        bad = asyncio.ensure_future(pm.insert_log_entries(rows))
        await _until(lambda: pm._txn_lock.queued == 2)
        orig = pm._conn.execute

        async def execute(sql, *a, **k):
            if str(sql).startswith("ROLLBACK TO"):
                raise sqlite3.OperationalError("savepoint gone")
            return await orig(sql, *a, **k)

        pm._conn.execute = execute
        gate.release.set()
        res = await asyncio.gather(a, ok, bad, return_exceptions=True)
        pm._conn.execute = orig
        assert res[0] is None  # committed before the failure
        assert isinstance(res[1], sqlite3.OperationalError)  # batch failed, not lost
        assert isinstance(res[2], Exception)
        assert "g00001" not in _committed_ids(pm)
        await pm.insert_log_entries([_row(9)])  # the store recovers
        assert "g00009" in _committed_ids(pm)


class TestCancellation:
    async def test_a_cancelled_waiter_leaves_the_batch_committed(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        b = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        c = asyncio.ensure_future(pm.insert_log_entries([_row(2)]))
        await _until(lambda: pm._txn_lock.queued == 2)
        gate.release.set()
        await _until(lambda: a.done())
        b.cancel()  # may be waiting for the ack or still queued
        await asyncio.gather(b, c, return_exceptions=True)
        assert "g00002" in _committed_ids(pm)
        assert "g00000" in _committed_ids(pm)

    async def test_cancelling_a_waiter_does_not_fail_the_others(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        b = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        c = asyncio.ensure_future(pm.insert_log_entries([_row(2)]))
        await _until(lambda: pm._txn_lock.queued == 2)
        gate.release.set()
        # b finishes its statements, then waits for the shared commit
        await _until(lambda: pm._group.pending >= 1 or c.done() or b.done())
        b.cancel()
        res = await asyncio.gather(a, b, c, return_exceptions=True)
        assert res[0] is None and res[2] is None
        assert {"g00000", "g00002"} <= _committed_ids(pm)

    async def test_the_queue_vanishing_does_not_strand_a_batch(self, pm, monkeypatch):
        # The unit sees a queued task, defers its commit, and the queued task
        # never runs: the backstop must commit.
        from llm_rosetta_gateway.observability.persistence._common import _WriteLock

        real = _WriteLock.queued
        seen = []

        def queued(self):
            if not seen:
                seen.append(1)
                return 1
            return real.fget(self)

        monkeypatch.setattr(_WriteLock, "queued", property(queued))
        await asyncio.wait_for(pm.insert_log_entries([_row(0)]), 2)
        assert _committed_ids(pm) == {"g00000"}

    async def test_a_cancelled_leader_still_commits_the_batch(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        a.cancel()
        await asyncio.sleep(0.01)
        assert not a.done()  # the commit is not abandoned half-way
        gate.release.set()
        with pytest.raises(asyncio.CancelledError):
            await a
        assert _committed_ids(pm) == {"g00000"}
        await asyncio.wait_for(pm.insert_log_entries([_row(1)]), 2)  # lock free
        assert "g00001" in _committed_ids(pm)


class TestBarrier:
    async def test_an_ordinary_writer_commits_the_open_batch_first(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        b = asyncio.ensure_future(pm.insert_log_entries([_row(1)]))
        await _until(lambda: pm._txn_lock.queued == 1)

        async def ordinary_failing_unit():
            with pytest.raises(RuntimeError):
                async with pm.transaction() as conn:
                    await conn.execute("DELETE FROM metrics")
                    raise RuntimeError("boom")

        o = asyncio.ensure_future(ordinary_failing_unit())
        await _until(lambda: pm._txn_lock.queued == 2)
        gate.release.set()
        await asyncio.gather(a, b, o)
        # the rollback of the ordinary unit did not take b's row with it
        assert {"g00000", "g00001"} <= _committed_ids(pm)

    async def test_an_error_dump_sees_its_request_row(self, pm):
        gate = _CommitGate(pm)
        gate.hold()
        a = asyncio.ensure_future(pm.insert_log_entries([_row(0, 500)]))
        await gate.entered.wait()
        b = asyncio.ensure_future(pm.insert_log_entries([_row(1, 500)]))
        await _until(lambda: pm._txn_lock.queued == 1)
        d = asyncio.ensure_future(_dump(pm, "d1", "g00001"))
        await _until(lambda: pm._txn_lock.queued == 2)
        gate.release.set()
        await asyncio.gather(a, b, d)
        assert await pm.count_error_dumps(include_hidden=True) == 1

    async def test_close_commits_a_pending_batch(self, tmp_path):
        p = await PersistenceManager.create(str(tmp_path), backup=False)
        gate = _CommitGate(p)
        gate.hold()
        a = asyncio.ensure_future(p.insert_log_entries([_row(0)]))
        await gate.entered.wait()
        b = asyncio.ensure_future(p.insert_log_entries([_row(1)]))
        await _until(lambda: p._txn_lock.queued == 1)
        gate.release.set()
        await asyncio.gather(a, b)
        await p.close()
        c = sqlite3.connect(str(tmp_path / "gateway.db"))
        assert {r[0] for r in c.execute("SELECT id FROM request_log")} == {
            "g00000",
            "g00001",
        }
        c.close()


class TestInsideATransaction:
    async def test_a_write_inside_a_caller_unit_keeps_the_baseline(self, pm):
        async with pm.transaction():
            await pm.insert_log_entries([_row(0)])  # commits as it always did
            assert "g00000" in _committed_ids(pm)


class TestStress:
    async def test_many_concurrent_writers_lose_nothing(self, pm):
        n = 300

        async def one(i):
            await pm.insert_log_entries([_row(i)])
            await pm.finalize_entry(f"g{i:05d}", ttft_ms=float(i), profile={"k": i})
            if i % 7 == 0:
                await _dump(pm, f"d{i}", f"g{i:05d}")

        await asyncio.gather(*(one(i) for i in range(n)))
        assert len(_committed_ids(pm)) == n
        assert await pm.count_error_dumps(include_hidden=True) == len(range(0, n, 7))
        c = sqlite3.connect(str(pm.db_path))
        got = dict(c.execute("SELECT id, ttft_ms FROM request_log"))
        c.close()
        assert all(got[f"g{i:05d}"] == float(i) for i in range(n))
        assert pm._group.commits < 3 * n  # grouping happened
