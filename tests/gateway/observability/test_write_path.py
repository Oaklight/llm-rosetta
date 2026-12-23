"""Write-path invariants of the shared SQLite connection.

Covers the cached retention count, the one-statement profile merge, and the
write lock that keeps one coroutine's commit/rollback from touching another's
unit of work.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from llm_rosetta_gateway.observability.persistence import PersistenceManager


def _row(i: int, status: int = 200, **extra):
    d = {
        "id": f"r{i:05d}",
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


@pytest.fixture
async def pm(tmp_path):
    p = await PersistenceManager.create(str(tmp_path), success_max=5, backup=False)
    yield p
    await p.close()


class _Spy:
    """Record the SQL text of every statement the store runs."""

    def __init__(self, pm):
        self.sql: list[str] = []
        conn = pm._conn
        for name in ("execute", "execute_fetchone", "execute_fetchall", "executemany"):
            orig = getattr(conn, name)

            async def w(sql, *a, _o=orig, **k):
                self.sql.append(" ".join(str(sql).split()))
                return await _o(sql, *a, **k)

            setattr(conn, name, w)

    def count(self, needle: str) -> int:
        return sum(needle in s for s in self.sql)


async def _success_rows(pm) -> int:
    return await pm.count_success_entries(include_hidden=True)


class TestSuccessCountCache:
    async def test_no_full_count_per_insert_after_warmup(self, tmp_path):
        p = await PersistenceManager.create(
            str(tmp_path), success_max=1000, backup=False
        )
        await p.insert_log_entries([_row(0)])  # primes the cache
        spy = _Spy(p)
        for i in range(1, 40):  # under the 100-insert amortised prune interval
            await p.insert_log_entries([_row(i)])
        assert spy.count("COUNT(*)") == 0
        await p.close()

    async def test_a_stale_cache_never_deletes_rows_within_the_cap(self, tmp_path):
        p = await PersistenceManager.create(
            str(tmp_path), success_max=1000, backup=False
        )
        await p.insert_log_entries([_row(i) for i in range(1000)])
        # another process (the CLI cleanup) removes rows behind this one's back
        import sqlite3

        other = sqlite3.connect(str(p.db_path))
        other.execute("DELETE FROM request_log WHERE rowid % 2 = 0")
        other.commit()
        other.close()
        assert p._success_count == 1000  # the cache is now stale-high
        await p.insert_log_entries([_row(5000)])  # 501 rows really: within the cap
        assert await _success_rows(p) == 501
        await p.close()

    async def test_large_cap_prunes_in_batches_and_never_exceeds_the_cap(
        self, tmp_path
    ):
        p = await PersistenceManager.create(
            str(tmp_path), success_max=5000, backup=False
        )
        pruned: list[int] = []

        async def on_prune(table, n):
            pruned.append(n)

        p.on_prune = on_prune
        await p.insert_log_entries([_row(i) for i in range(5000)])
        spy = _Spy(p)
        for i in range(5000, 5050):
            await p.insert_log_entries([_row(i)])
            assert await _success_rows(p) <= 5000
        deletes = spy.count("DELETE FROM request_log")
        assert 1 <= deletes <= 6  # slack of 10 rows: one prune per ~10 inserts
        assert len(pruned) == deletes
        assert sum(pruned) == 5050 - await _success_rows(p)
        # the oldest rows went first
        assert await p.get_log_entry("r00000") is None
        assert await p.get_log_entry("r05049") is not None
        await p.close()

    async def test_cap_holds_after_every_single_insert(self, pm):
        for i in range(30):
            await pm.insert_log_entries([_row(i)])
            assert await _success_rows(pm) <= 5

    async def test_errors_are_neither_counted_nor_pruned(self, pm):
        for i in range(10):
            await pm.insert_log_entries([_row(i, 500)])
        for i in range(10, 25):
            await pm.insert_log_entries([_row(i)])
        assert await _success_rows(pm) == 5
        assert await pm.count_error_entries(include_hidden=True) == 10

    async def test_duplicate_id_does_not_inflate_the_count(self, pm):
        await pm.insert_log_entries([_row(0)])
        for _ in range(20):
            await pm.insert_log_entries([_row(0)])  # ignored by INSERT OR IGNORE
        # 20 ignored rows must not push the cached count over the cap and
        # prune the one real row.
        assert await _success_rows(pm) == 1

    async def test_partial_duplicate_batch_recounts(self, pm):
        await pm.insert_log_entries([_row(0), _row(1)])
        await pm.insert_log_entries([_row(1), _row(2)])  # one duplicate
        assert await _success_rows(pm) == 3
        for i in range(3, 12):
            await pm.insert_log_entries([_row(i)])
        assert await _success_rows(pm) == 5

    async def test_bloated_store_is_pruned_by_the_first_insert(self, tmp_path):
        p = await PersistenceManager.create(
            str(tmp_path), success_max=1000, backup=False
        )
        await p.insert_log_entries([_row(i) for i in range(50)])
        p.success_max = 5  # cap lowered, as a config reload does
        await p.insert_log_entries([_row(100)])
        assert await _success_rows(p) == 5
        await p.close()

    @pytest.mark.parametrize("how", ["clear", "age", "batch"])
    async def test_deletion_paths_invalidate_the_cache(self, pm, how):
        for i in range(5):
            await pm.insert_log_entries([_row(i)])
        if how == "clear":
            await pm.clear_log()
        elif how == "age":
            await pm.cleanup_logs_by_age(1)  # everything is older than a day
        else:
            await pm.delete_batch("request_log", "1=1", (), limit=3)
        left = await _success_rows(pm)
        # the cache must follow the table, not stay at 5: refilling to the cap
        # must not prune early nor be allowed to exceed it
        for i in range(100, 120):
            await pm.insert_log_entries([_row(i)])
            assert await _success_rows(pm) <= 5
        assert await _success_rows(pm) == 5, left

    async def test_hidden_rows_still_count_toward_the_cap(self, pm):
        for i in range(5):
            await pm.insert_log_entries([_row(i)])
        await pm.add_hidden_range("request_log", "", "")
        await pm.insert_log_entries([_row(9)])
        assert await _success_rows(pm) == 5


class TestProfileMerge:
    async def _profile(self, pm, i=0):
        row = await pm._conn.execute_fetchone(
            "SELECT profile FROM request_log WHERE id = ?", (f"r{i:05d}",)
        )
        return json.loads(row[0]) if row and row[0] else None

    async def test_merge_is_shallow_replace_like_dict_update(self, pm):
        await pm.insert_log_entries([_row(0, profile={"a": {"x": 1}, "keep": 1})])
        await pm.update_entry_profile(
            "r00000", {"a": {"y": 2}, "n": None, "s": "é\u4e2d"}
        )
        assert await self._profile(pm) == {
            "a": {"y": 2},
            "keep": 1,
            "n": None,
            "s": "é中",
        }

    async def test_single_statement_and_one_commit(self, pm):
        await pm.insert_log_entries([_row(0, profile={"a": 1})])
        spy = _Spy(pm)
        commits = 0
        orig = pm._conn.commit

        async def commit():
            nonlocal commits
            commits += 1
            return await orig()

        pm._conn.commit = commit
        await pm.update_entry_profile("r00000", {"b": 2})
        assert len(spy.sql) == 1 and spy.sql[0].startswith("UPDATE request_log")
        assert commits == 1

    async def test_missing_row_is_a_quiet_noop(self, pm):
        await pm.update_entry_profile("nope", {"a": 1})

    async def test_null_or_malformed_stored_profile_starts_empty(self, pm):
        await pm.insert_log_entries([_row(0), _row(1)])
        await pm._conn.execute(
            "UPDATE request_log SET profile = '{not json' WHERE id='r00001'"
        )
        await pm._conn.commit()
        await pm.update_entry_profile("r00000", {"a": 1})
        await pm.update_entry_profile("r00001", {"a": 2})
        assert await self._profile(pm, 0) == {"a": 1}
        assert await self._profile(pm, 1) == {"a": 2}

    async def test_awkward_keys(self, pm):
        await pm.insert_log_entries([_row(0)])
        upd = {'q"uote': 1, "dot.ted": 2, "sp ace": 3, "$x": 4}
        await pm.update_entry_profile("r00000", upd)
        assert await self._profile(pm) == upd

    async def test_build_without_json_functions_falls_back(self, pm):
        from llm_rosetta_gateway._vendor import aiosqlite

        await pm.insert_log_entries([_row(0, profile={"a": {"x": 1}})])
        orig = pm._conn.execute

        async def no_json(sql, *a, **k):
            if "json_set" in str(sql):
                raise aiosqlite.OperationalError("no such function: json_set")
            return await orig(sql, *a, **k)

        pm._conn.execute = no_json
        await pm.update_entry_profile("r00000", {"a": {"y": 2}, "b": 1})
        pm._conn.execute = orig
        assert await self._profile(pm) == {"a": {"y": 2}, "b": 1}

    async def test_empty_update_changes_nothing(self, pm):
        await pm.insert_log_entries([_row(0, profile={"a": 1})])
        await pm.update_entry_profile("r00000", {})
        assert await self._profile(pm) == {"a": 1}


class TestWriteLock:
    async def test_log_insert_waits_for_a_transaction_block_and_survives_its_rollback(
        self, pm
    ):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def txn():
            with pytest.raises(RuntimeError):
                async with pm.transaction() as conn:
                    await conn.execute(
                        "INSERT INTO metrics (key, value) VALUES ('txn-k', '1')"
                    )
                    entered.set()
                    await release.wait()
                    raise RuntimeError("abort the unit")

        t = asyncio.create_task(txn())
        await entered.wait()
        ins = asyncio.create_task(pm.insert_log_entries([_row(1)]))
        await asyncio.sleep(0.05)
        assert not ins.done(), "the insert must queue behind the open unit"
        release.set()
        await t
        await asyncio.wait_for(ins, 5)
        assert await pm.get_log_entry("r00001") is not None  # not rolled back
        gone = await pm._conn.execute_fetchone(
            "SELECT 1 FROM metrics WHERE key='txn-k'"
        )
        assert gone is None  # the unit's own write was rolled back

    async def test_a_neighbour_commit_cannot_land_mid_unit(self, pm):
        """The unit's first write is invisible to other connections until it ends."""
        import sqlite3

        entered, release = asyncio.Event(), asyncio.Event()

        async def txn():
            async with pm.transaction() as conn:
                await conn.execute(
                    "INSERT INTO metrics (key, value) VALUES ('mid', '1')"
                )
                entered.set()
                await release.wait()

        t = asyncio.create_task(txn())
        await entered.wait()
        w = asyncio.create_task(pm.insert_log_entries([_row(2)]))
        await asyncio.sleep(0.05)
        other = sqlite3.connect(str(pm.db_path))
        try:
            assert (
                other.execute("SELECT 1 FROM metrics WHERE key='mid'").fetchone()
                is None
            )
        finally:
            other.close()
        release.set()
        await asyncio.gather(t, w)

    async def test_methods_inside_a_transaction_do_not_deadlock(self, pm):
        async def body():
            async with pm.transaction():
                await pm.add_hidden_range("request_log", "a", "b", "job")
                await pm.insert_log_entries([_row(3)])

        await asyncio.wait_for(body(), 5)
        assert await pm.get_log_entry("r00003") is not None

    async def test_cancelled_waiter_does_not_wedge_the_lock(self, pm):
        entered, release = asyncio.Event(), asyncio.Event()

        async def txn():
            async with pm.transaction():
                entered.set()
                await release.wait()

        t = asyncio.create_task(txn())
        await entered.wait()
        w = asyncio.create_task(pm.insert_log_entries([_row(4)]))
        await asyncio.sleep(0.02)
        w.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w
        release.set()
        await t
        await asyncio.wait_for(pm.insert_log_entries([_row(5)]), 5)
        assert await pm.get_log_entry("r00004") is None
        assert await pm.get_log_entry("r00005") is not None

    async def test_failed_write_releases_the_lock(self, pm):
        with pytest.raises(Exception):
            await pm.insert_log_entries([{"id": "bad"}])  # KeyError building the row
        await asyncio.wait_for(pm.insert_log_entries([_row(6)]), 5)

    async def test_concurrent_mixed_writers_lose_nothing(self, pm):
        async def worker(k):
            for j in range(10):
                i = k * 100 + j
                await pm.insert_log_entries([_row(i, 500)])
                await pm.update_entry_profile(f"r{i:05d}", {"k": k})
                async with pm.transaction() as conn:
                    await conn.execute(
                        "INSERT OR REPLACE INTO metrics (key, value) VALUES (?, ?)",
                        (f"w{k}-{j}", "1"),
                    )

        await asyncio.gather(*(worker(k) for k in range(8)))
        assert await pm.count_error_entries(include_hidden=True) == 80
        n = await pm._conn.execute_fetchone(
            "SELECT COUNT(*) FROM metrics WHERE key LIKE 'w%-%'"
        )
        assert n[0] == 80


class TestMaintenanceDoesNotStarveTheRequestPath:
    async def test_long_backfill_does_not_hold_the_write_lock(self, tmp_path):
        p = await PersistenceManager.create(
            str(tmp_path), success_max=100000, backup=False
        )
        await p.insert_log_entries([_row(i, 500) for i in range(50)])
        for i in range(400):
            await p.insert_error_dump(
                dump_id=f"d{i}",
                request_log_id=None,
                timestamp=_row(i % 50)["timestamp"],
                model="m",
                source_provider="chat_completions",
                target_provider="chat_completions",
                provider_name="x",
                status_code=500,
                error_phase="upstream",
                body_hash=None,
                response_text="",
                upstream_url="",
            )
        backfill = asyncio.create_task(p.backfill_error_dump_log_ids(window_seconds=5))
        await asyncio.sleep(0)
        await asyncio.wait_for(p.insert_log_entries([_row(9000)]), 5)
        assert not backfill.done(), "the insert had to wait for the whole backfill"
        assert await backfill == 400
        linked = await p._conn.execute_fetchone(
            "SELECT COUNT(*) FROM error_dumps WHERE request_log_id IS NOT NULL"
        )
        assert linked[0] == 400
        await p.close()


class TestReadConnection:
    async def test_a_committed_write_is_visible_to_the_next_read(self, pm):
        assert pm._read_conn is not None
        for i in range(5):
            await pm.insert_log_entries([_row(i)])
            entries, total = await pm.query_log_entries(limit=50, offset=0)
            assert total == i + 1
            assert await pm.get_log_entry(f"r{i:05d}") is not None

    async def test_a_unit_of_work_reads_its_own_uncommitted_writes(self, pm):
        async with pm.transaction() as conn:
            await conn.execute(
                "INSERT INTO metrics (key, value) VALUES ('mine', '{\"a\": 1}')"
            )
            seen = await pm.count_log_entries(include_hidden=True)  # same task: writer
            row = await pm._rconn().execute_fetchone(
                "SELECT value FROM metrics WHERE key = 'mine'"
            )
            assert row is not None and seen == 0
        # a task outside the unit uses the reader and sees only what committed
        assert await pm._rconn().execute_fetchone(
            "SELECT 1 FROM metrics WHERE key = 'mine'"
        )

    async def test_a_dashboard_read_does_not_queue_behind_a_busy_writer(self, pm):
        await pm.insert_log_entries([_row(0)])
        slow = asyncio.create_task(
            pm._conn.execute_fetchall(
                "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c "
                "WHERE x < 6000000) SELECT COUNT(*) FROM c"
            )
        )
        await asyncio.sleep(0.05)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        _, total = await pm.query_log_entries(limit=10, offset=0)
        waited = loop.time() - t0
        busy = not slow.done()
        await slow
        assert total == 1
        assert busy and waited < 0.5, (busy, waited)

    async def test_reads_fall_back_to_the_writer_without_a_reader(self, pm):
        assert pm._read_conn is not None
        await pm._read_conn.close()
        pm._read_conn = None
        await pm.insert_log_entries([_row(0)])
        assert (await pm.query_log_entries(limit=10, offset=0))[1] == 1

    async def test_close_closes_both_connections(self, tmp_path):
        p = await PersistenceManager.create(str(tmp_path), backup=False)
        reader = p._read_conn
        assert reader is not None
        await p.close()
        assert p._read_conn is None
        with pytest.raises(Exception):
            await reader.execute_fetchall("SELECT 1")

    async def test_the_reader_cannot_write(self, pm):
        assert pm._read_conn is not None
        with pytest.raises(Exception):
            await pm._read_conn.execute("DELETE FROM request_log")


class TestFailedUnitsAndCheckpoints:
    async def test_a_failed_write_is_rolled_back_not_left_for_the_next_commit(self, pm):
        orig = pm._conn.commit
        calls = {"n": 0}

        async def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("disk said no")
            return await orig()

        pm._conn.commit = flaky
        with pytest.raises(RuntimeError):
            await pm.insert_log_entries([_row(1)])
        pm._conn.commit = orig
        await pm.insert_log_entries([_row(2)])  # the next writer's commit
        assert await pm.get_log_entry("r00001") is None  # not landed by accident
        assert await pm.get_log_entry("r00002") is not None

    async def test_a_write_cancelled_before_it_ran_leaves_nothing(self, pm):
        # The writer is queued behind another unit and is cancelled before its
        # statements run: nothing of it may reach the next commit.
        async with pm.transaction():
            t = asyncio.create_task(pm.insert_log_entries([_row(1)]))
            await asyncio.sleep(0.01)
            t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        await pm.insert_log_entries([_row(2)])
        assert await pm.get_log_entry("r00001") is None
        assert await pm.get_log_entry("r00002") is not None

    async def test_a_write_cancelled_during_its_commit_is_not_left_pending(self, pm):
        # A commit already handed to the worker thread cannot be recalled (the
        # old per-write path committed it too, whatever the caller saw).  The
        # group commit therefore finishes it before the cancellation is
        # delivered, so the row is either durable or absent, never pending on
        # the shared connection for a stranger's commit to land.
        entered, release = asyncio.Event(), asyncio.Event()
        orig = pm._conn.commit

        async def slow_commit():
            entered.set()
            await release.wait()
            return await orig()

        pm._conn.commit = slow_commit
        t = asyncio.create_task(pm.insert_log_entries([_row(1)]))
        await entered.wait()
        t.cancel()
        await asyncio.sleep(0.01)
        assert not t.done()  # the commit is not abandoned half-way
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await t
        pm._conn.commit = orig
        assert not pm._conn.in_transaction  # nothing left pending
        await pm.insert_log_entries([_row(2)])
        assert await pm.get_log_entry("r00001") is not None
        assert await pm.get_log_entry("r00002") is not None

    async def test_checkpoint_does_not_wait_behind_a_reader(self, pm):
        import sqlite3
        import time

        await pm.insert_log_entries([_row(i) for i in range(50)])
        reader = sqlite3.connect(str(pm.db_path))
        reader.execute("BEGIN")
        reader.execute(
            "SELECT COUNT(*) FROM request_log"
        ).fetchall()  # holds a snapshot
        await pm.insert_log_entries([_row(99)])  # new WAL frames past the snapshot
        t0 = time.monotonic()
        row = await pm._checkpoint_truncate()
        assert time.monotonic() - t0 < 1.5
        assert row is not None and row[0] == 1  # busy, reported not waited for
        timeout = await pm._conn.execute_fetchone("PRAGMA busy_timeout")
        assert timeout[0] == 5000
        reader.close()

    async def test_prune_leaves_an_exact_cached_count(self, tmp_path):
        p = await PersistenceManager.create(
            str(tmp_path), success_max=1000, backup=False
        )
        await p.insert_log_entries([_row(i) for i in range(1003)])
        assert p._success_count == await _success_rows(p)
        await p.close()


class TestProfileEdgeCases:
    async def _roundtrip(self, pm, update):
        await pm.insert_log_entries([_row(0, profile={"keep": 1})])
        await pm.update_entry_profile("r00000", update)
        row = await pm._conn.execute_fetchone(
            "SELECT profile FROM request_log WHERE id = 'r00000'"
        )
        return json.loads(row[0])

    async def test_backslash_key_matches_dict_update(self, pm):
        got = await self._roundtrip(pm, {"a\\b": 1})
        assert got == {"keep": 1, "a\\b": 1}

    async def test_nan_matches_dict_update(self, pm):
        got = await self._roundtrip(pm, {"x": float("nan")})
        assert got["keep"] == 1 and got["x"] != got["x"]  # NaN survives, not null
