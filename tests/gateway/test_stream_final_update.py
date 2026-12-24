"""A stream's final write-back is one statement and one commit.

The row is written when the handler returns, before a stream's body runs.  What
only the body knows (the stream metrics, the first-chunk time, the token usage)
used to be written back as three ``UPDATE`` + ``commit`` units.  These tests pin
that the one write sets the same columns the three did, leaves absent parts
alone, and still lands on every way a stream can end.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from llm_rosetta_gateway.observability import (
    PersistenceManager,
    RequestLog,
    RequestLogEntry,
)
from llm_rosetta_gateway.middleware.request_context import (
    RequestContext,
    request_context_var,
)
from llm_rosetta_gateway.proxy import _stream_event_generator


@pytest.fixture()
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path))
    yield manager
    await manager.close()


def _row(row_id: str = "r1", **extra):
    row = {
        "id": row_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "m",
        "source_provider": "s",
        "target_provider": "t",
        "is_stream": True,
        "status_code": 200,
        "duration_ms": 12.0,
    }
    row.update(extra)
    return row


def _count_commits(pm: PersistenceManager) -> list[int]:
    """Wrap the writer connection's ``commit`` and count its calls."""
    counter = [0]
    real = pm._conn.commit

    async def counting() -> None:
        counter[0] += 1
        await real()

    pm._conn.commit = counting  # type: ignore[method-assign]  # ty: ignore[invalid-assignment]
    return counter


class TestFinalizeEntry:
    async def test_all_three_parts_are_one_commit(self, pm):
        await pm.insert_log_entries([_row(profile={"a": 1})])
        commits = _count_commits(pm)

        await pm.finalize_entry(
            "r1",
            profile={"stream_duration_ms": 900.5, "stream_complete": True},
            ttft_ms=88.25,
            usage={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "cache_read_tokens": 3,
            },
        )

        assert commits[0] == 1
        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["profile"] == {
            "a": 1,
            "stream_duration_ms": 900.5,
            "stream_complete": True,
        }
        assert e["ttft_ms"] == 88.25
        assert (e["input_tokens"], e["output_tokens"], e["total_tokens"]) == (10, 5, 15)
        assert e["cache_read_tokens"] == 3
        # A ledger column the usage did not name is NULL, as a first write
        # would have left it (and the row omits a NULL optional field).
        assert "cache_creation_tokens" not in e
        assert "reasoning_tokens" not in e

    async def test_an_absent_part_leaves_its_columns_alone(self, pm):
        await pm.insert_log_entries(
            [
                _row(
                    profile={"keep": True},
                    ttft_ms=50.0,
                    input_tokens=7,
                    output_tokens=8,
                    total_tokens=15,
                )
            ]
        )

        await pm.finalize_entry("r1", profile={"x": 1})
        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["profile"] == {"keep": True, "x": 1}
        assert e["ttft_ms"] == 50.0
        assert e["input_tokens"] == 7

        await pm.finalize_entry("r1", ttft_ms=60.0)
        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["ttft_ms"] == 60.0
        assert e["profile"] == {"keep": True, "x": 1}
        assert e["output_tokens"] == 8

        await pm.finalize_entry(
            "r1", usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
        )
        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["total_tokens"] == 3
        assert e["ttft_ms"] == 60.0

    async def test_nothing_to_write_is_not_a_commit(self, pm):
        await pm.insert_log_entries([_row()])
        commits = _count_commits(pm)

        await pm.finalize_entry("r1")
        await pm.finalize_entry("r1", profile={})

        assert commits[0] == 0

    async def test_a_missing_row_is_not_an_error_or_a_commit(self, pm):
        commits = _count_commits(pm)

        await pm.finalize_entry(
            "nope",
            profile={"a": 1},
            ttft_ms=1.0,
            usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )
        await pm.finalize_entry("nope", profile={"a\\b": float("nan")})

        assert commits[0] == 0

    @pytest.mark.parametrize(
        "update",
        [
            {"a\\b": 1},  # a backslash in a key: SQLite's JSON path would unescape it
            {'q"k': 1},
            {"n": float("nan")},  # json() maps NaN to null; dict.update keeps it
        ],
    )
    async def test_keys_the_json_path_cannot_carry_merge_in_python(self, pm, update):
        await pm.insert_log_entries([_row(profile={"a": 1})])
        commits = _count_commits(pm)

        await pm.finalize_entry(
            "r1",
            profile=update,
            ttft_ms=5.0,
            usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )

        assert commits[0] == 1
        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["ttft_ms"] == 5.0
        assert e["total_tokens"] == 3
        assert e["profile"]["a"] == 1
        key = next(iter(update))
        assert key in e["profile"]

    async def test_a_non_object_stored_profile_starts_from_empty(self, pm):
        await pm.insert_log_entries([_row()])
        await pm._conn.execute(
            "UPDATE request_log SET profile = '[1, 2]' WHERE id = 'r1'"
        )
        await pm._conn.commit()

        await pm.finalize_entry("r1", profile={"x": 1})

        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["profile"] == {"x": 1}

    async def test_a_profile_value_that_is_not_json_costs_only_its_key(self, pm):
        """Old: ttft and usage landed even when the profile could not."""
        await pm.insert_log_entries([_row(profile={"k": 1})])

        await pm.finalize_entry(
            "r1",
            profile={"good": 1, "bad": {1, 2}},
            ttft_ms=5.0,
            usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )

        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["profile"] == {"k": 1, "good": 1}
        assert e["ttft_ms"] == 5.0
        assert e["total_tokens"] == 3

    async def test_only_unserialisable_keys_still_write_ttft_and_usage(self, pm):
        await pm.insert_log_entries([_row(profile={"k": 1})])

        await pm.finalize_entry(
            "r1",
            profile={"bad": object()},
            ttft_ms=5.0,
            usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )

        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["profile"] == {"k": 1}
        assert e["ttft_ms"] == 5.0
        assert e["output_tokens"] == 2

    async def test_a_build_without_json_functions_merges_in_python(self, pm):
        """The ``json_set`` failure retries as one Python-merged statement."""
        from llm_rosetta_gateway._vendor import aiosqlite

        await pm.insert_log_entries([_row(profile={"a": 1})])
        real = pm._conn.execute
        refused = []

        async def execute(sql, *args, **kwargs):
            if "json_set" in sql:
                refused.append(sql)
                raise aiosqlite.OperationalError("no such function: json_set")
            return await real(sql, *args, **kwargs)

        pm._conn.execute = execute  # type: ignore[method-assign]  # ty: ignore[invalid-assignment]
        commits = _count_commits(pm)

        await pm.finalize_entry(
            "r1",
            profile={"b": 2},
            ttft_ms=7.5,
            usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )

        assert len(refused) == 1
        assert commits[0] == 1
        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["profile"] == {"a": 1, "b": 2}
        assert e["ttft_ms"] == 7.5
        assert e["total_tokens"] == 3

    async def test_a_json_free_build_that_still_fails_raises(self, pm):
        """The retry happens once; a second failure is not swallowed."""
        from llm_rosetta_gateway._vendor import aiosqlite

        await pm.insert_log_entries([_row()])

        async def execute(sql, *args, **kwargs):
            raise aiosqlite.OperationalError("json is broken, so is the disk")

        pm._conn.execute = execute  # type: ignore[method-assign]  # ty: ignore[invalid-assignment]

        with pytest.raises(aiosqlite.OperationalError):
            await pm.finalize_entry("r1", profile={"a": 1})

    async def test_a_stream_that_reports_only_output_tokens_is_recorded(self, pm):
        """Before: the three-argument ``update_usage`` raised ``TypeError`` for
        this usage (no input count), the stream's best-effort ``except``
        swallowed it, and the row kept NULL token columns although the
        metrics counter had counted them.  Now the row carries them."""
        from llm_rosetta.contracts.usage import usage_columns

        columns = usage_columns({"completion_tokens": 5})
        assert "input_tokens" not in columns
        await pm.insert_log_entries([_row()])

        await pm.finalize_entry("r1", usage=columns)

        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["output_tokens"] == 5
        assert e["total_tokens"] == 5
        assert "input_tokens" not in e

    async def test_update_entry_profile_is_the_profile_only_form(self, pm):
        await pm.insert_log_entries([_row(profile={"a": 1})])
        await pm.update_entry_profile("r1", {"b": 2})
        e = await pm.get_log_entry("r1")
        assert e is not None
        assert e["profile"] == {"a": 1, "b": 2}


class TestDurability:
    """What a hard kill can lose is the final write, never the row."""

    async def test_the_row_is_visible_before_and_the_final_state_after(self, tmp_path):
        manager = await PersistenceManager.create(str(tmp_path))
        try:
            await manager.insert_log_entries([_row(output_tokens=None)])

            def read() -> tuple:
                # A separate process-level connection: only committed data shows.
                conn = sqlite3.connect(str(manager.db_path))
                try:
                    return conn.execute(
                        "SELECT ttft_ms, total_tokens, profile FROM request_log"
                    ).fetchone()
                finally:
                    conn.close()

            assert read() == (None, None, None)

            await manager.finalize_entry(
                "r1",
                profile={"stream_complete": True},
                ttft_ms=12.5,
                usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
            )

            ttft, total, profile = read()
            assert (ttft, total) == (12.5, 3)
            assert json.loads(profile) == {"stream_complete": True}
        finally:
            await manager.close()


class TestInMemoryLog:
    async def test_the_in_memory_log_takes_the_same_write(self):
        log = RequestLog(persistence=None)
        entry = RequestLogEntry.create(
            model="m",
            source_provider="s",
            target_provider="t",
            is_stream=True,
            status_code=200,
            duration_ms=5.0,
            profile={"a": 1},
        )
        await log.add(entry)

        await log.finalize_stream(
            entry.id,
            profile={"b": 2},
            ttft_ms=3.14159,
            usage={"input_tokens": 4, "output_tokens": 5, "total_tokens": 9},
        )

        got = await log.get_entry(entry.id)
        assert got is not None
        assert got["profile"] == {"a": 1, "b": 2}
        assert got["ttft_ms"] == 3.14
        assert got["total_tokens"] == 9


class _Stream:
    """An upstream stream that yields *chunks*, then ends or raises."""

    status_code = 200

    def __init__(self, chunks, error: BaseException | None = None):
        self._chunks = list(chunks)
        self._error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._chunks:
            return self._chunks.pop(0)
        if self._error is not None:
            raise self._error
        raise StopAsyncIteration


def _processor():
    processor = MagicMock()
    # One event per chunk, so a consumer sees output while the stream runs.
    processor.process_chunk.return_value = [{"e": 1}]
    processor.get_accumulated_usage.return_value = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    return processor


async def _logged(pm: PersistenceManager) -> tuple[RequestLog, str]:
    log = RequestLog(persistence=pm)
    entry = RequestLogEntry.create(
        model="m",
        source_provider="chat_completions",
        target_provider="chat_completions",
        is_stream=True,
        status_code=200,
        duration_ms=4.0,
    )
    await log.add(entry)
    return log, entry.id


def _generator(stream, log, entry_id):
    return _stream_event_generator(
        source_provider="chat_completions",
        stream=stream,
        processor=_processor(),
        model="m",
        format_sse=lambda event: "x",
        entry_id=entry_id,
        request_log=log,
    )


class TestStreamEndings:
    """Each way a stream ends writes its final state once."""

    async def test_a_completed_stream(self, pm):
        log, entry_id = await _logged(pm)
        commits = _count_commits(pm)

        async for _ in _generator(_Stream([{"a": 1}, {"a": 2}]), log, entry_id):
            pass

        assert commits[0] == 1
        e = await pm.get_log_entry(entry_id)
        assert e is not None
        assert e["profile"]["stream_complete"] is True
        assert e["profile"]["stream_chunks"] == 2
        assert e["profile"]["stream_ttfb_ms"] == e["ttft_ms"]
        assert e["profile"]["stream_duration_ms"] >= e["ttft_ms"]
        assert (e["input_tokens"], e["output_tokens"], e["total_tokens"]) == (10, 5, 15)

    async def test_an_upstream_error_mid_stream(self, pm):
        log, entry_id = await _logged(pm)
        commits = _count_commits(pm)

        with pytest.raises(RuntimeError):
            async for _ in _generator(
                _Stream([{"a": 1}], error=RuntimeError("boom")), log, entry_id
            ):
                pass

        assert commits[0] == 1
        e = await pm.get_log_entry(entry_id)
        assert e is not None
        assert e["profile"]["stream_complete"] is False
        assert e["profile"]["stream_error"] == "boom"
        assert e["profile"]["stream_chunks"] == 1
        assert e["total_tokens"] == 15

    async def test_a_client_that_leaves_early(self, pm):
        log, entry_id = await _logged(pm)
        commits = _count_commits(pm)

        generator = _generator(_Stream([{"a": 1}, {"a": 2}, {"a": 3}]), log, entry_id)
        async for _ in generator:
            break
        await generator.aclose()

        assert commits[0] == 1
        e = await pm.get_log_entry(entry_id)
        assert e is not None
        # Left after the first chunk's event: one chunk seen, not complete.
        assert e["profile"]["stream_chunks"] == 1
        assert e["profile"]["stream_complete"] is True
        assert e["ttft_ms"] == e["profile"]["stream_ttfb_ms"]

    async def test_a_stream_with_no_chunks_leaves_the_ttft_column_empty(self, pm):
        log, entry_id = await _logged(pm)

        async for _ in _generator(_Stream([]), log, entry_id):
            pass

        e = await pm.get_log_entry(entry_id)
        assert e is not None
        assert "ttft_ms" not in e
        assert "stream_ttfb_ms" not in e["profile"]
        assert e["profile"]["stream_chunks"] == 0

    async def test_a_cancelled_consumer_still_finalizes(self, pm):
        """A task cancelled mid-stream still runs the generator's ``finally``."""
        log, entry_id = await _logged(pm)
        started = asyncio.Event()

        class _Hang(_Stream):
            async def __anext__(self):
                if self._chunks:
                    return self._chunks.pop(0)
                started.set()
                await asyncio.sleep(3600)

        async def consume():
            async for _ in _generator(_Hang([{"a": 1}]), log, entry_id):
                pass

        task = asyncio.ensure_future(consume())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        e = await pm.get_log_entry(entry_id)
        assert e is not None
        assert e["profile"]["stream_complete"] is True
        assert e["profile"]["stream_chunks"] == 1
        assert e["total_tokens"] == 15

    async def test_a_write_that_fails_does_not_fail_the_response(self):
        """The stream ends normally and the usage counter still runs."""
        from llm_rosetta_gateway.observability.metrics import MetricsCollector

        log = MagicMock()

        async def refuse(*args, **kwargs):
            raise RuntimeError("store is gone")

        log.finalize_stream = refuse
        metrics = MetricsCollector()

        out = [
            part
            async for part in _stream_event_generator(
                source_provider="chat_completions",
                stream=_Stream([{"a": 1}]),
                processor=_processor(),
                model="m",
                format_sse=lambda event: "x",
                entry_id="entry-1",
                request_log=log,
                metrics=metrics,
            )
        ]

        assert out is not None
        assert metrics.total_tokens == 15


class TestTimeToHeaders:
    """The client-visible time to headers rides the stream's one write."""

    @staticmethod
    def _context(ttfb_ms):
        ctx = RequestContext(
            request_id="r", client_ip="127.0.0.1", api_format=None, is_admin=False
        )
        ctx.timing.ttfb_ms = ttfb_ms
        return ctx

    async def test_it_is_written_in_the_final_commit_and_marked(self, pm):
        log, entry_id = await _logged(pm)
        ctx = self._context(41.5)
        token = request_context_var.set(ctx)
        try:
            commits = _count_commits(pm)
            async for _ in _generator(_Stream([{"a": 1}]), log, entry_id):
                pass
        finally:
            request_context_var.reset(token)

        assert commits[0] == 1
        e = await pm.get_log_entry(entry_id)
        assert e is not None
        assert e["profile"]["ttfb_ms"] == 41.5
        assert e["profile"]["stream_complete"] is True
        assert ctx.timing.persisted is True

    async def test_a_failed_write_is_not_marked_so_the_hook_can_retry(self):
        log = MagicMock()

        async def boom(*args, **kwargs):
            raise RuntimeError("disk full")

        log.finalize_stream = boom
        ctx = self._context(7.0)
        token = request_context_var.set(ctx)
        try:
            async for _ in _generator(_Stream([{"a": 1}]), log, "r1"):
                pass
        finally:
            request_context_var.reset(token)

        assert ctx.timing.persisted is False

    async def test_without_a_request_context_nothing_is_added(self, pm):
        log, entry_id = await _logged(pm)
        async for _ in _generator(_Stream([{"a": 1}]), log, entry_id):
            pass
        e = await pm.get_log_entry(entry_id)
        assert e is not None
        assert "ttfb_ms" not in e["profile"]
