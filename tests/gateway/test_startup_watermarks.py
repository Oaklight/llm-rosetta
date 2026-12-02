"""The two persisted progress watermarks: counter convergence and backfill skips.

Both exist to make a start with nothing to repair cost O(1).  What is pinned
here is what each one may and may not skip:

- the counter watermark must still catch a run whose requests reached the log
  but whose counters were never flushed (a crash), and a completed rebuild must
  leave the store consistent with the check that triggered it;
- the backfill watermark must still repair the rows above it, must not advance
  past a step that failed, and must not bind an operator's manual re-run.

The exported counters are deliberately untouched: nothing here changes what an
operator's dashboard shows.
"""

from __future__ import annotations

from types import SimpleNamespace

from llm_rosetta_gateway.app.admin_services import _init_persistence
from llm_rosetta_gateway.maintenance.startup import DeferredStartup
from llm_rosetta_gateway.observability import MetricsCollector, PersistenceManager
from llm_rosetta_gateway.routing import ModelRoute, ProviderEntry


def _row(i: int, *, model: str = "gpt-4o", provider_name: str | None = "OpenAI"):
    return {
        "id": f"rl-{i:06d}",
        "timestamp": f"2026-11-19T00:00:{i:02d}+00:00",
        "model": model,
        "source_provider": "chat_completions",
        "target_provider": "chat_completions",
        "target_provider_name": provider_name,
        "is_stream": False,
        "status_code": 200,
        "duration_ms": 12.0,
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }


async def _store(tmp_path, rows: int, **kwargs) -> PersistenceManager:
    pm = await PersistenceManager.create(str(tmp_path), backup=False)
    await pm.insert_log_entries([_row(i, **kwargs) for i in range(rows)])
    return pm


def _config(models: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        providers={},
        models=models or {},
        model_upstream_names={},
        request_log={},
        ops_log={},
    )


def _config_with_model() -> SimpleNamespace:
    return _config(
        {
            "gpt-4o": ModelRoute(
                providers=[ProviderEntry(name="OpenAI")], route_id="gpt-4o"
            )
        }
    )


async def _needed(tmp_path) -> bool:
    result = await _init_persistence(_config(), None, str(tmp_path), MetricsCollector())
    assert result is not None
    pm, needed = result
    await pm.close()
    return needed


# ---------------------------------------------------------------------------
# The counter watermark
# ---------------------------------------------------------------------------


class TestCounterDriftDetection:
    """The case the check exists for: log rows whose counters were never saved."""

    async def test_a_crash_between_flushes_is_still_detected(self, tmp_path):
        """This is the test that reds if the watermark check is removed.

        Five rows reached the log; the saved counters (and their watermark)
        cover four — exactly a process that wrote a row after its last flush
        and then died.
        """
        pm = await _store(tmp_path, 5)
        await pm.save_metrics(MetricsCollector().export_counters())
        await pm.save_counter_watermark(4)
        await pm.close()

        assert await _needed(tmp_path) is True

    async def test_a_row_written_after_the_last_flush_is_detected(self, tmp_path):
        """A crash between a request's write and the counter flush.

        The saved pair (counters, watermark) covers five rows; the sixth
        reached the log but its counters were never saved.  This is the exact
        case the count exists for, and the one a check that trusted the
        watermark blindly, without comparing it to the log, would miss.
        """
        pm = await _store(tmp_path, 5)
        await pm.save_metrics(MetricsCollector().export_counters())
        await pm.save_counter_watermark(5)
        await pm.insert_log_entries([_row(5)])
        await pm.close()

        assert await _needed(tmp_path) is True

    async def test_a_clean_shutdown_is_not_drift(self, tmp_path):
        """Five rows, five counted: no rebuild, whatever ``lifetime`` says."""
        pm = await _store(tmp_path, 5)
        counters = MetricsCollector().export_counters()
        counters["lifetime_total_requests"] = 3  # lagging, as production did
        await pm.save_metrics(counters)
        await pm.save_counter_watermark(5)
        await pm.close()

        assert await _needed(tmp_path) is False, (
            "the watermark is the repairable quantity; a lagging lifetime must "
            "not rebuild forever"
        )

    async def test_a_store_without_a_watermark_answers_as_the_old_rule_did(
        self, tmp_path
    ):
        pm = await _store(tmp_path, 5)
        counters = MetricsCollector().export_counters()
        counters["lifetime_total_requests"] = 4
        await pm.save_metrics(counters)  # no watermark written
        await pm.close()

        assert await _needed(tmp_path) is True, "lifetime < log is the old answer"

    async def test_a_legacy_store_that_was_never_short_does_not_rebuild(self, tmp_path):
        pm = await _store(tmp_path, 5)
        counters = MetricsCollector().export_counters()
        counters["lifetime_total_requests"] = 9
        await pm.save_metrics(counters)
        await pm.close()

        assert await _needed(tmp_path) is False


class TestRebuildConvergence:
    async def test_a_completed_rebuild_leaves_the_check_satisfied(self, tmp_path):
        """The whole point: repair the invariant that gated the repair."""
        pm = await _store(tmp_path, 5)
        await pm.save_metrics(MetricsCollector().export_counters())
        await pm.save_counter_watermark(4)
        await pm.close()

        app = SimpleNamespace()
        metrics = MetricsCollector()
        app.metrics = metrics
        app.persistence = await PersistenceManager.create(str(tmp_path), backup=False)
        startup = DeferredStartup(_config(), app)
        startup._pending_tasks.add("counter_rebuild")

        await startup._rebuild_counters()

        assert await app.persistence.load_counter_watermark() == 5
        assert metrics.total_requests == 5
        await app.persistence.close()

        assert await _needed(tmp_path) is False, (
            "the next start must not rebuild the same rows"
        )

    async def test_the_watermark_does_not_change_the_exported_counters(self, tmp_path):
        """An operator's numbers keep the meaning they had."""
        pm = await _store(tmp_path, 5)
        counters = MetricsCollector().export_counters()
        counters["lifetime_total_requests"] = 4
        await pm.save_metrics(counters)
        await pm.save_counter_watermark(4)
        await pm.close()

        app = SimpleNamespace()
        app.metrics = MetricsCollector()
        app.metrics.load_counters(counters)
        app.persistence = await PersistenceManager.create(str(tmp_path), backup=False)
        startup = DeferredStartup(_config(), app)
        startup._pending_tasks.add("counter_rebuild")
        await startup._rebuild_counters()

        exported = app.metrics.export_counters()
        expected = MetricsCollector()
        expected.rebuild_counters(
            [
                {
                    "model": "gpt-4o",
                    "source_provider": "chat_completions",
                    "target_provider": "chat_completions",
                    "target_provider_name": "OpenAI",
                    "is_stream": False,
                    "status_code": 200,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "cache_read_tokens": 0,
                    "cache_creation_tokens": 0,
                    "reasoning_tokens": 0,
                }
            ]
            * 5
        )
        expected = expected.export_counters()

        assert exported.pop("lifetime_total_requests") == 4, (
            "lifetime is monotonic and is not rewritten from the log"
        )
        expected.pop("lifetime_total_requests")
        assert exported == expected, (
            "everything the rebuild computes from the rows is unchanged by the "
            "watermark"
        )
        await app.persistence.close()


# ---------------------------------------------------------------------------
# The backfill watermark
# ---------------------------------------------------------------------------


class TestBackfillStore:
    async def test_a_second_pass_with_nothing_above_the_mark_is_a_no_op(self, tmp_path):
        pm = await _store(tmp_path, 5, provider_name=None)
        repaired = await pm.backfill_provider_names({"gpt-4o": "OpenAI"})
        assert repaired == 5
        marks = await pm.table_max_rowids()
        await pm.save_backfill_watermarks(marks)

        again = await pm.backfill_provider_names(
            {"gpt-4o": "OpenAI"}, since_rowid=marks["request_log"]
        )

        assert again == 0
        await pm.close()

    async def test_rows_above_the_mark_are_still_repaired(self, tmp_path):
        pm = await _store(tmp_path, 3, provider_name=None)
        await pm.backfill_provider_names({"gpt-4o": "OpenAI"})
        mark = (await pm.table_max_rowids())["request_log"]
        await pm.save_backfill_watermarks({"request_log": mark})
        # An old-build row lands after the mark, still unnamed.
        await pm.insert_log_entries([_row(99, provider_name=None)])

        repaired = await pm.backfill_provider_names(
            {"gpt-4o": "OpenAI"}, since_rowid=mark
        )

        assert repaired == 1
        await pm.close()

    async def test_an_unbounded_pass_is_what_a_re_run_uses(self, tmp_path):
        """The admin re-run must repair rows the watermark covers."""
        pm = await _store(tmp_path, 3, provider_name=None)
        await pm.backfill_provider_names({"gpt-4o": "OpenAI"})
        mark = (await pm.table_max_rowids())["request_log"]
        await pm.save_backfill_watermarks({"request_log": mark})
        # Pretend an earlier run missed a row: clear one behind the mark.
        await pm._conn.execute(
            "UPDATE request_log SET target_provider_name = NULL WHERE id = 'rl-000001'"
        )
        await pm._conn.commit()

        bounded = await pm.backfill_provider_names(
            {"gpt-4o": "OpenAI"}, since_rowid=mark
        )
        unbounded = await pm.backfill_provider_names({"gpt-4o": "OpenAI"})

        assert bounded == 0
        assert unbounded == 1
        await pm.close()

    async def test_the_token_repair_honours_the_mark(self, tmp_path):
        """The second bounded repair, to prove the bound is not one step's."""
        pm = await _store(tmp_path, 3)
        await pm._conn.execute("UPDATE request_log SET total_tokens = NULL")
        await pm._conn.commit()
        mark = (await pm.table_max_rowids())["request_log"]
        await pm.save_backfill_watermarks({"request_log": mark})

        # Every row is behind the mark, so a bounded pass repairs nothing.
        assert await pm.backfill_total_tokens(since_rowid=mark) == 0
        assert await pm.backfill_total_tokens() == 3
        await pm.close()

    async def test_the_error_dump_repair_honours_its_own_table_mark(self, tmp_path):
        pm = await _store(tmp_path, 1)
        await pm.insert_error_dump(
            dump_id="d1",
            request_log_id=None,
            timestamp="2026-11-19T00:00:00+00:00",
            model="gpt-4o",
            source_provider="chat_completions",
            target_provider="chat_completions",
            provider_name=None,
            status_code=200,
            error_phase="upstream",
            body_hash=None,
            response_text=None,
            upstream_url=None,
        )
        mark = await pm.table_max_rowid("error_dumps")
        assert mark == 1
        assert (
            await pm.backfill_error_dump_log_ids(model_aliases={}, since_rowid=mark)
            == 0
        )
        # Unbounded, the dump can still be linked.
        assert await pm.backfill_error_dump_log_ids(model_aliases={}) == 1
        await pm.close()


class _App:
    def __init__(self, persistence, keystore=None) -> None:
        self.persistence = persistence
        self.keystore = keystore
        self.gateway_config = None
        self.metrics = None
        self._counter_rebuild_needed = False
        self._token_refresh_tasks: list = []


class TestTheRunnerRecordsProgress:
    async def test_a_clean_pass_advances_the_mark_and_the_next_start_skips(
        self, tmp_path
    ):
        pm = await _store(tmp_path, 4, provider_name=None)
        startup = DeferredStartup(_config_with_model(), _App(pm))
        startup._pending_tasks.add("backfills")

        await startup._run_backfills()

        marks = await pm.load_backfill_watermarks()
        assert marks is not None
        assert marks["request_log"] == (await pm.table_max_rowids())["request_log"]
        assert startup.maintenance_summary()["state"] == "done"
        await pm.close()

    async def test_a_failed_step_does_not_advance_the_mark(self, tmp_path):
        """Otherwise the rows it never reached would be skipped forever."""
        pm = await _store(tmp_path, 4, provider_name=None)
        startup = DeferredStartup(_config_with_model(), _App(pm))
        startup._pending_tasks.add("backfills")

        async def explode(*_a, **_k):
            raise RuntimeError("database is locked")

        pm.backfill_total_tokens = explode  # ty: ignore[invalid-assignment]
        await startup._run_backfills()

        assert await pm.load_backfill_watermarks() is None
        assert startup.maintenance_summary()["state"] == "partial"
        await pm.close()

    async def test_the_registry_still_reports_every_step(self, tmp_path):
        pm = await _store(tmp_path, 4, provider_name=None)
        startup = DeferredStartup(_config_with_model(), _App(pm))
        startup._pending_tasks.add("backfills")

        await startup._run_backfills()

        names = [step["name"] for step in startup.maintenance_summary()["steps"]]
        assert "request_log.backfill_provider_names" in names
        assert "request_log.backfill_total_tokens" in names
        assert "error_dumps.backfill_log_ids" in names
        await pm.close()

    async def test_the_context_carries_the_stored_marks(self, tmp_path):
        """The runner, not the steps, reads the mark from the store."""
        pm = await _store(tmp_path, 4, provider_name=None)
        await pm.save_backfill_watermarks({"request_log": 2, "error_dumps": 1})
        seen: dict[str, object] = {}

        async def capture(mapping, *, since_rowid=None):
            seen["since"] = since_rowid
            return 0

        pm.backfill_provider_names = capture  # ty: ignore[invalid-assignment]
        startup = DeferredStartup(_config_with_model(), _App(pm))
        startup._pending_tasks.add("backfills")

        await startup._run_backfills()

        assert seen["since"] == 2
        await pm.close()

    async def test_a_runtime_flush_advances_the_mark_only_after_a_clean_pass(
        self, tmp_path
    ):
        pm = await _store(tmp_path, 2, provider_name=None)
        startup = DeferredStartup(_config_with_model(), _App(pm))

        assert startup.backfill_mark_is_current() is False
        assert await pm.advance_backfill_watermarks() is None

        startup._pending_tasks.add("backfills")
        await startup._run_backfills()

        assert startup.backfill_mark_is_current() is True
        advanced = await pm.advance_backfill_watermarks()
        assert advanced == await pm.table_max_rowids()
        await pm.close()
