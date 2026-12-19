"""Tests for the observability MetricsCollector (standalone, no gateway)."""

from datetime import datetime, timezone

import pytest

from llm_rosetta_gateway.observability import MetricsCollector
from llm_rosetta_gateway.observability.metrics import _RollingWindow


class TestRollingWindow:
    def test_record_and_get_series(self):
        w = _RollingWindow(window_seconds=300)
        w.record(100.0, is_error=False)
        w.record(200.0, is_error=True)
        series = w.get_series(seconds=5)
        assert len(series) == 5
        last = series[-1]
        assert last["count"] == 2
        assert last["errors"] == 1
        assert last["avg_ms"] == 150.0

    def test_empty_series(self):
        w = _RollingWindow()
        series = w.get_series(seconds=10)
        assert len(series) == 10
        assert all(s["count"] == 0 for s in series)


class TestMetricsCollector:
    def test_record_and_snapshot(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=150.0,
            is_stream=False,
        )
        snap = m.snapshot(series_seconds=5)
        assert snap["total_requests"] == 1
        assert snap["total_errors"] == 0

    def test_export_load_roundtrip(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=50.0,
            is_stream=True,
        )
        exported = m.export_counters()

        m2 = MetricsCollector()
        m2.load_counters(exported)
        assert m2.total_requests == 1
        assert m2.total_streams == 1

    def test_provider_health(self):
        m = MetricsCollector()
        for _ in range(15):
            m.record_request(
                model="gpt-4o",
                source="openai_chat",
                target="anthropic",
                status_code=500,
                duration_ms=100.0,
                is_stream=False,
                provider_name="test-provider",
                error_detail="fail",
            )
        assert m.any_critical_provider()
        health = m.provider_health_snapshot()
        assert health["test-provider"]["status"] == "critical"

    def test_rebuild_counters(self):
        m = MetricsCollector()
        rows = [
            {
                "model": "gpt-4o",
                "source_provider": "openai_chat",
                "target_provider": "anthropic",
                "target_provider_name": "My Anthropic",
                "is_stream": False,
                "status_code": 200,
            },
            {
                "model": "gpt-4o",
                "source_provider": "openai_chat",
                "target_provider": "anthropic",
                "target_provider_name": "My Anthropic",
                "is_stream": True,
                "status_code": 500,
            },
        ]
        count = m.rebuild_counters(rows)
        assert count == 2
        assert m.total_requests == 2
        assert m.total_errors == 1
        assert m.total_streams == 1

    def test_record_disconnect(self):
        m = MetricsCollector()
        assert m.total_client_disconnects == 0
        m.record_disconnect()
        m.record_disconnect()
        assert m.total_client_disconnects == 2

    def test_disconnect_in_snapshot(self):
        m = MetricsCollector()
        m.record_disconnect()
        snap = m.snapshot(series_seconds=1)
        assert snap["total_client_disconnects"] == 1

    def test_disconnect_export_load_roundtrip(self):
        m = MetricsCollector()
        m.record_disconnect()
        m.record_disconnect()
        m.record_disconnect()
        exported = m.export_counters()
        assert exported["total_client_disconnects"] == 3

        m2 = MetricsCollector()
        m2.load_counters(exported)
        assert m2.total_client_disconnects == 3

    def test_disconnect_not_rebuilt_from_rows(self):
        m = MetricsCollector()
        m.record_disconnect()
        m.rebuild_counters([])
        assert m.total_client_disconnects == 0


class TestLifetimeCounters:
    def _record(self, m, status=200):
        m.record_request(
            model="m",
            source="s",
            target="t",
            status_code=status,
            duration_ms=1.0,
            is_stream=False,
            provider_name="p",
        )

    def test_lifetime_increments_with_total(self):
        m = MetricsCollector()
        self._record(m)
        self._record(m, status=500)
        assert m.total_requests == 2
        assert m.lifetime_total_requests == 2
        assert m.total_errors == 1
        assert m.lifetime_total_errors == 1

    def test_rebuild_does_not_reset_lifetime(self):
        m = MetricsCollector()
        for _ in range(10):
            self._record(m)
        self._record(m, status=500)
        assert m.lifetime_total_requests == 11
        assert m.lifetime_total_errors == 1

        # Rebuild with only 5 rows (simulating prune)
        rows = [
            {
                "model": "m",
                "source_provider": "s",
                "target_provider": "t",
                "is_stream": False,
                "status_code": 200,
            }
            for _ in range(5)
        ]
        m.rebuild_counters(iter(rows))
        assert m.total_requests == 5  # reset to log count
        assert m.lifetime_total_requests == 11  # preserved

    def test_export_load_roundtrip(self):
        m = MetricsCollector()
        for _ in range(5):
            self._record(m)
        self._record(m, status=500)
        exported = m.export_counters()
        assert exported["lifetime_total_requests"] == 6
        assert exported["lifetime_total_errors"] == 1

        m2 = MetricsCollector()
        m2.load_counters(exported)
        assert m2.lifetime_total_requests == 6
        assert m2.lifetime_total_errors == 1

    def test_load_old_data_without_lifetime(self):
        """Loading data from before lifetime counters bootstraps from totals."""
        m = MetricsCollector()
        m.load_counters({"total_requests": 100, "total_errors": 10})
        assert m.lifetime_total_requests == 100
        assert m.lifetime_total_errors == 10

    def test_merge_rebuild_preserves_lifetime(self):
        m = MetricsCollector()
        for _ in range(20):
            self._record(m)
        pre = m.export_counters()
        # Simulate background rebuild with fewer rows
        baseline = {"total_requests": 10, "lifetime_total_requests": 20}
        m.merge_rebuild(baseline, pre)
        assert m.lifetime_total_requests == 20

    def test_snapshot_includes_lifetime(self):
        m = MetricsCollector()
        self._record(m)
        snap = m.snapshot()
        assert "lifetime_total_requests" in snap
        assert "lifetime_total_errors" in snap
        assert snap["lifetime_total_requests"] == 1


class TestDailyActivity:
    def _record(self, m, *, model="gpt-4o", provider="OpenAI", status=200):
        m.record_request(
            model=model,
            source="chat_completions",
            target="chat_completions",
            status_code=status,
            duration_ms=10.0,
            is_stream=False,
            provider_name=provider,
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        )

    def test_records_day_model_and_provider_counters(self, monkeypatch):
        monkeypatch.setattr(
            MetricsCollector, "_today_utc", staticmethod(lambda: "2026-12-19")
        )
        m = MetricsCollector()
        self._record(m)
        self._record(m, status=500)
        bucket = m.daily_activity["2026-12-19"]
        assert bucket["request_count"] == 2
        assert bucket["error_count"] == 1
        assert bucket["input_tokens"] == 20
        assert bucket["total_tokens"] == 30
        assert bucket["by_model"]["gpt-4o"]["request_count"] == 2
        assert bucket["by_model"]["gpt-4o"]["error_count"] == 1
        assert bucket["by_provider"]["OpenAI"]["total_tokens"] == 30

    def test_provider_falls_back_to_target_then_unknown(self, monkeypatch):
        monkeypatch.setattr(
            MetricsCollector, "_today_utc", staticmethod(lambda: "2026-12-19")
        )
        m = MetricsCollector()
        m.record_request(
            model="m",
            source="s",
            target="messages",
            status_code=200,
            duration_ms=1.0,
            is_stream=False,
        )
        m.record_request(
            model="m",
            source="s",
            target="",
            status_code=400,
            duration_ms=1.0,
            is_stream=False,
        )
        bucket = m.daily_activity["2026-12-19"]
        assert bucket["by_provider"]["messages"]["request_count"] == 1
        assert bucket["by_provider"]["unknown"]["error_count"] == 1

    def test_streaming_usage_writeback_adds_tokens(self, monkeypatch):
        monkeypatch.setattr(
            MetricsCollector, "_today_utc", staticmethod(lambda: "2026-12-19")
        )
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="s",
            target="t",
            status_code=200,
            duration_ms=1.0,
            is_stream=True,
            provider_name="OpenAI",
        )
        m.record_usage(
            model="gpt-4o",
            provider_name="OpenAI",
            input_tokens=7,
            output_tokens=3,
            total_tokens=10,
        )
        bucket = m.daily_activity["2026-12-19"]
        assert bucket["request_count"] == 1
        assert bucket["total_tokens"] == 10
        assert bucket["by_provider"]["OpenAI"]["total_tokens"] == 10

    def test_rebuild_and_merge_preserve_daily_activity(self, monkeypatch):
        monkeypatch.setattr(
            MetricsCollector, "_today_utc", staticmethod(lambda: "2026-12-19")
        )
        m = MetricsCollector()
        self._record(m)
        before = m.export_daily_activity()
        m.rebuild_counters([])
        assert m.export_daily_activity() == before
        m.merge_rebuild({"total_requests": 0}, m.export_counters())
        assert m.export_daily_activity() == before

    def test_export_load_roundtrip_and_dirty_marks(self, monkeypatch):
        monkeypatch.setattr(
            MetricsCollector, "_today_utc", staticmethod(lambda: "2026-12-19")
        )
        m = MetricsCollector()
        self._record(m)
        dirty = m.export_dirty_daily_activity()
        assert list(dirty) == ["2026-12-19"]
        m.mark_daily_activity_saved(dirty.keys())
        assert m.export_dirty_daily_activity() == {}

        m2 = MetricsCollector()
        m2.load_daily_activity(m.export_daily_activity())
        assert m2.export_daily_activity() == m.export_daily_activity()
        assert m2.export_dirty_daily_activity() == {}

    def test_report_window_totals_and_filters(self):
        m = MetricsCollector()
        m.load_daily_activity(
            {
                "2026-12-17": {
                    "request_count": 2,
                    "error_count": 0,
                    "total_tokens": 20,
                    "by_model": {
                        "a": {"request_count": 2, "total_tokens": 20},
                    },
                    "by_provider": {
                        "P1": {"request_count": 2, "total_tokens": 20},
                    },
                },
                "2026-12-18": {
                    "request_count": 1,
                    "error_count": 1,
                    "total_tokens": 10,
                    "by_model": {
                        "a": {"request_count": 1, "total_tokens": 10},
                        "b": {"request_count": 0, "total_tokens": 0},
                    },
                    "by_provider": {
                        "P1": {"request_count": 1, "total_tokens": 10},
                        "P2": {"request_count": 0, "total_tokens": 0},
                    },
                },
                # Outside a two-day window ending 2026-12-19.
                "2026-12-01": {
                    "request_count": 5,
                    "total_tokens": 50,
                    "by_model": {"a": {"request_count": 5, "total_tokens": 50}},
                    "by_provider": {"P1": {"request_count": 5, "total_tokens": 50}},
                },
            }
        )
        now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
        report = m.daily_activity_report(days=3, now=now)
        assert [row["day"] for row in report["days"]] == [
            "2026-12-17",
            "2026-12-18",
        ]
        assert report["totals"]["request_count"] == 3
        assert report["totals"]["error_count"] == 1
        assert report["totals"]["total_tokens"] == 30
        assert report["by_model"]["a"]["request_count"] == 3
        assert report["by_provider"]["P1"]["total_tokens"] == 30

        filtered = m.daily_activity_report(days=3, model="a", now=now)
        assert filtered["totals"]["request_count"] == 3
        assert filtered["totals"]["total_tokens"] == 30
        # The window breakdown remains the unfiltered provider/model split.
        assert filtered["by_provider"]["P1"]["request_count"] == 3
        assert filtered["by_model"]["b"]["request_count"] == 0

        provider_report = m.daily_activity_report(days=3, provider="P1", now=now)
        assert provider_report["totals"]["total_tokens"] == 30


class TestRollingWindowBounded:
    def test_latencies_are_reservoir_sampled_but_count_is_exact(self):
        w = _RollingWindow()
        for i in range(500):
            w.record(float(i), is_error=(i % 50 == 0))
        bucket = next(b for b in w.get_series(seconds=2) if b["count"])
        assert bucket["count"] == 500
        assert bucket["errors"] == 10
        assert len(bucket["latencies"]) <= 64
        assert bucket["avg_ms"] == pytest.approx(sum(range(500)) / 500, abs=0.01)

    def test_buckets_are_pruned_on_write_without_a_dashboard_reader(self, monkeypatch):
        from llm_rosetta_gateway.observability import metrics as mod

        now = [1000.0]
        monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
        w = _RollingWindow(window_seconds=5)
        for step in range(30):
            now[0] = 1000.0 + step
            w.record(10.0)
        assert len(w._buckets) <= 7


class TestDailyDimensionBounds:
    def test_model_keys_are_truncated_and_capped(self):
        c = MetricsCollector()

        def record(name: str) -> None:
            c.record_request(
                model=name,
                source="s",
                target="t",
                status_code=200,
                duration_ms=1.0,
                is_stream=False,
            )

        long_name = "m" * 500
        record(long_name)
        day = c.daily_activity[c._today_utc()]
        saved = next(iter(day["by_model"]))
        assert len(saved) <= 128
        assert day["by_model"][saved]["request_count"] == 1

        for i in range(260):
            record(f"model-{i}")
        day = c.daily_activity[c._today_utc()]
        assert len(day["by_model"]) <= 202
        assert "other" in day["by_model"]
        assert day["by_model"]["other"]["request_count"] >= 1

    def test_malformed_persisted_dimension_values_are_ignored(self):
        raw = {
            "request_count": 2,
            "by_model": {"good": {"request_count": 2}, "bad": "oops"},
        }
        copied = MetricsCollector._copy_daily_day(raw)
        assert set(copied["by_model"]) == {"good"}
        assert copied["by_model"]["good"]["request_count"] == 2
        assert copied["by_model"]["good"]["error_count"] == 0


class TestMonitorSeries:
    @staticmethod
    def _record(metrics, duration_ms, status=200):
        metrics.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=status,
            duration_ms=duration_ms,
            is_stream=False,
        )

    def test_five_minute_window_folds_the_live_seconds(self):
        m = MetricsCollector()
        for ms, status in ((100.0, 200), (200.0, 502), (400.0, 200)):
            self._record(m, ms, status)

        data = m.monitor_series(minutes=5, buckets=60)
        assert data["minutes"] == 5
        assert data["bucket_seconds"] == 5
        assert len(data["buckets"]) == 60
        last = data["buckets"][-1]
        assert last["count"] == 3
        assert last["errors"] == 1
        assert last["avg_ms"] == pytest.approx(700.0 / 3)
        assert last["p50_ms"] == pytest.approx(200.0)
        assert last["p95_ms"] == pytest.approx(380.0)
        assert last["max_ms"] == 400.0

    def test_hour_window_uses_the_minute_rollup(self):
        m = MetricsCollector()
        for ms, status in ((100.0, 200), (200.0, 502), (400.0, 200)):
            self._record(m, ms, status)

        data = m.monitor_series(minutes=60, buckets=60)
        assert data["bucket_seconds"] == 60
        last = data["buckets"][-1]
        assert last["count"] == 3
        assert last["errors"] == 1
        assert last["max_ms"] == 400.0
        assert last["p95_ms"] == pytest.approx(380.0)

    def test_dirty_minutes_export_load_and_clear_the_marks(self):
        m = MetricsCollector()
        self._record(m, 100.0)
        self._record(m, 300.0)

        dirty = m.export_dirty_monitor_minutes()
        assert len(dirty) == 1
        row = next(iter(dirty.values()))
        assert row["count"] == 2
        assert row["sum_ms"] == 400.0
        assert row["max_ms"] == 300.0
        assert len(row["samples"]) == 2

        m.mark_monitor_minutes_saved(dirty.keys())
        assert m.export_dirty_monitor_minutes() == {}

        restored = MetricsCollector()
        restored.load_monitor_minutes(dirty)
        assert restored.export_dirty_monitor_minutes() == {}
        live = restored.monitor_series(minutes=60, buckets=60)
        bucket = live["buckets"][-1]
        assert bucket["count"] == 2
        assert bucket["avg_ms"] == pytest.approx(200.0)
        assert bucket["max_ms"] == 300.0
