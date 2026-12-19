"""Monitor rollup: flush, restart hydration, upgrade seed and pruning."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from types import SimpleNamespace

from llm_rosetta_gateway.app.admin_services import _init_persistence
from llm_rosetta_gateway.observability import MetricsCollector, PersistenceManager


def _config() -> SimpleNamespace:
    return SimpleNamespace(request_log={}, ops_log={})


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row(row_id: str, *, status: int = 200, ms: float = 100.0) -> dict:
    return {
        "id": row_id,
        "timestamp": _now_iso(),
        "model": "m",
        "source_provider": "s",
        "target_provider": "t",
        "is_stream": False,
        "status_code": status,
        "duration_ms": ms,
    }


def _record(metrics: MetricsCollector, ms: float, status: int = 200) -> None:
    metrics.record_request(
        model="m",
        source="s",
        target="t",
        status_code=status,
        duration_ms=ms,
        is_stream=False,
    )


async def test_save_progress_flushes_dirty_monitor_minutes(tmp_path):
    pm = await PersistenceManager.create(str(tmp_path), backup=False)
    metrics = MetricsCollector()
    _record(metrics, 100.0)
    _record(metrics, 300.0, status=502)

    await pm.save_progress(metrics)
    assert metrics.export_dirty_monitor_minutes() == {}
    loaded = await pm.load_monitor_buckets(0)
    assert len(loaded) == 1
    row = next(iter(loaded.values()))
    assert row["count"] == 2
    assert row["errors"] == 1
    assert row["sum_ms"] == 400.0
    assert row["max_ms"] == 300.0

    restarted = MetricsCollector()
    restarted.load_monitor_minutes(loaded)
    data = restarted.monitor_series(minutes=60, buckets=60)
    bucket = data["buckets"][-1]
    assert bucket["count"] == 2
    assert bucket["errors"] == 1
    assert bucket["max_ms"] == 300.0
    await pm.close()


async def test_existing_log_seeds_the_monitor_rollup_once(tmp_path):
    pm = await PersistenceManager.create(str(tmp_path), backup=False)
    await pm.insert_log_entries(
        [
            _row("a"),
            _row("b", status=502, ms=200.0),
            _row("c", ms=400.0),
        ]
    )
    await pm.close()

    metrics = MetricsCollector()
    result = await _init_persistence(_config(), None, str(tmp_path), metrics)
    assert result is not None
    pm2, _ = result
    series = metrics.monitor_series(minutes=60, buckets=60)
    assert sum(b["count"] for b in series["buckets"]) == 3
    assert sum(b["errors"] for b in series["buckets"]) == 1
    saved = await pm2.load_monitor_buckets(0)
    assert len(saved) == 1
    await pm2.clear_log()
    await pm2.close()

    reloaded = MetricsCollector()
    result = await _init_persistence(_config(), None, str(tmp_path), reloaded)
    assert result is not None
    pm3, _ = result
    await pm3.close()
    series = reloaded.monitor_series(minutes=60, buckets=60)
    assert sum(b["count"] for b in series["buckets"]) == 3


async def test_save_progress_prunes_old_monitor_minutes(tmp_path):
    pm = await PersistenceManager.create(str(tmp_path), backup=False)
    old_minute = int(time.time()) // 60 - 24 * 60 - 10
    await pm.save_monitor_buckets(
        {
            old_minute: {
                "count": 1,
                "errors": 0,
                "sum_ms": 10.0,
                "max_ms": 10.0,
                "samples": [10.0],
            }
        }
    )
    assert len(await pm.load_monitor_buckets(0)) == 1
    await pm.save_progress(MetricsCollector())
    assert await pm.load_monitor_buckets(0) == {}
    await pm.close()
