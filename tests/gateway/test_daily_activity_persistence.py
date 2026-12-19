"""Persisted daily activity rollup: flush, seed, survival across log purges.

The dashboard heatmap reads the persisted rollup instead of the request log,
so these tests pin the properties that separates them: the rollup is saved
beside the counters, survives clearing and rebuilding the log, and is seeded
once from existing log history on upgrade.  The admin endpoint is pinned too.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

from _admin_app import fake_app

from llm_rosetta_gateway.admin.routes import observability
from llm_rosetta_gateway.app.admin_services import _init_persistence
from llm_rosetta_gateway.observability import MetricsCollector, PersistenceManager


def _row(
    day: str,
    *,
    model: str = "gpt-4o",
    provider_name: str | None = "OpenAI",
    status: int = 200,
    total_tokens: int = 10,
    suffix: str = "0",
) -> dict:
    return {
        "id": f"rl-{day}-{model}-{provider_name}-{status}-{suffix}",
        "timestamp": f"{day}T12:00:{suffix.zfill(2)}+00:00",
        "model": model,
        "source_provider": "chat_completions",
        "target_provider": "chat_completions",
        "target_provider_name": provider_name,
        "is_stream": False,
        "status_code": status,
        "duration_ms": 12.0,
        "input_tokens": 7,
        "output_tokens": 3,
        "total_tokens": total_tokens,
    }


def _config() -> SimpleNamespace:
    return SimpleNamespace(request_log={}, ops_log={})


def _request(app: object, **query: str) -> SimpleNamespace:
    return SimpleNamespace(
        app=app,
        query_params={key: [value] for key, value in query.items()},
        path_params={},
        headers={},
        cookies={},
        method="GET",
    )


async def test_save_progress_flushes_dirty_days_and_clears_the_marks(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        MetricsCollector, "_today_utc", staticmethod(lambda: "2026-12-19")
    )
    pm = await PersistenceManager.create(str(tmp_path), backup=False)
    metrics = MetricsCollector()
    metrics.record_request(
        model="gpt-4o",
        source="chat_completions",
        target="chat_completions",
        status_code=200,
        duration_ms=5.0,
        is_stream=False,
        provider_name="OpenAI",
        total_tokens=12,
    )
    await pm.save_progress(metrics)
    assert metrics.export_dirty_daily_activity() == {}

    loaded = await pm.load_daily_activity()
    assert loaded["2026-12-19"]["request_count"] == 1
    assert loaded["2026-12-19"]["total_tokens"] == 12
    assert loaded["2026-12-19"]["by_provider"]["OpenAI"]["request_count"] == 1
    # Counters and the daily rollup occupy distinct metrics keys.
    assert await pm.load_metrics() is not None
    await pm.close()


async def test_daily_rollup_survives_log_purge_and_reload(tmp_path):
    pm = await PersistenceManager.create(str(tmp_path), backup=False)
    await pm.insert_log_entries(
        [
            _row("2026-12-18", model="a", provider_name="P1", total_tokens=15),
            _row(
                "2026-12-18",
                model="b",
                provider_name="P2",
                status=500,
                total_tokens=5,
                suffix="1",
            ),
            _row("2026-12-19", model="a", provider_name="P1", total_tokens=20),
        ]
    )
    await pm.close()

    metrics = MetricsCollector()
    result = await _init_persistence(_config(), None, str(tmp_path), metrics)
    assert result is not None
    pm2, _ = result
    seeded = await pm2.load_daily_activity()
    assert set(seeded) == {"2026-12-18", "2026-12-19"}
    assert seeded["2026-12-18"]["request_count"] == 2
    assert seeded["2026-12-18"]["error_count"] == 1
    assert seeded["2026-12-18"]["by_model"]["a"]["total_tokens"] == 15
    assert seeded["2026-12-18"]["by_provider"]["P2"]["error_count"] == 1

    # Clearing the log must not lower the persisted rollup.
    await pm2.clear_log()
    assert await pm2.count_log_entries(include_hidden=True) == 0
    await pm2.close()

    reloaded = MetricsCollector()
    result = await _init_persistence(_config(), None, str(tmp_path), reloaded)
    assert result is not None
    pm3, _ = result
    await pm3.close()
    report = reloaded.daily_activity_report(
        days=10, now=datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    )
    assert [row["day"] for row in report["days"]] == ["2026-12-18", "2026-12-19"]
    assert report["totals"]["request_count"] == 3
    assert report["totals"]["error_count"] == 1
    assert report["totals"]["total_tokens"] == 40


async def test_existing_log_is_seeded_only_when_no_rollup_is_stored(tmp_path):
    pm = await PersistenceManager.create(str(tmp_path), backup=False)
    await pm.insert_log_entries([_row("2026-12-18", total_tokens=9)])
    await pm.close()

    metrics = MetricsCollector()
    result = await _init_persistence(_config(), None, str(tmp_path), metrics)
    assert result is not None
    pm2, _ = result
    assert metrics.export_daily_activity()["2026-12-18"]["request_count"] == 1
    await pm2.close()

    # A second start reads the saved rollup; no reseed requery is needed.
    metrics2 = MetricsCollector()
    result = await _init_persistence(_config(), None, str(tmp_path), metrics2)
    assert result is not None
    pm3, _ = result
    await pm3.close()
    assert metrics2.export_daily_activity()["2026-12-18"]["request_count"] == 1


async def test_activity_endpoint_returns_rollup_with_filters_and_errors(monkeypatch):
    monkeypatch.setattr(
        MetricsCollector, "_today_utc", staticmethod(lambda: "2026-12-19")
    )
    metrics = MetricsCollector()
    metrics.record_request(
        model="gpt-4o",
        source="chat_completions",
        target="chat_completions",
        status_code=200,
        duration_ms=1.0,
        is_stream=False,
        provider_name="OpenAI",
        total_tokens=10,
    )
    app = fake_app(metrics=metrics)

    response = await observability.get_metrics_activity(
        _request(app, days="30", model="gpt-4o")
    )
    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["totals"]["request_count"] == 1
    assert body["days"][0]["day"] == "2026-12-19"
    assert body["by_provider"]["OpenAI"]["total_tokens"] == 10

    bad_days = await observability.get_metrics_activity(
        _request(app, days="not-a-number")
    )
    assert bad_days.status_code == 400
    both = await observability.get_metrics_activity(
        _request(app, model="gpt-4o", provider="OpenAI")
    )
    assert both.status_code == 400
