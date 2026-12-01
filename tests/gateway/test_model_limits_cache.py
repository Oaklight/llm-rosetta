"""The cache in front of each provider's models listing."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from llm_rosetta_gateway.app import models_limits
from llm_rosetta_gateway.config import GatewayConfig


@pytest.fixture(autouse=True)
def _clean_cache():
    models_limits.reset_cache()
    yield
    models_limits.reset_cache()


def _config() -> GatewayConfig:
    return GatewayConfig(
        {
            "providers": {
                "a": {
                    "type": "chat_completions",
                    "api_key": "sk-a",
                    "base_url": "https://a.example.com",
                    "models_path": "/models",
                }
            },
            "models": {"m": "a", "n": "a"},
        }
    )


def _serve(monkeypatch, value: dict[str, Any] | None, calls: list[str] | None = None):
    async def fake_fetch(*args: Any, **kwargs: Any):
        if calls is not None:
            calls.append("read")
        return value

    monkeypatch.setattr(models_limits, "fetch_model_limits", fake_fetch)


def _read(names: list[str] | None = None):
    return asyncio.run(models_limits.advertised_limits(_config(), names or ["m", "n"]))


def test_a_second_read_is_served_from_the_cache(monkeypatch):
    calls: list[str] = []
    _serve(monkeypatch, {"m": {"context_window": 5}}, calls)

    first = _read(["m"])
    second = _read(["m"])

    assert first == second == ({"m": 5}, {})
    assert calls == ["read"]


def test_one_read_serves_every_model_of_the_provider(monkeypatch):
    calls: list[str] = []
    _serve(
        monkeypatch,
        {"m": {"context_window": 5}, "n": {"context_window": 7}},
        calls,
    )

    windows, _ = _read()

    assert windows == {"m": 5, "n": 7}
    assert calls == ["read"]


def test_the_cache_expires_after_the_ttl(monkeypatch):
    calls: list[str] = []
    _serve(monkeypatch, {"m": {"context_window": 5}}, calls)
    clock = {"now": 1000.0}
    monkeypatch.setattr(models_limits.time, "monotonic", lambda: clock["now"])

    _read(["m"])
    clock["now"] += models_limits.DEFAULT_TTL_SECONDS - 1
    _read(["m"])
    assert calls == ["read"]

    clock["now"] += 2
    _read(["m"])
    assert calls == ["read", "read"]


def test_a_failure_is_not_cached(monkeypatch):
    calls: list[str] = []
    _serve(monkeypatch, None, calls)

    assert _read(["m"]) == ({}, {})
    assert _read(["m"]) == ({}, {})
    assert calls == ["read", "read"]


def test_two_callers_that_miss_at_once_share_one_read(monkeypatch):
    calls: list[str] = []

    async def slow_fetch(*args: Any, **kwargs: Any):
        calls.append("read")
        await asyncio.sleep(0.01)
        return {"m": {"context_window": 5}}

    monkeypatch.setattr(models_limits, "fetch_model_limits", slow_fetch)

    async def run():
        return await asyncio.gather(
            models_limits.advertised_limits(_config(), ["m"]),
            models_limits.advertised_limits(_config(), ["m"]),
        )

    asyncio.run(run())
    assert calls == ["read"]


def test_the_cache_key_carries_the_provider_and_its_origin(monkeypatch):
    _serve(monkeypatch, {"m": {"context_window": 5}})

    _read(["m"])

    (key,) = models_limits._cache.keys()
    assert key == ("a", "https://a.example.com:443")
