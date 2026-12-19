"""Per-model token limits: config parsing and what the model listings advertise."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.app.routes_models import (
    handle_list_models,
    handle_list_models_google,
)
from llm_rosetta_gateway.app import models_limits
from llm_rosetta_gateway.config import GatewayConfig

_PROVIDERS = {
    "a": {
        "type": "chat_completions",
        "api_key": "sk-a",
        "base_url": "https://a.example.com",
    },
    "b": {
        "type": "chat_completions",
        "api_key": "sk-b",
        "base_url": "https://b.example.com",
    },
}


def _config(models: dict[str, Any], **extra: Any) -> GatewayConfig:
    return GatewayConfig({"providers": _PROVIDERS, "models": models, **extra})


def _listing(handler: Any, cfg: GatewayConfig) -> list[dict[str, Any]]:
    request = SimpleNamespace(app=SimpleNamespace(gateway_config=cfg), query_params={})
    response = asyncio.run(handler(request))
    body = json.loads(response.body)
    return body["data"] if "data" in body else body["models"]


def _entry(handler: Any, cfg: GatewayConfig, name: str) -> dict[str, Any]:
    key = "id" if handler is handle_list_models else "name"
    want = name if key == "id" else f"models/{name}"
    return next(e for e in _listing(handler, cfg) if e[key] == want)


_LIMIT_FIELDS = (
    "contextWindow",
    "context_length",
    "max_input_tokens",
    "maxTokens",
    "max_output_tokens",
    "max_tokens",
)


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


class TestParsing:
    def test_a_model_states_both_limits(self):
        cfg = _config(
            {
                "m": {
                    "provider": "a",
                    "context_window": 200000,
                    "max_output_tokens": 64000,
                }
            }
        )
        assert cfg.model_context_windows == {"m": 200000}
        assert cfg.model_max_output_tokens == {"m": 64000}

    @pytest.mark.parametrize(
        "key", ["max_output_tokens", "maxOutputTokens", "max_tokens", "maxTokens"]
    )
    def test_every_spelling_of_the_output_cap_is_read(self, key):
        cfg = _config({"m": {"provider": "a", key: 8192}})
        assert cfg.model_max_output_tokens == {"m": 8192}

    @pytest.mark.parametrize("key", ["context_window", "contextWindow"])
    def test_both_spellings_of_the_window_are_read(self, key):
        cfg = _config({"m": {"provider": "a", key: 1000}})
        assert cfg.model_context_windows == {"m": 1000}

    def test_the_same_value_under_two_spellings_is_fine(self):
        cfg = _config({"m": {"provider": "a", "max_output_tokens": 5, "max_tokens": 5}})
        assert cfg.model_max_output_tokens == {"m": 5}

    def test_two_spellings_with_different_values_are_refused(self):
        with pytest.raises(
            ValueError, match="different values.*keep 'max_output_tokens'"
        ):
            _config({"m": {"provider": "a", "max_output_tokens": 5, "max_tokens": 6}})

    def test_a_string_of_digits_is_accepted(self):
        cfg = _config({"m": {"provider": "a", "context_window": " 128000 "}})
        assert cfg.model_context_windows == {"m": 128000}

    def test_null_is_no_declaration(self):
        cfg = _config({"m": {"provider": "a", "context_window": None}})
        assert cfg.model_context_windows == {}

    def test_a_model_with_no_limit_is_in_neither_map(self):
        cfg = _config({"m": "a", "n": {"provider": "a"}})
        assert cfg.model_context_windows == {}
        assert cfg.model_max_output_tokens == {}

    @pytest.mark.parametrize(
        "bad", [0, -5, True, False, 1.5, "abc", "", "12k", "-3", [1], {"a": 1}]
    )
    @pytest.mark.parametrize(
        "key", ["context_window", "max_output_tokens", "maxTokens"]
    )
    def test_an_invalid_value_is_refused_with_the_keys_path(self, key, bad):
        with pytest.raises(
            ValueError, match=rf"config: models\.m\.{key} must be a positive integer"
        ):
            _config({"m": {"provider": "a", key: bad}})

    def test_an_invalid_model_defaults_value_is_refused(self):
        with pytest.raises(
            ValueError,
            match=r"model_defaults\.context_window must be a positive integer",
        ):
            _config({"m": "a"}, model_defaults={"context_window": 0})

    def test_model_defaults_must_be_a_mapping(self):
        with pytest.raises(ValueError, match="model_defaults must be a mapping"):
            _config({"m": "a"}, model_defaults=5)


class TestDefaultsAndPriority:
    def test_model_defaults_reach_a_model_with_no_value(self):
        cfg = _config(
            {"m": "a", "n": {"provider": "a"}},
            model_defaults={"context_window": 32000, "max_output_tokens": 4096},
        )
        assert cfg.model_context_windows == {"m": 32000, "n": 32000}
        assert cfg.model_max_output_tokens == {"m": 4096, "n": 4096}

    def test_model_defaults_never_override_a_models_own_value(self):
        cfg = _config(
            {"m": {"provider": "a", "context_window": 1000}, "n": "a"},
            model_defaults={"context_window": 32000},
        )
        assert cfg.model_context_windows == {"m": 1000, "n": 32000}

    def test_model_defaults_take_the_camel_case_spellings(self):
        cfg = _config({"m": "a"}, model_defaults={"contextWindow": 7, "maxTokens": 3})
        assert cfg.model_context_windows == {"m": 7}
        assert cfg.model_max_output_tokens == {"m": 3}

    def test_a_default_for_one_limit_leaves_the_other_undeclared(self):
        cfg = _config({"m": "a"}, model_defaults={"context_window": 9})
        assert cfg.model_max_output_tokens == {}


class TestSeveralProviders:
    def test_every_lane_inherits_the_model_value(self):
        cfg = _config(
            {
                "m": {
                    "providers": ["a", {"name": "b", "weight": 3}],
                    "context_window": 90,
                }
            }
        )
        assert cfg.model_context_windows == {"m": 90}

    def test_model_defaults_reach_a_multi_provider_model(self):
        cfg = _config(
            {"m": {"providers": ["a", "b"]}}, model_defaults={"max_output_tokens": 64}
        )
        assert cfg.model_max_output_tokens == {"m": 64}


# ---------------------------------------------------------------------------
# The three sources of a limit
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _upstream(monkeypatch):
    """Answer every provider with no limits unless a test says otherwise.

    A test that wants data assigns ``calls["values"][provider] = {...}``.
    """
    state: dict[str, Any] = {"values": {}, "calls": []}

    async def fake_fetch(info, path, **kwargs):
        state["calls"].append(info.config_name)
        return state["values"].get(info.config_name)

    monkeypatch.setattr(models_limits, "fetch_model_limits", fake_fetch)
    models_limits.reset_cache()
    yield state
    models_limits.reset_cache()


def _limits(**fields: int):
    from llm_rosetta.contracts.shim import ModelLimits

    return ModelLimits(**fields)


def _resolve(cfg: GatewayConfig, names: list[str] | None = None):
    return asyncio.run(
        models_limits.advertised_limits(cfg, names or sorted(cfg.models))
    )


class TestUpstreamValues:
    def test_a_provider_listing_supplies_the_value(self, _upstream):
        _upstream["values"]["a"] = {"m": {"context_window": 64000}}
        cfg = _config({"m": "a"})
        windows, outputs = _resolve(cfg)
        assert windows == {"m": 64000}
        assert outputs == {}

    def test_the_listing_is_read_once_per_provider(self, _upstream):
        _upstream["values"]["a"] = {"m": {"context_window": 64000}, "n": {}}
        cfg = _config({"m": "a", "n": "a"})
        _resolve(cfg)
        assert _upstream["calls"] == ["a"]

    def test_an_explicit_config_value_wins(self, _upstream):
        _upstream["values"]["a"] = {"m": {"context_window": 64000}}
        cfg = _config({"m": {"provider": "a", "context_window": 200000}})
        windows, _ = _resolve(cfg)
        assert windows == {"m": 200000}

    def test_a_model_levels_default_wins_over_the_listing(self, _upstream):
        _upstream["values"]["a"] = {"m": {"context_window": 64000}}
        cfg = _config({"m": "a"}, model_defaults={"context_window": 200000})
        assert _resolve(cfg)[0] == {"m": 200000}

    def test_the_shim_supplies_a_value_the_listing_lacks(self, _upstream, monkeypatch):
        monkeypatch.setattr(
            models_limits,
            "_shim_limits",
            lambda cfg, name: {"m": _limits(context_window=32000)},
        )
        windows, _ = _resolve(_config({"m": "a"}))
        assert windows == {"m": 32000}

    def test_the_listing_wins_over_the_shim(self, _upstream, monkeypatch):
        monkeypatch.setattr(
            models_limits,
            "_shim_limits",
            lambda cfg, name: {"m": _limits(context_window=32000)},
        )
        _upstream["values"]["a"] = {"m": {"context_window": 64000}}
        assert _resolve(_config({"m": "a"}))[0] == {"m": 64000}

    def test_the_lane_upstream_model_is_the_lookup_key(self, _upstream, monkeypatch):
        monkeypatch.setattr(
            models_limits,
            "_shim_limits",
            lambda cfg, name: {"vendor-id": _limits(max_output_tokens=1000)},
        )
        cfg = _config(
            {
                "m": {
                    "providers": [
                        {"name": "a", "upstream_model": "vendor-id"},
                    ]
                }
            }
        )
        outputs = _resolve(cfg)[1]
        assert outputs == {"m": 1000}

    def test_a_failed_read_declares_nothing(self, _upstream):
        cfg = _config({"m": "a"})
        assert _resolve(cfg) == ({}, {})


class TestSeveralLanes:
    def _two_lane_config(self, **model_fields: Any) -> GatewayConfig:
        return _config(
            {
                "m": {
                    "providers": ["a", "b"],
                    **model_fields,
                }
            }
        )

    def test_the_smallest_value_over_the_lanes_is_advertised(self, _upstream):
        _upstream["values"]["a"] = {"m": {"context_window": 200000}}
        _upstream["values"]["b"] = {"m": {"context_window": 128000}}
        assert _resolve(self._two_lane_config())[0] == {"m": 128000}

    def test_a_lane_with_no_value_withdraws_the_field(self, _upstream):
        _upstream["values"]["a"] = {"m": {"context_window": 200000}}
        assert _resolve(self._two_lane_config())[0] == {}

    def test_the_shim_fills_the_lane_the_listing_lacks(self, _upstream, monkeypatch):
        _upstream["values"]["a"] = {"m": {"context_window": 200000}}
        monkeypatch.setattr(
            models_limits,
            "_shim_limits",
            lambda cfg, name: (
                {"m": _limits(context_window=150000)} if name == "b" else None
            ),
        )
        assert _resolve(self._two_lane_config())[0] == {"m": 150000}

    def test_a_model_declaring_both_limits_needs_no_read(self, _upstream):
        windows, outputs = _resolve(
            self._two_lane_config(context_window=90000, max_output_tokens=8000)
        )
        assert (windows, outputs) == ({"m": 90000}, {"m": 8000})
        assert _upstream["calls"] == []

    def test_one_declared_limit_still_reads_for_the_other(self, _upstream):
        _upstream["values"]["a"] = {"m": {"max_output_tokens": 8000}}
        _upstream["values"]["b"] = {"m": {"max_output_tokens": 8000}}
        windows, outputs = _resolve(self._two_lane_config(context_window=90000))
        assert windows == {"m": 90000}
        assert outputs == {"m": 8000}
        assert _upstream["calls"] == ["a", "b"]

    def test_a_disabled_lane_takes_no_part(self, _upstream):
        _upstream["values"]["a"] = {"m": {"context_window": 200000}}
        cfg = _config(
            {
                "m": {
                    "providers": [
                        "a",
                        {"name": "b", "enabled": False},
                    ]
                }
            }
        )
        assert _resolve(cfg)[0] == {"m": 200000}


# ---------------------------------------------------------------------------
# What the listings advertise
# ---------------------------------------------------------------------------


class TestOpenAiShapedListing:
    def test_a_declared_model_carries_every_spelling(self):
        cfg = _config(
            {
                "m": {
                    "provider": "a",
                    "context_window": 200000,
                    "max_output_tokens": 64000,
                }
            }
        )
        entry = _entry(handle_list_models, cfg, "m")
        assert entry["contextWindow"] == 200000
        assert entry["context_length"] == 200000
        assert entry["max_input_tokens"] == 200000
        assert entry["maxTokens"] == 64000
        assert entry["max_output_tokens"] == 64000
        assert entry["max_tokens"] == 64000

    def test_an_undeclared_model_carries_no_limit_field(self):
        cfg = _config({"m": "a"})
        entry = _entry(handle_list_models, cfg, "m")
        assert not set(_LIMIT_FIELDS) & set(entry)

    def test_an_undeclared_entry_is_the_entry_the_gateway_always_wrote(self):
        """#1908: an undeclared model's listed capabilities are the wire
        format's baseline now, not a hardcoded ``["text"]`` — the gateway
        has one capability default source (``resolve_capabilities()``), the
        same one routing and the proxy's enforcement read."""
        cfg = _config({"m": "a"})
        entry = _entry(handle_list_models, cfg, "m")
        caps = entry.pop("capabilities")
        modalities = entry.pop("input_modalities")
        assert set(caps) == {"text", "vision", "tools", "reasoning"}
        assert modalities == ["text", "image"]
        assert entry == {
            "id": "m",
            "object": "model",
            "created": 0,
            "owned_by": "a",
            "api_standard": "chat_completions",
            "type": "llm",
            "display_name": "m",
            "created_at": "1970-01-01T00:00:00Z",
        }

    def test_only_the_declared_limit_is_written(self):
        cfg = _config({"m": {"provider": "a", "context_window": 10}})
        entry = _entry(handle_list_models, cfg, "m")
        assert entry["max_input_tokens"] == 10
        assert not {"maxTokens", "max_output_tokens", "max_tokens"} & set(entry)

    def test_a_multi_provider_entry_advertises_the_model_value(self):
        cfg = _config({"m": {"providers": ["a", "b"], "context_window": 128000}})
        entry = _entry(handle_list_models, cfg, "m")
        assert entry["context_length"] == 128000
        assert entry["routing_strategy"] == "weighted_round_robin"

    def test_a_neighbour_without_limits_is_unaffected(self):
        cfg = _config({"m": {"provider": "a", "context_window": 10}, "n": "a"})
        assert not set(_LIMIT_FIELDS) & set(_entry(handle_list_models, cfg, "n"))

    def test_model_defaults_show_in_the_listing(self):
        cfg = _config({"m": "a"}, model_defaults={"max_output_tokens": 2048})
        assert _entry(handle_list_models, cfg, "m")["max_tokens"] == 2048


class TestGoogleShapedListing:
    def test_a_declared_model_carries_the_google_limits(self):
        cfg = _config(
            {
                "m": {
                    "provider": "a",
                    "context_window": 1048576,
                    "max_output_tokens": 65536,
                }
            }
        )
        entry = _entry(handle_list_models_google, cfg, "m")
        assert entry["inputTokenLimit"] == 1048576
        assert entry["outputTokenLimit"] == 65536

    def test_an_undeclared_model_is_the_entry_the_gateway_always_wrote(self):
        cfg = _config({"m": "a"})
        assert _entry(handle_list_models_google, cfg, "m") == {
            "name": "models/m",
            "displayName": "m",
            "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
        }

    def test_only_the_declared_limit_is_written(self):
        cfg = _config({"m": {"provider": "a", "max_tokens": 77}})
        entry = _entry(handle_list_models_google, cfg, "m")
        assert entry["outputTokenLimit"] == 77
        assert "inputTokenLimit" not in entry

    def test_a_multi_provider_model_advertises_the_model_value(self):
        cfg = _config({"m": {"providers": ["a", "b"], "max_output_tokens": 4}})
        assert _entry(handle_list_models_google, cfg, "m")["outputTokenLimit"] == 4
