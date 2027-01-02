"""Capabilities measured from the vendor's own models listing."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.app import models_capabilities
from llm_rosetta_gateway.app.admin_catalogue import GatewayCatalogue
from llm_rosetta_gateway.app.routes_models import handle_list_models
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.config import model_capabilities as capability_cache
from llm_rosetta_gateway.config.resolve import resolve, selection_context
from llm_rosetta_gateway.transport.http.model_capabilities import (
    normalize_capabilities,
)

_PROVIDERS = {
    "a": {
        "type": "chat_completions",
        "api_key": "sk-a",
        "base_url": "https://a.example.com",
    },
}


def _config(models: dict[str, Any], **extra: Any) -> GatewayConfig:
    return GatewayConfig({"providers": _PROVIDERS, "models": models, **extra})


# ---------------------------------------------------------------------------
# Reading the vendor spellings
# ---------------------------------------------------------------------------


class TestNormalizeCapabilities:
    def test_deepseek_input_modalities(self):
        payload = {
            "data": [
                {"id": "deepseek-flash", "input_modalities": ["text", "image"]},
                {"id": "deepseek-v4-pro", "input_modalities": ["text"]},
            ]
        }
        assert normalize_capabilities(payload) == {
            "deepseek-flash": frozenset({"text", "vision"}),
            "deepseek-v4-pro": frozenset({"text"}),
        }

    def test_volcengine_nested_modalities(self):
        payload = {
            "data": [
                {
                    "id": "doubao-seed",
                    "modalities": {"input_modalities": ["text", "image", "video"]},
                }
            ]
        }
        assert normalize_capabilities(payload) == {
            "doubao-seed": frozenset({"text", "vision"})
        }

    def test_anthropic_image_input_supported(self):
        payload = {
            "data": [
                {
                    "id": "claude-sonnet-5-6",
                    "capabilities": {
                        "image_input": {"supported": True},
                        "thinking": {"supported": True},
                    },
                },
                {
                    "id": "claude-text-only",
                    "capabilities": {"image_input": {"supported": False}},
                },
            ]
        }
        assert normalize_capabilities(payload) == {
            "claude-sonnet-5-6": frozenset({"text", "vision"}),
            "claude-text-only": frozenset({"text"}),
        }

    def test_a_gateway_shaped_capability_list(self):
        payload = {
            "data": [
                {
                    "id": "m",
                    "capabilities": ["text", "vision", "tools", "reasoning"],
                }
            ]
        }
        assert normalize_capabilities(payload) == {
            "m": frozenset({"text", "vision", "tools", "reasoning"})
        }

    def test_an_unknown_only_capability_list_is_not_a_measurement(self):
        payload = {"data": [{"id": "emb", "capabilities": ["embeddings"]}]}
        assert normalize_capabilities(payload) == {}

    def test_entries_without_modalities_are_left_out(self):
        payload = {
            "data": [
                {"id": "gpt-5", "object": "model"},
                {"id": "minimax-m2", "object": "model"},
            ]
        }
        assert normalize_capabilities(payload) == {}

    def test_google_models_envelope_and_prefix(self):
        payload = {
            "models": [
                {
                    "name": "models/x",
                    "input_modalities": ["text", "image"],
                }
            ]
        }
        assert normalize_capabilities(payload) == {"x": frozenset({"text", "vision"})}

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            42,
            {"data": [None, 3, "x"]},
            {"data": [{"id": "m", "input_modalities": "image"}]},
            {"data": [{"id": "m", "input_modalities": [1, 2]}]},
            {"data": [{"id": "m", "modalities": {"input_modalities": None}}]},
            {"data": [{"id": "m", "capabilities": {"image_input": "yes"}}]},
            {"data": [{"id": "", "input_modalities": ["image"]}]},
        ],
    )
    def test_untrusted_shapes_are_ignored(self, bad):
        assert normalize_capabilities(bad) == {}


# ---------------------------------------------------------------------------
# The process-wide cache
# ---------------------------------------------------------------------------


def _info(base_url: str = "https://a.example.com"):
    return SimpleNamespace(base_url=base_url, transport="http", transport_key="http")


class TestCache:
    def test_record_then_lookup(self):
        info = _info()
        capability_cache.record("a", info, {"m": frozenset({"text", "vision"})})
        assert capability_cache.lookup("a", info, "m") == frozenset({"text", "vision"})
        assert capability_cache.lookup("a", info, "n") is None

    def test_an_empty_reading_is_cached(self):
        info = _info()
        capability_cache.record("a", info, {})
        assert capability_cache.cached_reading("a", info) == {}
        assert capability_cache.lookup("a", info, "m") is None

    def test_a_failed_read_is_not_cached(self):
        info = _info()
        capability_cache.record("a", info, None)
        assert capability_cache.cached_reading("a", info) is None

    def test_the_entry_expires(self, monkeypatch):
        info = _info()
        clock = {"now": 1000.0}
        monkeypatch.setattr(capability_cache.time, "monotonic", lambda: clock["now"])
        capability_cache.record("a", info, {"m": frozenset({"text"})})
        assert capability_cache.lookup("a", info, "m") == frozenset({"text"})
        clock["now"] += capability_cache.DEFAULT_TTL_SECONDS + 1
        assert capability_cache.lookup("a", info, "m") is None

    def test_a_base_url_change_misses(self):
        capability_cache.record(
            "a", _info("https://a.example.com"), {"m": frozenset({"text"})}
        )
        assert capability_cache.lookup("a", _info("https://b.example.com"), "m") is None


# ---------------------------------------------------------------------------
# Resolution and enforcement
# ---------------------------------------------------------------------------


class TestResolution:
    def test_a_measured_image_input_adds_vision(self):
        cfg = _config({"m": "a"})
        capability_cache.record(
            "a", cfg.providers["a"], {"m": frozenset({"text", "vision"})}
        )
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert "vision" in route.model_capabilities
        assert set(route.model_capabilities) == {
            "text",
            "vision",
            "tools",
            "reasoning",
        }

    def test_a_measured_text_only_removes_vision(self):
        cfg = _config({"m": "a"})
        capability_cache.record("a", cfg.providers["a"], {"m": frozenset({"text"})})
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert "vision" not in route.model_capabilities
        assert set(route.model_capabilities) == {"text", "tools", "reasoning"}

    def test_a_declared_model_is_not_adjusted_by_measurement(self):
        cfg = _config({"m": {"provider": "a", "capabilities": ["text"]}})
        capability_cache.record(
            "a", cfg.providers["a"], {"m": frozenset({"text", "vision"})}
        )
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert route.model_capabilities == ["text"]

    def test_an_unmeasured_model_keeps_the_format_baseline(self):
        cfg = _config({"m": "a"})
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert set(route.model_capabilities) == {
            "text",
            "vision",
            "tools",
            "reasoning",
        }

    def test_the_upstream_model_name_locates_the_measurement(self):
        cfg = _config({"alias": {"provider": "a", "upstream_model": "real-id"}})
        capability_cache.record("a", cfg.providers["a"], {"real-id": frozenset()})
        route, _ = resolve(cfg, selection_context(cfg, "alias", "chat_completions"))
        assert "vision" not in route.model_capabilities

    def test_apply_measured_keeps_order(self):
        assert capability_cache.apply_measured(
            ["text", "tools", "reasoning"], frozenset({"text", "vision"})
        ) == ["text", "vision", "tools", "reasoning"]
        assert capability_cache.apply_measured(
            ["text", "vision", "tools"], frozenset({"text"})
        ) == ["text", "tools"]


# ---------------------------------------------------------------------------
# The gateway's /models listing
# ---------------------------------------------------------------------------


def _listing(cfg: GatewayConfig) -> list[dict[str, Any]]:
    request = SimpleNamespace(app=SimpleNamespace(gateway_config=cfg), query_params={})
    response = asyncio.run(handle_list_models(request))
    return json.loads(response.body)["data"]


class TestListing:
    def test_a_measured_text_only_model_drops_vision(self, monkeypatch):
        async def fake_fetch(info, path, **kwargs):
            return {"m": frozenset({"text"})}

        monkeypatch.setattr(models_capabilities, "fetch_model_capabilities", fake_fetch)
        entry = _listing(_config({"m": "a"}))[0]
        assert entry["capabilities"] == ["text", "tools", "reasoning"]
        assert entry["input_modalities"] == ["text"]

    def test_a_measured_image_model_advertises_image(self, monkeypatch):
        async def fake_fetch(info, path, **kwargs):
            return {"m": frozenset({"text", "vision"})}

        monkeypatch.setattr(models_capabilities, "fetch_model_capabilities", fake_fetch)
        entry = _listing(_config({"m": "a"}))[0]
        assert "vision" in entry["capabilities"]
        assert entry["input_modalities"] == ["text", "image"]

    def test_a_declared_model_is_unchanged(self, monkeypatch):
        async def fake_fetch(info, path, **kwargs):
            return {"m": frozenset({"text", "vision"})}

        monkeypatch.setattr(models_capabilities, "fetch_model_capabilities", fake_fetch)
        cfg = _config({"m": {"provider": "a", "capabilities": ["text"]}})
        assert _listing(cfg)[0]["capabilities"] == ["text"]

    def test_one_listing_read_serves_every_model_of_the_provider(self, monkeypatch):
        calls: list[str] = []

        async def fake_fetch(info, path, **kwargs):
            calls.append(info.config_name)
            return {"m": frozenset({"text"}), "n": frozenset({"text"})}

        monkeypatch.setattr(models_capabilities, "fetch_model_capabilities", fake_fetch)
        entries = _listing(_config({"m": "a", "n": "a"}))
        assert len(entries) == 2
        assert calls == ["a"]


# ---------------------------------------------------------------------------
# Admin discovery and the fetch-models prefill payload
# ---------------------------------------------------------------------------


class TestAdminDiscovery:
    def test_catalogue_reads_the_modalities_into_capability_lists(self):
        measured = GatewayCatalogue().model_capabilities(
            {
                "data": [
                    {"id": "m", "input_modalities": ["image", "text"]},
                    {"id": "plain"},
                ]
            }
        )
        assert measured == {"m": ["text", "vision"]}

    def test_listing_success_records_and_returns_capabilities(self):
        from llm_rosetta_gateway.admin.routes.config.upstream import (
            _ListingTarget,
            _listing_success,
        )

        body = {
            "data": [
                {"id": "deepseek-flash", "input_modalities": ["text", "image"]},
                {"id": "deepseek-v4-pro", "input_modalities": ["text"]},
                {"id": "deepseek-other"},
            ]
        }
        resp = SimpleNamespace(body=body, raw_content=b"")
        target = _ListingTarget(
            path="/models",
            url="https://a.example.com/models",
            shim_name=None,
            shim=None,
            extract_type="chat_completions",
        )
        info = _info()
        payload, status = _listing_success(resp, "a", "chat_completions", target, info)
        assert status == 200
        assert payload["capabilities"] == {
            "deepseek-flash": ["text", "vision"],
            "deepseek-v4-pro": ["text"],
        }
        assert capability_cache.lookup("a", info, "deepseek-flash") == frozenset(
            {"text", "vision"}
        )

    def test_listing_success_omits_capabilities_when_the_vendor_publishes_none(self):
        from llm_rosetta_gateway.admin.routes.config.upstream import (
            _ListingTarget,
            _listing_success,
        )

        body = {"data": [{"id": "gpt-5", "object": "model"}]}
        resp = SimpleNamespace(body=body, raw_content=b"")
        target = _ListingTarget(
            path="/models",
            url="https://a.example.com/models",
            shim_name=None,
            shim=None,
            extract_type="chat_completions",
        )
        payload, _status = _listing_success(
            resp, "a", "chat_completions", target, _info()
        )
        assert "capabilities" not in payload
        assert capability_cache.cached_reading("a", _info()) == {}


# ---------------------------------------------------------------------------
# Vendor and model-family defaults
# ---------------------------------------------------------------------------


def _vendor_config(
    provider_type: str, models: dict[str, Any], provider: str = "p"
) -> GatewayConfig:
    return GatewayConfig(
        {
            "providers": {
                provider: {
                    "type": provider_type,
                    "api_key": "sk-a",
                    "base_url": "https://a.example.com",
                }
            },
            "models": models,
        }
    )


class TestVendorDefaults:
    @pytest.mark.parametrize(
        "provider_type",
        [
            "openai--chat_completions",
            "anthropic--messages",
            "google--google_generate",
        ],
    )
    def test_oag_default_to_all_four(self, provider_type):
        cfg = _vendor_config(provider_type, {"m": "p"})
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert set(route.model_capabilities) == {
            "text",
            "vision",
            "tools",
            "reasoning",
        }

    def test_xai_is_recognized_by_its_shim_name(self):
        from llm_rosetta_gateway.config.model_capabilities import vendor_capabilities

        caps = vendor_capabilities(
            shim_name="xai--open_responses",
            provider_type=None,
            provider_name="x",
            model="grok-4",
        )
        assert caps == ("text", "vision", "tools", "reasoning")

    @pytest.mark.parametrize(
        "provider_type",
        [
            "deepseek--chat_completions",
            "cohere--chat_completions",
        ],
    )
    def test_text_first_vendors_default_without_vision(self, provider_type):
        cfg = _vendor_config(provider_type, {"m": "p"})
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert set(route.model_capabilities) == {"text", "tools", "reasoning"}

    @pytest.mark.parametrize(
        "model", ["MiniMax-M3", "MiniMax-M3.1-Flash", "MiniMax-M4"]
    )
    def test_minimax_is_multimodal_from_m3(self, model):
        cfg = _vendor_config("minimax--chat_completions", {model: "p"})
        route, _ = resolve(cfg, selection_context(cfg, model, "chat_completions"))
        assert set(route.model_capabilities) == {
            "text",
            "vision",
            "tools",
            "reasoning",
        }

    @pytest.mark.parametrize(
        "model", ["MiniMax-M2", "MiniMax-M2.5-highspeed", "MiniMax-M2.7"]
    )
    def test_minimax_m2_families_stay_text_only(self, model):
        cfg = _vendor_config("minimax--chat_completions", {model: "p"})
        route, _ = resolve(cfg, selection_context(cfg, model, "chat_completions"))
        assert set(route.model_capabilities) == {"text", "tools", "reasoning"}

    def test_deepseek_flash_is_multimodal_but_v4_pro_is_not(self):
        cfg = _vendor_config(
            "deepseek--chat_completions",
            {"deepseek-flash": "p", "deepseek-v4-pro": "p"},
        )
        flash, _ = resolve(
            cfg, selection_context(cfg, "deepseek-flash", "chat_completions")
        )
        pro, _ = resolve(
            cfg, selection_context(cfg, "deepseek-v4-pro", "chat_completions")
        )
        assert "vision" in flash.model_capabilities
        assert set(pro.model_capabilities) == {"text", "tools", "reasoning"}

    def test_an_unknown_vendor_keeps_the_format_baseline(self):
        cfg = _vendor_config("chat_completions", {"m": "p"})
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert set(route.model_capabilities) == {
            "text",
            "vision",
            "tools",
            "reasoning",
        }

    def test_a_declared_model_still_wins(self):
        cfg = _vendor_config(
            "openai--chat_completions",
            {"m": {"provider": "p", "capabilities": ["text"]}},
        )
        route, _ = resolve(cfg, selection_context(cfg, "m", "chat_completions"))
        assert route.model_capabilities == ["text"]

    @pytest.mark.parametrize(
        "model",
        ["gpt-3.5-turbo", "o1-mini-2024-09-12", "o1-preview"],
    )
    def test_older_openai_families_drop_vision(self, model):
        cfg = _vendor_config("openai--chat_completions", {model: "p"})
        route, _ = resolve(cfg, selection_context(cfg, model, "chat_completions"))
        assert "vision" not in route.model_capabilities
        assert "tools" in route.model_capabilities

    @pytest.mark.parametrize("model", ["gpt-5", "gpt-4o", "gpt-4.1"])
    def test_current_openai_families_keep_vision(self, model):
        cfg = _vendor_config("openai--chat_completions", {model: "p"})
        route, _ = resolve(cfg, selection_context(cfg, model, "chat_completions"))
        assert "vision" in route.model_capabilities

    def test_legacy_anthropic_families_are_text_only(self):
        cfg = _vendor_config(
            "anthropic--messages", {"claude-2.1": "p", "claude-sonnet-5-6": "p"}
        )
        old, _ = resolve(cfg, selection_context(cfg, "claude-2.1", "messages"))
        new, _ = resolve(cfg, selection_context(cfg, "claude-sonnet-5-6", "messages"))
        assert old.model_capabilities == ["text"]
        assert "vision" in new.model_capabilities
        assert "tools" in new.model_capabilities

    def test_google_models_all_default_to_vision(self):
        from llm_rosetta_gateway.config.model_capabilities import vendor_capabilities

        for model in ("gemini-1.0-pro", "gemini-2.5-pro", "gemma-4-31b-it"):
            assert vendor_capabilities(
                shim_name="google--google_generate",
                provider_type="google_generate",
                provider_name=None,
                model=model,
            ) == ("text", "vision", "tools", "reasoning")

    def test_the_measurement_still_overrides_the_vendor_default(self):
        cfg = _vendor_config("deepseek--chat_completions", {"deepseek-v4-pro": "p"})
        capability_cache.record(
            "p", cfg.providers["p"], {"deepseek-v4-pro": frozenset({"text", "vision"})}
        )
        route, _ = resolve(
            cfg, selection_context(cfg, "deepseek-v4-pro", "chat_completions")
        )
        assert "vision" in route.model_capabilities
        assert "tools" in route.model_capabilities


class TestVendorListing:
    def test_a_text_first_vendor_listing_omits_vision_without_a_measurement(
        self, monkeypatch
    ):
        async def fake_fetch(info, path, **kwargs):
            return None

        monkeypatch.setattr(models_capabilities, "fetch_model_capabilities", fake_fetch)
        cfg = _vendor_config("deepseek--chat_completions", {"deepseek-v4-pro": "p"})
        entry = _listing(cfg)[0]
        assert entry["capabilities"] == ["text", "tools", "reasoning"]
        assert entry["input_modalities"] == ["text"]

    def test_an_oag_listing_advertises_all_four(self, monkeypatch):
        async def fake_fetch(info, path, **kwargs):
            return None

        monkeypatch.setattr(models_capabilities, "fetch_model_capabilities", fake_fetch)
        cfg = _vendor_config("openai--chat_completions", {"gpt-5": "p"})
        entry = _listing(cfg)[0]
        assert entry["capabilities"] == ["text", "vision", "tools", "reasoning"]
        assert entry["input_modalities"] == ["text", "image"]

    def test_admin_discovery_includes_vendor_defaults(self):
        from llm_rosetta_gateway.admin.routes.config.upstream import (
            _ListingTarget,
            _listing_success,
        )

        body = {"data": [{"id": "gpt-5"}, {"id": "gpt-3.5-turbo"}]}
        resp = SimpleNamespace(body=body, raw_content=b"")
        target = _ListingTarget(
            path="/models",
            url="https://a.example.com/models",
            shim_name="openai--chat_completions",
            shim=None,
            extract_type="chat_completions",
        )
        payload, _status = _listing_success(
            resp, "p", "chat_completions", target, _info()
        )
        assert payload["capabilities"] == {
            "gpt-5": ["text", "vision", "tools", "reasoning"],
            "gpt-3.5-turbo": ["text", "tools"],
        }
