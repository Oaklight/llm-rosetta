"""MiniMax text shims follow the official Compare Models matrix (docs 2026-12-24)."""

from __future__ import annotations

from typing import Any

import pytest

import llm_rosetta  # noqa: F401  (loads the built-in shims)
from llm_rosetta.contracts.resolver import match_model_reasoning
from llm_rosetta.converters.base.helpers.reasoning import apply_reasoning_config
from llm_rosetta.shims.provider_shim import get_shim as _get_shim


def get_shim(name: str):
    shim = _get_shim(name)
    assert shim is not None
    return shim


LANES = ("minimax--chat_completions", "minimax--messages", "minimax--open_responses")
FORMAT = {
    "minimax--chat_completions": "chat_completions",
    "minimax--messages": "messages",
    "minimax--open_responses": "open_responses",
}
ALWAYS_ON = ("MiniMax-M4", "MiniMax-M4-Highspeed", "MiniMax-M3.1-Flash")
REGIONAL_BASE_URLS = {
    "minimax--chat_completions": (
        "https://api.minimaxi.com/v1",
        "https://api.minimax.io/v1",
        "https://api-us.minimax.io/v1",
    ),
    "minimax--messages": (
        "https://api.minimaxi.com/anthropic",
        "https://api.minimax.io/anthropic",
        "https://api-us.minimax.io/anthropic",
    ),
    "minimax--open_responses": (
        "https://api.minimaxi.com/v1",
        "https://api.minimax.io/v1",
        "https://api-us.minimax.io/v1",
    ),
}


def _post(lane: str, body: dict) -> dict:
    shim = get_shim(lane)
    for transform in shim.post_ir_transforms:
        body = transform(body)
    return body


def _reasoning(lane: str, model: str, ir: Any) -> dict:
    cap = match_model_reasoning(get_shim(lane), model) or get_shim(lane).reasoning
    assert cap is not None
    return apply_reasoning_config(ir, cap, converter_type=FORMAT[lane], max_tokens=4096)


class TestRegionalHints:
    @pytest.mark.parametrize("lane", LANES)
    def test_regional_base_urls_are_user_visible(self, lane):
        shim = get_shim(lane)
        default, international, us = REGIONAL_BASE_URLS[lane]

        assert shim.connection.base_url == default
        assert shim.hint_msg is not None
        assert set(shim.hint_msg) == {"en", "zh"}
        for text in shim.hint_msg.values():
            assert default in text
            assert international in text
            assert us in text
        assert "M4/M4-Highspeed" in shim.hint_msg["en"]
        assert "pay-as-you-go" in shim.hint_msg["en"]


class TestLimits:
    @pytest.mark.parametrize(
        ("model", "window", "output"),
        [
            ("minimax-m4", 1_000_000, 256_000),
            ("minimax-m4-highspeed", 1_000_000, 256_000),
            ("minimax-m3.1-flash", 1_000_000, 512_000),
            ("minimax-m3", 1_000_000, 512_000),
            ("deepseek-flash", 1_000_000, 384_000),
        ],
    )
    def test_limits(self, model, window, output):
        for lane in LANES:
            limits = (get_shim(lane).model_limits or {})[model]
            assert (limits.context_window, limits.max_output_tokens) == (window, output)


class TestSamplingFields:
    @pytest.mark.parametrize("lane", LANES)
    @pytest.mark.parametrize("model", [*ALWAYS_ON, "MiniMax-M3"])
    def test_fixed_fields_stripped(self, lane, model):
        out = _post(lane, {"model": model, "temperature": 0.2, "top_p": 0.5})
        assert "temperature" not in out and "top_p" not in out

    @pytest.mark.parametrize("lane", LANES)
    @pytest.mark.parametrize("model", ALWAYS_ON)
    def test_service_tier_unsupported_on_m4_family(self, lane, model):
        assert "service_tier" not in _post(
            lane, {"model": model, "service_tier": "priority"}
        )

    @pytest.mark.parametrize("lane", LANES)
    def test_m3_keeps_service_tier(self, lane):
        out = _post(lane, {"model": "MiniMax-M3", "service_tier": "priority"})
        assert out["service_tier"] == "priority"

    @pytest.mark.parametrize("lane", LANES)
    def test_legacy_and_unknown_models_untouched(self, lane):
        for model in ("MiniMax-M2.7", "MiniMax-M2.5"):
            body = {"model": model, "temperature": 0.3, "top_p": 0.8}
            out = _post(lane, dict(body))
            assert out["temperature"] == 0.3 and out["top_p"] == 0.8

    @pytest.mark.parametrize("lane", LANES)
    def test_deepseek_flash_thinking_on_keeps_top_p_only(self, lane):
        out = _post(
            lane,
            {
                "model": "DeepSeek-Flash",
                "temperature": 0.3,
                "top_p": 0.97,
                "service_tier": "x",
            },
        )
        assert out == {"model": "DeepSeek-Flash", "top_p": 0.97}

    @pytest.mark.parametrize(
        "off",
        [
            {"thinking": {"type": "disabled"}},
            {"reasoning_effort": "none"},
            {"reasoning": {"effort": "none"}},
            {"output_config": {"effort": "none"}},
        ],
    )
    def test_deepseek_flash_thinking_off_keeps_temperature_only(self, off):
        out = _post(
            "minimax--chat_completions",
            {"model": "DeepSeek-Flash", "temperature": 0.3, "top_p": 0.97, **off},
        )
        assert out["temperature"] == 0.3 and "top_p" not in out

    def test_no_model_is_left_alone(self):
        assert _post("minimax--messages", {"temperature": 0.3})["temperature"] == 0.3


class TestThinking:
    @pytest.mark.parametrize("lane", LANES)
    @pytest.mark.parametrize("model", ALWAYS_ON)
    def test_always_on_models_never_receive_disabled(self, lane, model):
        assert "thinking" not in _reasoning(lane, model, {"mode": "disabled"})
        assert "thinking" not in _reasoning(lane, model, {"effort": "none"})

    @pytest.mark.parametrize("lane", LANES)
    def test_omitted_control_adds_nothing(self, lane):
        for model in (*ALWAYS_ON, "MiniMax-M3", "DeepSeek-Flash"):
            assert _reasoning(lane, model, {}) == {}

    @pytest.mark.parametrize(
        ("lane", "expected"),
        [
            ("minimax--chat_completions", {"reasoning_effort": "xhigh"}),
            ("minimax--messages", {"output_config": {"effort": "xhigh"}}),
            ("minimax--open_responses", {"reasoning": {"effort": "xhigh"}}),
        ],
    )
    def test_effort_field_per_dialect(self, lane, expected):
        out = _reasoning(lane, "MiniMax-M4", {"effort": "xhigh"})
        assert {k: v for k, v in out.items() if k != "thinking"} == expected

    @pytest.mark.parametrize("lane", LANES)
    def test_minimal_clamps_to_low(self, lane):
        out = _reasoning(lane, "MiniMax-M4", {"effort": "minimal"})
        assert "minimal" not in str(out) and "low" in str(out)

    @pytest.mark.parametrize("lane", LANES)
    def test_m3_has_no_depth_tuning(self, lane):
        out = _reasoning(lane, "MiniMax-M3", {"effort": "high"})
        assert "effort" not in str(out) and "reasoning_effort" not in out

    @pytest.mark.parametrize("lane", ["minimax--chat_completions", "minimax--messages"])
    def test_m3_and_deepseek_can_disable(self, lane):
        for model in ("MiniMax-M3", "DeepSeek-Flash"):
            assert _reasoning(lane, model, {"mode": "disabled"}) == {
                "thinking": {"type": "disabled"}
            }

    def test_legacy_models_keep_lane_policy(self):
        assert (
            _reasoning("minimax--messages", "MiniMax-M2.7", {"effort": "high"}).get(
                "output_config"
            )
            is None
        )
        out = _reasoning(
            "minimax--chat_completions", "MiniMax-M2.7", {"effort": "high"}
        )
        assert out["reasoning_effort"] == "high"


class TestReasoningSplit:
    def test_split_requested_whenever_thinking_present(self):
        out = _post(
            "minimax--chat_completions",
            {"model": "MiniMax-M4", "thinking": {"type": "adaptive"}},
        )
        assert out["reasoning_split"] is True

    def test_omitted_thinking_sends_no_split(self):
        assert "reasoning_split" not in _post(
            "minimax--chat_completions", {"model": "MiniMax-M4"}
        )
