"""OpenAI Chat states ``allowed_tools`` in the nested shape (#1862).

Measured live (``tests/fixtures/openai_chat_allowed_tools_live.json``): Chat
accepts ``{"type":"allowed_tools","allowed_tools":{"mode":M,"tools":[...]}}``
with ``M`` in ``auto``/``required`` and entries ``{"type":"function",
"function":{"name":N}}``, and rejects the flat shape the library used to write
(``400 Missing required parameter: 'tool_choice.function'``).

So a Chat target carries the restriction instead of widening it, and a Chat
source's nested form is read instead of silently dropped (which also turned
``required`` into ``auto``).  What Chat cannot state -- mode ``none`` -- still
widens, reported with the ``WIDENED`` code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta import convert
from llm_rosetta.conversion_warnings import WIDENED
from llm_rosetta.converters.base.errors import ConversionError
from llm_rosetta.converters.llm.chat_completions import ChatCompletionsConverter
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.pipeline import ConversionPipeline

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "openai_chat_allowed_tools_live.json"
    ).read_text(encoding="utf-8")
)

_SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def _tools(*names: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": "d", "parameters": _SCHEMA},
        }
        for name in names
    ]


def _chat(tool_choice: Any) -> dict[str, Any]:
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": _tools("get_weather", "get_time", "get_news", "apply_patch"),
        "tool_choice": tool_choice,
    }


def _nested(mode: str, *names: str) -> dict[str, Any]:
    return {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": mode,
            "tools": [{"type": "function", "function": {"name": n}} for n in names],
        },
    }


def _responses(mode: str, *names: str) -> dict[str, Any]:
    return {
        "model": "m",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "tools": [
            {"type": "function", "name": n, "description": "", "parameters": _SCHEMA}
            for n in ("get_weather", "get_time", "get_news")
        ],
        "tool_choice": {
            "type": "allowed_tools",
            "mode": mode,
            "tools": [{"type": "function", "name": n} for n in names],
        },
    }


def _live_ids(entries: list[dict[str, Any]]) -> list[str]:
    return [entry["name"] for entry in entries]


class TestTheLiveShapes:
    """Every body the API accepted is read, and every one it refused is never written."""

    @pytest.mark.parametrize(
        "case", _LIVE["accepted"], ids=_live_ids(_LIVE["accepted"])
    )
    def test_an_accepted_body_is_read_into_the_ir(self, case):
        ir = ChatCompletionsConverter().request_from_provider(
            _chat(case["tool_choice"])
        )

        wire = case["tool_choice"]["allowed_tools"]
        assert (
            ir["tool_choice"]["mode"]
            == {"auto": "auto", "required": "any"}[wire["mode"]]
        )
        assert [ref["name"] for ref in ir["tool_choice"]["allowed_tools"]] == [
            (tool.get("function") or tool.get("custom"))["name"]
            for tool in wire["tools"]
        ]

    @pytest.mark.parametrize(
        "case",
        [c for c in _LIVE["accepted"] if "custom" not in json.dumps(c)],
        ids=lambda c: c["name"],
    )
    def test_an_accepted_body_is_written_back_unchanged(self, case):
        converter = ChatCompletionsConverter()
        body = _chat(case["tool_choice"])

        written, _ = converter.request_to_provider(
            converter.request_from_provider(body)
        )

        assert written["tool_choice"] == case["tool_choice"]

    @pytest.mark.parametrize(
        "case", _LIVE["rejected"], ids=_live_ids(_LIVE["rejected"])
    )
    def test_a_refused_body_is_never_written(self, case):
        written_choices = []
        converter = ChatCompletionsConverter()
        for mode in ("auto", "required", "none"):
            for names in (["get_weather"], ["get_weather", "get_time"]):
                ir = converter.request_from_provider(_chat(_nested(mode, *names)))
                written, _ = converter.request_to_provider(
                    ir, context=ConversionContext()
                )
                written_choices.append(written["tool_choice"])

        assert case["tool_choice"] not in written_choices

    def test_the_old_flat_shape_is_still_read(self):
        """A client body in the shape the library used to write keeps its meaning."""
        flat = _LIVE["rejected"][0]["tool_choice"]
        ir = ChatCompletionsConverter().request_from_provider(_chat(flat))

        assert ir["tool_choice"]["mode"] == "auto"
        assert ir["tool_choice"]["allowed_tools"] == [{"name": "get_weather"}]

    def test_a_custom_entry_is_read_and_written_as_a_function_entry(self):
        """Chat takes a function-shaped entry for a custom tool too (measured)."""
        custom = next(c for c in _LIVE["accepted"] if "custom entry" in c["name"])
        converter = ChatCompletionsConverter()

        ir = converter.request_from_provider(_chat(custom["tool_choice"]))
        written, _ = converter.request_to_provider(ir)

        assert written["tool_choice"] == _nested("auto", "apply_patch")


class TestRequiredStaysRequired:
    def test_a_nested_required_is_not_read_as_auto(self):
        ir = ChatCompletionsConverter().request_from_provider(
            _chat(_nested("required", "get_weather", "get_time"))
        )

        assert ir["tool_choice"]["mode"] == "any"
        assert ir["tool_choice"]["allowed_tools"] == [
            {"name": "get_weather"},
            {"name": "get_time"},
        ]

    @pytest.mark.parametrize("mode", ["auto", "required"])
    @pytest.mark.parametrize(
        "names", [["get_weather"], ["get_weather", "get_time", "get_news"]]
    )
    def test_chat_to_chat_is_a_fixed_point(self, mode, names):
        body = _chat(_nested(mode, *names))
        converter = ChatCompletionsConverter()

        once, _ = converter.request_to_provider(converter.request_from_provider(body))
        twice, _ = converter.request_to_provider(converter.request_from_provider(once))

        assert once["tool_choice"] == body["tool_choice"]
        assert twice["tool_choice"] == once["tool_choice"]


class TestAChatTargetCarriesTheRestriction:
    @pytest.mark.parametrize("mode", ["auto", "required"])
    def test_a_responses_restriction_reaches_chat_without_a_warning(self, mode):
        pipe = ConversionPipeline("open_responses", "chat_completions", baseline=False)

        out = pipe.convert_request(_responses(mode, "get_weather", "get_time"))

        assert out["tool_choice"] == _nested(mode, "get_weather", "get_time")
        assert [w.code for w in pipe.warnings] == []

    def test_the_facade_does_not_refuse_it(self):
        out = convert(
            _responses("auto", "get_weather"),
            "chat_completions",
            source_provider="open_responses",
            baseline=False,
        )

        assert out["tool_choice"] == _nested("auto", "get_weather")

    def test_chat_to_responses_keeps_a_nested_restriction(self):
        out = convert(
            _chat(_nested("required", "get_weather")),
            "open_responses",
            source_provider="chat_completions",
            baseline=False,
        )

        assert out["tool_choice"] == {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": "get_weather"}],
        }


class TestWhatChatCannotStateStillWidens:
    def test_mode_none_widens_with_the_widened_code(self):
        pipe = ConversionPipeline(
            "open_responses",
            "chat_completions",
            baseline=False,
            allow_permission_widening=True,
        )

        out = pipe.convert_request(_responses("none", "get_weather"))

        assert out["tool_choice"] == "none"
        assert [w.code for w in pipe.warnings] == [WIDENED]

    def test_mode_none_is_refused_unless_allowed(self):
        pipe = ConversionPipeline("open_responses", "chat_completions", baseline=False)

        with pytest.raises(ConversionError) as caught:
            pipe.convert_request(_responses("none", "get_weather"))

        assert caught.value.phase == "permission_check"

    def test_a_nested_entry_that_names_nothing_is_reported_by_the_reader(self):
        choice = {
            "type": "allowed_tools",
            "allowed_tools": {"mode": "auto", "tools": [{"type": "function"}]},
        }
        ctx = ConversionContext()

        ir = ChatCompletionsConverter().request_from_provider(
            _chat(choice), context=ctx
        )

        assert "allowed_tools" not in ir["tool_choice"]
        assert any("names no tool" in w for w in ctx.warnings), ctx.warnings
