"""A conversion that loses a restriction is refused unless it was allowed.

``allowed_tools`` narrows what the model may call.  A target that cannot state
the list can only forward the bare mode, which lets the model call every
declared tool; the request leg refuses that by default and forwards it, with
the warning, only for a caller that set ``allow_permission_widening``.
"""

from __future__ import annotations

from typing import Any

import pytest

from llm_rosetta import convert
from llm_rosetta.conversion_warnings import WIDENED
from llm_rosetta.converters.base.errors import ConversionError
from llm_rosetta.pipeline import ConversionPipeline

SECRET = "sk-must-not-leak"


def _body(mode: str = "auto", **extra: Any) -> dict[str, Any]:
    return {
        "model": "m",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "get_weather",
                "arguments": f'{{"token": "{SECRET}"}}',
            },
            {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
        ],
        "tools": [
            {
                "type": "function",
                "name": name,
                "description": "",
                "parameters": {"type": "object", "properties": {}},
            }
            for name in ("get_weather", "get_time", "get_news")
        ],
        "tool_choice": {
            "type": "allowed_tools",
            "mode": mode,
            "tools": [{"type": "function", "name": "get_weather"}],
        },
        **extra,
    }


TARGETS = ["chat_completions", "messages", "google_generate"]


def _unstatable(target: str) -> dict[str, Any]:
    """A restriction *target* cannot state.

    Chat states ``auto`` and ``required`` itself (#1862); mode ``none`` is the
    one it cannot.  Messages and generateContent cannot state any.
    """
    return _body(mode="none" if target == "chat_completions" else "auto")


@pytest.mark.parametrize("target", TARGETS)
class TestWhereTheTargetCannotStateTheList:
    def test_the_request_is_refused_by_default(self, target):
        pipe = ConversionPipeline("open_responses", target, baseline=False)
        with pytest.raises(ConversionError) as caught:
            pipe.convert_request(_unstatable(target))
        assert caught.value.phase == "permission_check"

    def test_the_message_names_the_item_and_the_setting(self, target):
        pipe = ConversionPipeline("open_responses", target, baseline=False)
        with pytest.raises(ConversionError) as caught:
            pipe.convert_request(_unstatable(target))
        message = str(caught.value)
        assert "allowed_tools" in message
        assert "allow_permission_widening" in message

    def test_the_message_does_not_echo_tool_arguments(self, target):
        pipe = ConversionPipeline("open_responses", target, baseline=False)
        with pytest.raises(ConversionError) as caught:
            pipe.convert_request(_unstatable(target))
        assert SECRET not in str(caught.value)

    def test_an_allowed_request_goes_through_with_the_warning(self, target):
        pipe = ConversionPipeline(
            "open_responses", target, baseline=False, allow_permission_widening=True
        )
        pipe.convert_request(_unstatable(target))
        assert [w.code for w in pipe.warnings] == [WIDENED]

    def test_the_facade_refuses_by_default_and_follows_the_switch(self, target):
        with pytest.raises(ConversionError):
            convert(
                _unstatable(target),
                target,
                source_provider="open_responses",
                baseline=False,
            )
        out = convert(
            _unstatable(target),
            target,
            source_provider="open_responses",
            baseline=False,
            allow_permission_widening=True,
        )
        assert out


class TestWhereNothingIsWidened:
    def test_a_target_that_states_the_list_is_not_refused(self):
        pipe = ConversionPipeline("open_responses", "open_responses", baseline=False)
        pipe.convert_request(_body())
        assert [w.code for w in pipe.warnings] == []

    def test_a_request_with_no_restriction_is_not_refused(self):
        body = _body()
        del body["tool_choice"]
        pipe = ConversionPipeline("open_responses", "messages", baseline=False)
        pipe.convert_request(body)
        assert [w.code for w in pipe.warnings] == []

    def test_a_convenience_loss_is_not_refused(self):
        # The downgrade of a custom tool is reported, and is not a widening.
        body = _body()
        del body["tool_choice"]
        body["tools"].append(
            {"type": "custom", "name": "apply_patch", "description": "patch"}
        )
        pipe = ConversionPipeline("open_responses", "messages", baseline=False)
        pipe.convert_request(body)
        assert [w.code for w in pipe.warnings] == ["downgraded"]


class TestWhereTheSourceReadLosesTheEntry:
    def test_an_entry_that_names_no_tool_widens_and_is_refused(self):
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "a", "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{}]},
        }
        pipe = ConversionPipeline("chat_completions", "open_responses", baseline=False)
        with pytest.raises(ConversionError) as caught:
            pipe.convert_request(body)
        assert caught.value.phase == "permission_check"
