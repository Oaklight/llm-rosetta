"""Mid-conversation system messages in the Messages target.

Current Claude models accept ``{"role": "system", ...}`` inside ``messages``;
older models do not.  The converter keeps the native role for the former and
falls back to the configured hoist for the latter.  A system message at
``messages[0]`` is always moved to the top-level ``system`` field.
"""

from __future__ import annotations

from typing import Any, cast

from llm_rosetta.converters.llm.messages import MessagesConverter
from llm_rosetta.converters.llm.messages.model_capabilities import (
    supports_mid_conversation_system,
)
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.model.request import IRRequest
from llm_rosetta.pipeline import ConversionPipeline


def _text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def _user(value: str) -> dict[str, Any]:
    return {"role": "user", "content": [_text(value)]}


def _system(value: str) -> dict[str, Any]:
    return {"role": "system", "content": [_text(value)]}


def _request(model: str, messages: list[dict[str, Any]]) -> IRRequest:
    return cast(IRRequest, {"model": model, "messages": messages})


class TestModelCapability:
    """The model-id predicate that selects native support."""

    def test_current_models_support_the_native_role(self) -> None:
        for model in (
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-fable-5",
            "claude-fable-5-1",
            "claude-mythos-5",
            "claude-mythos-5-1",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        ):
            assert supports_mid_conversation_system(model), model

    def test_aliases_and_snapshots_are_recognized(self) -> None:
        assert supports_mid_conversation_system("claude-opus-5.5")
        assert supports_mid_conversation_system("claude-opus-5-5[1m]")
        assert supports_mid_conversation_system("claude-opus-4-8-20260101")

    def test_older_and_unknown_models_do_not(self) -> None:
        for model in (
            "claude-sonnet-4-5",
            "claude-sonnet-5",
            "claude-opus-4-7",
            "claude-opus-6",
            "",
            None,
        ):
            assert not supports_mid_conversation_system(model), model


class TestMessagesWriter:
    """The converter's native-role and fallback paths."""

    def setup_method(self) -> None:
        self.converter = MessagesConverter()

    def test_a_current_model_keeps_a_late_system_message(self) -> None:
        result, _ = self.converter.request_to_provider(
            _request(
                "claude-opus-5-5",
                [_user("one"), _system("late"), _user("two")],
            )
        )

        assert [message["role"] for message in result["messages"]] == [
            "user",
            "system",
            "user",
        ]
        assert result["messages"][1]["content"] == [_text("late")]
        assert "system" not in result

    def test_messages_zero_is_always_extracted(self) -> None:
        result, _ = self.converter.request_to_provider(
            _request(
                "claude-opus-5-5",
                [_system("lead"), _user("one"), _system("late"), _user("two")],
            )
        )

        assert result["system"] == [_text("lead")]
        assert [message["role"] for message in result["messages"]] == [
            "user",
            "system",
            "user",
        ]

    def test_a_leading_message_merges_with_the_existing_instruction(self) -> None:
        request = _request("claude-opus-5-5", [_system("lead"), _user("one")])
        request["system_instruction"] = cast(Any, [_text("base")])

        result, _ = self.converter.request_to_provider(request)

        assert result["system"] == [_text("base"), _text("lead")]

    def test_an_older_model_still_hoists(self) -> None:
        result, _ = self.converter.request_to_provider(
            _request(
                "claude-sonnet-4-5",
                [_user("one"), _system("late"), _user("two")],
            )
        )

        assert [message["role"] for message in result["messages"]] == [
            "user",
            "user",
            "user",
        ]
        assert "<system>" in result["messages"][1]["content"][0]["text"]

    def test_config_false_keeps_the_late_message_on_an_older_model(self) -> None:
        context = ConversionContext(options={"hoist_late_system_messages": False})
        result, _ = self.converter.request_to_provider(
            _request(
                "claude-sonnet-4-5",
                [_user("one"), _system("late"), _user("two")],
            ),
            context=context,
        )

        assert [message["role"] for message in result["messages"]] == [
            "user",
            "system",
            "user",
        ]

    def test_config_true_still_hoists_a_current_model(self) -> None:
        context = ConversionContext(options={"hoist_late_system_messages": True})
        result, _ = self.converter.request_to_provider(
            _request(
                "claude-opus-5-5",
                [_user("one"), _system("late"), _user("two")],
            ),
            context=context,
        )

        assert [message["role"] for message in result["messages"]] == [
            "user",
            "user",
            "user",
        ]


class TestPipelineRouting:
    """The pipeline resolves the model and hands the decision to the writer."""

    def test_a_current_model_keeps_the_native_role(self) -> None:
        pipeline = ConversionPipeline("messages", "messages")
        result = pipeline.convert_request(
            {
                "model": "claude-opus-5-5",
                "max_tokens": 16,
                "messages": [_user("one"), _system("late"), _user("two")],
            }
        )

        assert [message["role"] for message in result["messages"]] == [
            "user",
            "system",
            "user",
        ]

    def test_an_older_model_still_hoists(self) -> None:
        pipeline = ConversionPipeline("messages", "messages")
        result = pipeline.convert_request(
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 16,
                "messages": [_user("one"), _system("late"), _user("two")],
            }
        )

        assert [message["role"] for message in result["messages"]] == [
            "user",
            "user",
            "user",
        ]

    def test_config_false_is_not_bypassed_for_an_older_model(self) -> None:
        pipeline = ConversionPipeline(
            "messages", "messages", hoist_system_messages=False
        )
        result = pipeline.convert_request(
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 16,
                "messages": [_user("one"), _system("late"), _user("two")],
            }
        )

        assert [message["role"] for message in result["messages"]] == [
            "user",
            "system",
            "user",
        ]
