"""
OpenAI Responses API stream converter unit tests.
"""

from typing import Any, cast

import pytest

from llm_rosetta import OpenResponsesConverter, StreamContext
from llm_rosetta.converters.llm.open_responses import OpenAIResponsesConverter
from llm_rosetta.converters.llm.open_responses.stream_context import (
    OpenResponsesStreamContext,
)
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.ir.model.stream import (
    ContentBlockEndEvent,
    ContentBlockStartEvent,
    FinishEvent,
    ReasoningDeltaEvent,
    RefusalDeltaEvent,
    StreamEndEvent,
    StreamStartEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    UsageEvent,
)


class TestStreamResponseFromProvider:
    """Tests for stream_response_from_provider."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    # --- Text delta ---

    def test_text_delta(self):
        """response.output_text.delta produces TextDeltaEvent."""
        event = {
            "type": "response.output_text.delta",
            "delta": "Hello",
            "output_index": 0,
            "content_index": 0,
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == "Hello"

    def test_text_delta_with_extra_fields(self):
        """Extra fields (e.g. argo obfuscation) on delta events are ignored."""
        event = {
            "type": "response.output_text.delta",
            "delta": "Hi",
            "output_index": 0,
            "content_index": 0,
            "obfuscation": "KBYmTIWn5odcaz",
            "logprobs": [],
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == "Hi"

    def test_text_delta_empty_string(self):
        """Empty text delta still produces an event."""
        event = {
            "type": "response.output_text.delta",
            "delta": "",
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == ""

    # --- Reasoning delta ---

    def test_reasoning_summary_delta(self):
        """response.reasoning_summary_text.delta produces ReasoningDeltaEvent."""
        event = {
            "type": "response.reasoning_summary_text.delta",
            "delta": "Let me think...",
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "reasoning_delta"
        assert events[0]["reasoning"] == "Let me think..."

    # --- Tool call start ---

    def test_tool_call_start_function_call(self):
        """response.output_item.added with function_call produces ToolCallStartEvent."""
        event = {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "get_weather",
                "arguments": "",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "tool_call_start"
        assert events[0]["tool_call_id"] == "call_abc"
        assert events[0]["tool_name"] == "get_weather"
        assert events[0]["tool_call_index"] == 1

    def test_tool_call_start_carries_the_group(self):
        """A ``namespace`` the upstream echoed becomes the IR ``tool_group``."""
        event = {
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "wait",
                "namespace": "agents",
                "arguments": "",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "tool_call_start"
        assert events[0]["tool_group"] == "agents"
        # The group lives in its own field, not in provider_metadata.
        assert "namespace" not in events[0].get("provider_metadata", {})

    def test_tool_call_start_without_a_namespace_has_no_group(self):
        event = {
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "get_weather",
                "arguments": "",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert "tool_group" not in events[0]

    def test_custom_tool_call_start_carries_the_group(self):
        event = {
            "type": "response.output_item.added",
            "item": {
                "type": "custom_tool_call",
                "call_id": "call_x",
                "name": "edit",
                "namespace": "b",
                "input": "",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert events[0]["type"] == "tool_call_start"
        assert events[0]["tool_group"] == "b"

    def test_output_item_added_non_function_call(self):
        """response.output_item.added with non-function_call type produces no events."""
        event = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [],
            },
        }
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_tool_call_start_no_output_index(self):
        """ToolCallStartEvent without output_index omits tool_call_index."""
        event = {
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "call_id": "call_xyz",
                "name": "search",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert "tool_call_index" not in events[0]

    # --- Tool call arguments delta ---

    def test_tool_call_arguments_delta(self):
        """response.function_call_arguments.delta produces ToolCallDeltaEvent."""
        event = {
            "type": "response.function_call_arguments.delta",
            "call_id": "call_abc",
            "delta": '{"city":',
            "output_index": 1,
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "tool_call_delta"
        assert events[0]["tool_call_id"] == "call_abc"
        assert events[0]["arguments_delta"] == '{"city":'
        assert events[0]["tool_call_index"] == 1

    def test_tool_call_arguments_delta_no_output_index(self):
        """ToolCallDeltaEvent without output_index omits tool_call_index."""
        event = {
            "type": "response.function_call_arguments.delta",
            "call_id": "call_abc",
            "delta": '{"x":1}',
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert "tool_call_index" not in events[0]

    # --- Response completed ---

    def test_response_completed_stop(self):
        """response.completed with status 'completed' produces FinishEvent with 'stop'."""
        event = {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert len(finish_events) == 1
        assert finish_events[0]["finish_reason"]["reason"] == "stop"

    def test_response_completed_with_tool_calls(self):
        """response.completed with function_call output sets reason to 'tool_calls'."""
        event = {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "search",
                        "arguments": "{}",
                    }
                ],
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "tool_calls"

    def test_response_completed_incomplete_max_tokens(self):
        """response.completed with incomplete status and max_output_tokens reason."""
        event = {
            "type": "response.completed",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "length"

    def test_response_completed_incomplete_content_filter(self):
        """response.completed with incomplete status and content_filter reason."""
        event = {
            "type": "response.completed",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
                "output": [],
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "content_filter"

    def test_response_completed_with_usage(self):
        """response.completed with usage produces both FinishEvent and UsageEvent."""
        event = {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        types = [e["type"] for e in events]
        assert "finish" in types
        assert "usage" in types
        usage_event = [e for e in events if e["type"] == "usage"][0]
        assert usage_event["usage"]["prompt_tokens"] == 10
        assert usage_event["usage"]["completion_tokens"] == 5
        assert usage_event["usage"]["total_tokens"] == 15

    # --- Response failed ---

    def test_response_failed(self):
        """response.failed produces FinishEvent with 'error'."""
        event = {
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {"message": "Something went wrong"},
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "finish"
        assert events[0]["finish_reason"]["reason"] == "error"

    def test_response_failed_carries_the_error_envelope(self):
        """The failure's own error object rides the IR to the target leg."""
        event = {
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {"code": "rate_limit_exceeded", "message": "slow down"},
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert events[0]["provider_metadata"]["responses_error"] == {
            "code": "rate_limit_exceeded",
            "message": "slow down",
        }

    def test_response_failed_without_an_error_object(self):
        """A bare failure carries no envelope rather than an invented one."""
        event = {"type": "response.failed", "response": {"status": "failed"}}
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert events[0]["type"] == "finish"
        assert "provider_metadata" not in events[0]

    def test_response_incomplete_is_a_terminal_event(self):
        """The third terminal event closes the turn like response.completed."""
        event = {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        finish = [e for e in events if e["type"] == "finish"]
        assert len(finish) == 1
        assert finish[0]["finish_reason"]["reason"] == "length"

    # --- Ignored events ---

    def test_response_created_ignored(self):
        """response.created produces no events."""
        event = {"type": "response.created", "response": {}}
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_response_in_progress_dropped(self):
        """response.in_progress is dropped (re-synthesised on the to_provider side)."""
        event = {"type": "response.in_progress", "response": {}}
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_output_item_done_ignored(self):
        """response.output_item.done produces no events."""
        event = {"type": "response.output_item.done", "item": {}}
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_content_part_added_ignored(self):
        """response.content_part.added produces no events."""
        event = {"type": "response.content_part.added", "part": {}}
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_output_text_done_ignored(self):
        """response.output_text.done produces no events."""
        event = {"type": "response.output_text.done", "text": "final"}
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_function_call_arguments_done_ignored(self):
        """response.function_call_arguments.done produces no events."""
        event = {
            "type": "response.function_call_arguments.done",
            "arguments": "{}",
        }
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_unknown_event_ignored(self):
        """Unknown event type produces no events."""
        event = {"type": "some.unknown.event"}
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    # --- SDK object normalization ---

    def test_normalize_sdk_object(self):
        """SDK objects with model_dump() are normalized."""

        class MockEvent:
            def model_dump(self):
                return {
                    "type": "response.output_text.delta",
                    "delta": "sdk",
                }

        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                cast(dict[str, Any], MockEvent())
            ),
        )
        assert len(events) == 1
        assert events[0]["text"] == "sdk"


class TestStreamResponseToProvider:
    """Tests for stream_response_to_provider."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def test_text_delta(self):
        """TextDeltaEvent → response.output_text.delta."""
        event = cast(TextDeltaEvent, {"type": "text_delta", "text": "Hello"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.output_text.delta"
        assert result["delta"] == "Hello"

    def test_reasoning_delta(self):
        """ReasoningDeltaEvent → response.reasoning_summary_text.delta with lifecycle."""
        event = cast(
            ReasoningDeltaEvent,
            {"type": "reasoning_delta", "reasoning": "thinking..."},
        )
        result = self.converter.stream_response_to_provider(event)
        assert isinstance(result, list)
        # Without context: just the delta event
        delta = result[-1]
        assert delta["type"] == "response.reasoning_summary_text.delta"
        assert delta["delta"] == "thinking..."

    def test_tool_call_start(self):
        """ToolCallStartEvent → response.output_item.added."""
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_abc",
                "tool_name": "search",
                "tool_call_index": 1,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.output_item.added"
        assert result["item"]["id"] == "call_abc"
        assert result["item"]["type"] == "function_call"
        assert result["item"]["call_id"] == "call_abc"
        assert result["item"]["name"] == "search"
        assert result["output_index"] == 1

    def test_tool_call_start_no_index(self):
        """ToolCallStartEvent without tool_call_index defaults output_index to 0."""
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_abc",
                "tool_name": "search",
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["item"]["id"] == "call_abc"
        assert result["output_index"] == 0

    def test_tool_call_delta(self):
        """ToolCallDeltaEvent → response.function_call_arguments.delta."""
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_abc",
                "arguments_delta": '{"city":',
                "tool_call_index": 1,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.function_call_arguments.delta"
        assert result["item_id"] == "call_abc"
        assert result["delta"] == '{"city":'
        assert result["output_index"] == 1

    def test_tool_call_delta_no_index(self):
        """ToolCallDeltaEvent without tool_call_index defaults output_index to 0."""
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_abc",
                "arguments_delta": "{}",
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["item_id"] == "call_abc"
        assert result["output_index"] == 0

    def test_tool_call_delta_empty_id_resolved_by_index(self):
        """ToolCallDeltaEvent with empty tool_call_id resolved via context index."""
        ctx = OpenResponsesStreamContext()
        # Simulate a prior tool_call_start that registered the call
        ctx.register_tool_call("call_abc", "get_weather")
        ctx.register_tool_call_item("call_abc", "call_abc")

        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "",
                "arguments_delta": '{"city":"Beijing"}',
                "tool_call_index": 0,
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["type"] == "response.function_call_arguments.delta"
        assert result["item_id"] == "call_abc"
        assert result["delta"] == '{"city":"Beijing"}'
        # Verify args were accumulated under the resolved call_id
        assert ctx.get_tool_call_args("call_abc") == '{"city":"Beijing"}'

    def test_finish_event_stop(self):
        """FinishEvent with 'stop' → response.completed with status 'completed'."""
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "stop"}},
        )
        results = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(event)
        )
        completed = next(r for r in results if r["type"] == "response.completed")
        assert completed["response"]["status"] == "completed"

    def test_finish_event_length(self):
        """FinishEvent with 'length' → response.incomplete with status 'incomplete'."""
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "length"}},
        )
        results = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(event)
        )
        terminal = next(r for r in results if r["type"] == "response.incomplete")
        assert terminal["response"]["status"] == "incomplete"
        assert (
            terminal["response"]["incomplete_details"]["reason"] == "max_output_tokens"
        )
        assert [r for r in results if r["type"] == "response.completed"] == []

    def test_finish_event_error(self):
        """FinishEvent with 'error' → an error event, then response.failed."""
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "error"}},
        )
        results = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(event)
        )
        assert [r["type"] for r in results] == ["error", "response.failed"]
        failed = results[-1]["response"]
        assert failed["status"] == "failed"
        # The error event and the response carry the same envelope.
        assert results[0]["error"] == failed["error"]
        assert failed["error"]["code"] == "server_error"

    def test_finish_event_error_carries_the_source_envelope(self):
        """A failure that knows its error ships that code and message."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "error"},
                "provider_metadata": {
                    "responses_error": {
                        "code": "rate_limit_exceeded",
                        "message": "slow down",
                    }
                },
            },
        )
        results = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(event)
        )
        assert [r["type"] for r in results] == ["error", "response.failed"]
        assert results[0]["error"]["code"] == "rate_limit_exceeded"
        assert results[0]["error"]["message"] == "slow down"
        assert results[-1]["response"]["error"]["code"] == "rate_limit_exceeded"

    def test_finish_event_content_filter(self):
        """FinishEvent with 'content_filter' → response.incomplete."""
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "content_filter"}},
        )
        results = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(event)
        )
        terminal = next(r for r in results if r["type"] == "response.incomplete")
        assert terminal["response"]["status"] == "incomplete"
        assert terminal["response"]["incomplete_details"] == {
            "reason": "content_filter"
        }

    def test_finish_event_tool_calls(self):
        """FinishEvent with 'tool_calls' → response.completed with status 'completed'."""
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "tool_calls"}},
        )
        results = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(event)
        )
        completed = next(r for r in results if r["type"] == "response.completed")
        assert completed["response"]["status"] == "completed"

    def test_usage_event(self):
        """UsageEvent → response.completed with usage."""
        event = cast(
            UsageEvent,
            {
                "type": "usage",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.completed"
        assert result["response"]["usage"]["input_tokens"] == 10
        assert result["response"]["usage"]["output_tokens"] == 5
        assert result["response"]["usage"]["total_tokens"] == 15

    def test_unknown_event_type(self):
        """Unknown event type returns empty dict."""
        event = cast(TextDeltaEvent, {"type": "unknown_event"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}


class TestStreamRoundTrip:
    """Round-trip tests: provider → IR → provider."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def test_text_delta_round_trip(self):
        """Text delta round-trip preserves content."""
        original = {
            "type": "response.output_text.delta",
            "delta": "Hello",
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(original))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["type"] == "response.output_text.delta"
        assert restored["delta"] == "Hello"

    def test_reasoning_delta_round_trip(self):
        """Reasoning delta round-trip preserves content."""
        original = {
            "type": "response.reasoning_summary_text.delta",
            "delta": "step 1",
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(original))
        result = self.converter.stream_response_to_provider(events[0])
        assert isinstance(result, list)
        delta = result[-1]
        assert delta["type"] == "response.reasoning_summary_text.delta"
        assert delta["delta"] == "step 1"

    def test_tool_call_start_round_trip(self):
        """Tool call start round-trip preserves id and name."""
        original = {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "search",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(original))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["item"]["id"] == "call_abc"
        assert restored["item"]["call_id"] == "call_abc"
        assert restored["item"]["name"] == "search"
        assert restored["output_index"] == 1

    def test_tool_call_delta_round_trip(self):
        """Tool call delta round-trip preserves arguments."""
        original = {
            "type": "response.function_call_arguments.delta",
            "call_id": "call_abc",
            "delta": '{"q": "test"}',
            "output_index": 1,
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(original))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["item_id"] == "call_abc"
        assert restored["delta"] == '{"q": "test"}'


class TestForcedResponsesStreamPipeline:
    """Forced Responses-to-Responses streaming through the public pipeline."""

    @staticmethod
    def _reasoning_chunks(
        item_id: str, text: str, encrypted_content: str | None
    ) -> list[dict[str, Any]]:
        final_item = {
            "id": item_id,
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": text}],
            "status": "completed",
        }
        if encrypted_content is not None:
            final_item["encrypted_content"] = encrypted_content
        return [
            {
                "type": "response.created",
                "response": {
                    "id": "resp_source",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "in_progress",
                    "output": [],
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "reasoning",
                    "summary": [],
                    "status": "in_progress",
                },
            },
            {
                "type": "response.reasoning_summary_part.added",
                "item_id": item_id,
                "output_index": 0,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": ""},
            },
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": item_id,
                "output_index": 0,
                "summary_index": 0,
                "delta": text,
            },
            {
                "type": "response.reasoning_summary_text.done",
                "item_id": item_id,
                "output_index": 0,
                "summary_index": 0,
                "text": text,
            },
            {
                "type": "response.reasoning_summary_part.done",
                "item_id": item_id,
                "output_index": 0,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": text},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": final_item,
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_source",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "completed",
                    "output": [final_item],
                },
            },
        ]

    @staticmethod
    def _run(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pipeline = ConversionPipeline(
            "openai--open_responses", "openai--open_responses", baseline=False
        )
        pipeline.convert_request(
            {"model": "gpt-test", "input": "hello", "stream": True}
        )
        processor = pipeline.create_stream_processor()
        return [event for chunk in chunks for event in processor.process_chunk(chunk)]

    @staticmethod
    def _reasoning_projection(events: list[dict[str, Any]]) -> dict[str, Any]:
        added = next(
            event
            for event in events
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "reasoning"
        )
        delta = next(
            event
            for event in events
            if event["type"] == "response.reasoning_summary_text.delta"
        )
        done = next(
            event
            for event in events
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        )
        completed = next(
            event for event in events if event["type"] == "response.completed"
        )
        completed_reasoning = next(
            item
            for item in completed["response"]["output"]
            if item["type"] == "reasoning"
        )
        return {
            "added_id": added["item"]["id"],
            "delta_id": delta["item_id"],
            "done_id": done["item"]["id"],
            "done_blob": done["item"].get("encrypted_content"),
            "completed_id": completed_reasoning["id"],
            "completed_blob": completed_reasoning.get("encrypted_content"),
        }

    def test_reasoning_done_preserves_source_id_and_encrypted_content(self):
        """The completed reasoning item is authoritative for its ID/blob pair."""
        events = self._run(self._reasoning_chunks("rs_real", "step 1", "enc_final"))

        assert self._reasoning_projection(events) == {
            "added_id": "rs_real",
            "delta_id": "rs_real",
            "done_id": "rs_real",
            "done_blob": "enc_final",
            "completed_id": "rs_real",
            "completed_blob": "enc_final",
        }

    def test_reasoning_without_encrypted_content_remains_valid(self):
        """A valid no-blob stream stays consistent and gains no fabricated blob."""
        events = self._run(self._reasoning_chunks("rs_plain", "plain", None))
        observed = self._reasoning_projection(events)
        item_ids = {
            observed["added_id"],
            observed["delta_id"],
            observed["done_id"],
            observed["completed_id"],
        }

        assert len(item_ids) == 1
        assert next(iter(item_ids)).startswith("rs_")
        assert observed["done_blob"] is None
        assert observed["completed_blob"] is None

    @staticmethod
    def _multi_reasoning_chunks(
        blocks: list[tuple[str, str, str]],
    ) -> list[dict[str, Any]]:
        """A turn that thinks several times, as it streams between tool calls."""
        final_items: list[dict[str, Any]] = []
        chunks: list[dict[str, Any]] = [
            {
                "type": "response.created",
                "response": {
                    "id": "resp_source",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "in_progress",
                    "output": [],
                },
            }
        ]
        for index, (item_id, text, blob) in enumerate(blocks):
            final_item = {
                "id": item_id,
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": text}],
                "status": "completed",
                "encrypted_content": blob,
            }
            final_items.append(final_item)
            chunks += [
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "summary": [],
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.reasoning_summary_part.added",
                    "item_id": item_id,
                    "output_index": index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                },
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": item_id,
                    "output_index": index,
                    "summary_index": 0,
                    "delta": text,
                },
                {
                    "type": "response.reasoning_summary_text.done",
                    "item_id": item_id,
                    "output_index": index,
                    "summary_index": 0,
                    "text": text,
                },
                {
                    "type": "response.reasoning_summary_part.done",
                    "item_id": item_id,
                    "output_index": index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": text},
                },
                {
                    "type": "response.output_item.done",
                    "output_index": index,
                    "item": final_item,
                },
            ]
        chunks.append(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_source",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "completed",
                    "output": final_items,
                },
            }
        )
        return chunks

    BLOCKS = [
        ("rs_first", "step one", "enc_first"),
        ("rs_second", "step two", "enc_second"),
        ("rs_third", "step three", "enc_third"),
    ]

    def test_each_reasoning_item_keeps_its_own_encrypted_content(self):
        """Every item must be relayed carrying the blob minted against its id.

        Collapsing a multi-item turn into one item pairs the first id with
        the last blob, which upstream rejects on the next turn with
        ``invalid_encrypted_content``.
        """
        events = self._run(self._multi_reasoning_chunks(self.BLOCKS))
        completed = next(
            event for event in events if event["type"] == "response.completed"
        )
        relayed = [
            item
            for item in completed["response"]["output"]
            if item["type"] == "reasoning"
        ]

        assert [(item["id"], item.get("encrypted_content")) for item in relayed] == [
            (item_id, blob) for item_id, _, blob in self.BLOCKS
        ]

    def test_each_reasoning_item_gets_its_own_done_event_and_index(self):
        """Each item needs a distinct output_index and its own done event."""
        events = self._run(self._multi_reasoning_chunks(self.BLOCKS))
        done = [
            event
            for event in events
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        ]

        assert [
            (event["item"]["id"], event["item"].get("encrypted_content"))
            for event in done
        ] == [(item_id, blob) for item_id, _, blob in self.BLOCKS]
        assert len({event["output_index"] for event in done}) == len(self.BLOCKS)

    def test_each_reasoning_item_closes_before_the_next_one_opens(self):
        events = self._run(self._multi_reasoning_chunks(self.BLOCKS))
        added = [
            position
            for position, event in enumerate(events)
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "reasoning"
        ]
        done = [
            position
            for position, event in enumerate(events)
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        ]

        assert len(added) == len(done) == len(self.BLOCKS)
        for previous_done, next_added in zip(done, added[1:]):
            assert previous_done < next_added
        for event_type in (
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
        ):
            matching = [
                event
                for event in events
                if event["type"] == event_type
                and (
                    event_type != "response.output_item.done"
                    or event["item"]["type"] == "reasoning"
                )
            ]
            assert len(matching) == len(self.BLOCKS)

    def test_message_item_closes_reasoning_before_it_opens(self):
        chunks = self._reasoning_chunks("rs_real", "think", "enc_real")[:-1]
        reasoning_item = chunks[-1]["item"]
        message_item = {
            "id": "msg_real",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "answer"}],
        }
        chunks += [
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {**message_item, "status": "in_progress", "content": []},
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_real",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "output_text", "text": ""},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_real",
                "output_index": 1,
                "content_index": 0,
                "delta": "answer",
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": message_item,
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_source",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "completed",
                    "output": [reasoning_item, message_item],
                },
            },
        ]

        events = self._run(chunks)
        message_added = next(
            position
            for position, event in enumerate(events)
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "message"
        )
        reasoning_done = [
            position
            for position, event in enumerate(events)
            if event["type"]
            in {
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
            }
            and event.get("item_id", event.get("item", {}).get("id")) == "rs_real"
        ]

        assert len(reasoning_done) == 3
        assert max(reasoning_done) < message_added

    def test_late_encrypted_content_reaches_completed_without_a_second_done(self):
        chunks = self._multi_reasoning_chunks(self.BLOCKS[:2])
        first_done = chunks.pop(6)
        second_added = next(
            position
            for position, chunk in enumerate(chunks)
            if chunk["type"] == "response.output_item.added"
            and chunk["item"]["id"] == "rs_second"
        )
        chunks.insert(second_added + 1, first_done)

        events = self._run(chunks)
        done = [
            event
            for event in events
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        ]
        completed = next(
            event for event in events if event["type"] == "response.completed"
        )
        relayed = [
            item
            for item in completed["response"]["output"]
            if item["type"] == "reasoning"
        ]

        assert len(done) == 2
        assert [
            (event["item"]["id"], event["item"].get("encrypted_content"))
            for event in done
        ] == [
            ("rs_first", "enc_first"),
            ("rs_second", "enc_second"),
        ]
        assert [event["item"]["summary"][0]["text"] for event in done] == [
            "step one",
            "step two",
        ]
        assert [(item["id"], item.get("encrypted_content")) for item in relayed] == [
            ("rs_first", "enc_first"),
            ("rs_second", "enc_second"),
        ]

    def test_reasoning_interleaved_with_tool_calls_keeps_emission_order(self):
        """Each reasoning item must stay in front of the call it produced.

        Grouping all reasoning items at the head of the output array
        separates them from their tool calls, which upstream rejects when
        the turn is replayed.
        """
        chunks: list[dict[str, Any]] = [
            {
                "type": "response.created",
                "response": {
                    "id": "resp_source",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "in_progress",
                    "output": [],
                },
            }
        ]
        final_items: list[dict[str, Any]] = []
        for pair, (reasoning_id, blob, call_id) in enumerate(
            [("rs_one", "enc_one", "call_one"), ("rs_two", "enc_two", "call_two")]
        ):
            r_index, c_index = pair * 2, pair * 2 + 1
            reasoning_item = {
                "id": reasoning_id,
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "think"}],
                "status": "completed",
                "encrypted_content": blob,
            }
            call_item = {
                "id": f"fc_{call_id}",
                "type": "function_call",
                "call_id": call_id,
                "name": "shell",
                "arguments": "{}",
                "status": "completed",
            }
            final_items += [reasoning_item, call_item]
            chunks += [
                {
                    "type": "response.output_item.added",
                    "output_index": r_index,
                    "item": {
                        "id": reasoning_id,
                        "type": "reasoning",
                        "summary": [],
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": reasoning_id,
                    "output_index": r_index,
                    "summary_index": 0,
                    "delta": "think",
                },
                {
                    "type": "response.output_item.done",
                    "output_index": r_index,
                    "item": reasoning_item,
                },
                {
                    "type": "response.output_item.added",
                    "output_index": c_index,
                    "item": {**call_item, "arguments": "", "status": "in_progress"},
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": f"fc_{call_id}",
                    "output_index": c_index,
                    "delta": "{}",
                },
                {
                    "type": "response.output_item.done",
                    "output_index": c_index,
                    "item": call_item,
                },
            ]
        chunks.append(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_source",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "completed",
                    "output": final_items,
                },
            }
        )

        events = self._run(chunks)
        completed = next(
            event for event in events if event["type"] == "response.completed"
        )
        relayed = [
            (item["type"], item.get("id") or item.get("call_id"))
            for item in completed["response"]["output"]
        ]

        assert relayed == [
            ("reasoning", "rs_one"),
            ("function_call", "fc_call_one"),
            ("reasoning", "rs_two"),
            ("function_call", "fc_call_two"),
        ]


class TestChatReasoningItemSplits:
    def test_reasoning_text_reasoning_opens_and_closes_two_items(self):
        pipeline = ConversionPipeline("open_responses", "chat_completions")
        pipeline.convert_request(
            {
                "model": "gpt-test",
                "stream": True,
                "messages": [{"role": "user", "content": "go"}],
            }
        )
        processor = pipeline.create_stream_processor()
        chunks = []
        for delta, finish_reason in (
            ({"reasoning_content": "first"}, None),
            ({"content": "answer"}, None),
            ({"reasoning_content": "second"}, None),
            ({}, "stop"),
        ):
            chunks.append(
                {
                    "id": "chat_1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-test",
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
            )

        events = [event for chunk in chunks for event in processor.process_chunk(chunk)]
        events.extend(processor.process_chunk(None))
        added = [
            (position, event["item"]["id"])
            for position, event in enumerate(events)
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "reasoning"
        ]
        done = [
            (position, event["item"]["id"])
            for position, event in enumerate(events)
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        ]

        assert len(added) == len(done) == 2
        assert added[0][1] != added[1][1]
        assert [item_id for _, item_id in added] == [item_id for _, item_id in done]
        assert done[0][0] < added[1][0]
        completed = next(
            event for event in events if event["type"] == "response.completed"
        )
        reasoning = [
            item
            for item in completed["response"]["output"]
            if item["type"] == "reasoning"
        ]
        assert [item["summary"][0]["text"] for item in reasoning] == [
            "first",
            "second",
        ]


class TestStreamResponseFromProviderWithContext:
    """Tests for stream_response_from_provider with StreamContext."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def test_response_created_emits_stream_start(self):
        """response.created with context emits StreamStartEvent."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.created",
            "response": {
                "id": "resp_abc123",
                "model": "gpt-4o",
                "created_at": 1700000000,
                "status": "in_progress",
                "output": [],
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "stream_start"
        # IR stores the stem (prefix stripped)
        assert events[0]["response_id"] == "abc123"
        assert events[0]["model"] == "gpt-4o"
        assert events[0]["created"] == 1700000000
        assert ctx.response_id == "abc123"
        assert ctx.model == "gpt-4o"
        assert ctx.is_started is True

    def test_response_created_with_argo_extra_fields(self):
        """response.created with argo-style extra fields doesn't crash."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_049e7fbe",
                "model": "aiops-cels-gpt-4-1-nano",
                "created_at": 1790581278.0,
                "status": "in_progress",
                "output": [],
                "content_filters": None,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "store": False,
                "tool_usage": {
                    "image_gen": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                    "web_search": {"num_requests": 0},
                },
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "stream_start"
        assert ctx.is_started is True

    def test_response_created_without_context_no_events(self):
        """response.created without context produces no events (backward compat)."""
        event = {
            "type": "response.created",
            "response": {
                "id": "resp_abc123",
                "model": "gpt-4o",
            },
        }
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_response_completed_emits_stream_end(self):
        """response.completed with context emits StreamEndEvent after other events."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        event = {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        types = [e["type"] for e in events]
        assert "finish" in types
        assert "usage" in types
        assert "stream_end" in types
        # StreamEndEvent must be last
        assert types[-1] == "stream_end"
        assert ctx.is_ended is True

    def test_response_failed_emits_stream_end(self):
        """response.failed with context emits StreamEndEvent after FinishEvent."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        event = {
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {"message": "Something went wrong"},
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        types = [e["type"] for e in events]
        assert types == ["finish", "stream_end"]
        assert events[0]["finish_reason"]["reason"] == "error"
        assert ctx.is_ended is True

    def test_output_item_added_function_call_registers_tool(self):
        """response.output_item.added (function_call) opens the call's block."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "get_weather",
                "arguments": "",
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert [e["type"] for e in events] == [
            "content_block_start",
            "tool_call_start",
        ]
        assert events[0]["block_type"] == "tool_use"
        assert ctx.block_index_to_tool_call_id == {events[0]["block_index"]: "call_abc"}
        assert events[1]["type"] == "tool_call_start"
        assert ctx.get_tool_name("call_abc") == "get_weather"

    def test_output_item_added_message_emits_no_events(self):
        """response.output_item.added (message) with context produces no IR events.

        The actual content block is signaled by response.content_part.added.
        """
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [],
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 0

    def test_output_item_added_message_without_context_no_events(self):
        """response.output_item.added (message) without context produces no events."""
        event = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [],
            },
        }
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_content_part_added_emits_content_block_start(self):
        """response.content_part.added with context emits ContentBlockStartEvent."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.content_part.added",
            "part": {"type": "output_text", "text": ""},
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "content_block_start"
        assert events[0]["block_type"] == "text"
        assert events[0]["block_index"] == 0

    def test_content_part_added_summary_text(self):
        """response.content_part.added with summary_text maps to thinking block type."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.content_part.added",
            "part": {"type": "summary_text", "text": ""},
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["block_type"] == "thinking"

    def test_content_part_added_without_context_no_events(self):
        """response.content_part.added without context produces no events."""
        event = {
            "type": "response.content_part.added",
            "part": {"type": "output_text", "text": ""},
        }
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_content_part_done_emits_content_block_end(self):
        """response.content_part.done with context emits ContentBlockEndEvent."""
        ctx = OpenResponsesStreamContext()
        ctx.next_block_index()  # set to 0
        event = {
            "type": "response.content_part.done",
            "part": {"type": "output_text", "text": "Hello"},
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "content_block_end"
        assert events[0]["block_index"] == 0

    def test_content_part_done_without_context_no_events(self):
        """response.content_part.done without context produces no events."""
        event = {
            "type": "response.content_part.done",
            "part": {"type": "output_text", "text": "Hello"},
        }
        events = self.converter.stream_response_from_provider(event)
        assert events == []

    def test_output_item_done_message_no_events(self):
        """response.output_item.done (message) with context produces no IR events.

        The actual content block end is signaled by response.content_part.done.
        """
        ctx = OpenResponsesStreamContext()
        ctx.next_block_index()  # set to 0
        event = {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello"}],
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 0

    def test_text_delta_unchanged_with_context(self):
        """Text delta behavior is unchanged when context is provided."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.output_text.delta",
            "delta": "Hello",
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == "Hello"

    def test_response_completed_without_context_no_stream_end(self):
        """response.completed without context does not emit StreamEndEvent."""
        event = {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [],
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        types = [e["type"] for e in events]
        assert "stream_end" not in types
        assert "finish" in types


class TestStreamResponseToProviderWithContext:
    """Tests for stream_response_to_provider with StreamContext."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def test_stream_start_event(self):
        """StreamStartEvent → [response.created, response.in_progress]."""
        ctx = OpenResponsesStreamContext()
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_abc123",
                "model": "gpt-4o",
            },
        )
        result = self.converter.stream_response_to_provider(event, context=ctx)
        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["type"] == "response.created"
        assert result[0]["response"]["id"] == "resp_abc123"
        assert result[0]["response"]["model"] == "gpt-4o"
        assert result[0]["response"]["status"] == "in_progress"
        assert result[0]["response"]["output"] == []
        assert result[1]["type"] == "response.in_progress"
        assert result[1]["response"] is result[0]["response"]
        assert ctx.response_id == "resp_abc123"
        assert ctx.model == "gpt-4o"
        assert ctx.is_started is True

    def test_stream_start_without_context(self):
        """StreamStartEvent without context still produces [created, in_progress]."""
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_abc123",
                "model": "gpt-4o",
            },
        )
        result = self.converter.stream_response_to_provider(event)
        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["type"] == "response.created"
        assert result[0]["response"]["id"] == "resp_abc123"
        assert result[1]["type"] == "response.in_progress"

    def test_stream_end_event(self):
        """StreamEndEvent → empty dict."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        event = cast(StreamEndEvent, {"type": "stream_end"})
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result == {}
        assert ctx.is_ended is True

    def test_stream_end_without_context(self):
        """StreamEndEvent without context → empty dict."""
        event = cast(StreamEndEvent, {"type": "stream_end"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_content_block_start_text(self):
        """ContentBlockStartEvent (text) → response.content_part.added."""
        event = cast(
            ContentBlockStartEvent,
            {
                "type": "content_block_start",
                "block_index": 0,
                "block_type": "text",
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.content_part.added"
        assert result["part"]["type"] == "output_text"
        assert result["part"]["text"] == ""

    def test_content_block_start_non_text(self):
        """ContentBlockStartEvent (non-text) → empty dict."""
        event = cast(
            ContentBlockStartEvent,
            {
                "type": "content_block_start",
                "block_index": 0,
                "block_type": "thinking",
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_content_block_end(self):
        """ContentBlockEndEvent → response.content_part.done."""
        event = cast(
            ContentBlockEndEvent,
            {
                "type": "content_block_end",
                "block_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.content_part.done"
        assert result["part"]["type"] == "output_text"

    def test_usage_with_context_no_duplicate_completed(self):
        """UsageEvent with context stores usage, returns empty dict (no duplicate)."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        event = cast(
            UsageEvent,
            {
                "type": "usage",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result == {}
        assert ctx.pending_usage is not None
        assert ctx.pending_usage["prompt_tokens"] == 10
        assert ctx.pending_usage["completion_tokens"] == 5

    def test_usage_without_context_backward_compat(self):
        """UsageEvent without context produces response.completed (backward compat)."""
        event = cast(
            UsageEvent,
            {
                "type": "usage",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.completed"
        assert result["response"]["usage"]["input_tokens"] == 10

    def test_finish_with_context_defers_response_completed(self):
        """FinishEvent with context defers response.completed to StreamEndEvent."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        ctx.pending_usage = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "stop"}},
        )
        results = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        # FinishEvent should NOT emit response.completed with context
        assert not any(r.get("type") == "response.completed" for r in results)
        # But it should store the response in context for later
        assert ctx.pending_response is not None
        assert ctx.pending_response["usage"]["input_tokens"] == 10

        # StreamEndEvent emits the deferred response.completed
        end_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(StreamEndEvent, {"type": "stream_end"}),
                context=ctx,
            ),
        )
        assert end_result["type"] == "response.completed"
        assert end_result["response"]["status"] == "completed"
        assert end_result["response"]["usage"]["input_tokens"] == 10
        assert end_result["response"]["usage"]["output_tokens"] == 5
        assert end_result["response"]["usage"]["total_tokens"] == 15

    def test_finish_with_context_no_pending_usage(self):
        """FinishEvent with context but no pending usage omits usage field."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "stop"}},
        )
        results = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        # FinishEvent defers response.completed
        assert not any(r.get("type") == "response.completed" for r in results)
        assert ctx.pending_response is not None
        assert "usage" not in ctx.pending_response

        # StreamEndEvent emits without usage
        end_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(StreamEndEvent, {"type": "stream_end"}),
                context=ctx,
            ),
        )
        assert end_result["type"] == "response.completed"
        assert end_result["response"]["status"] == "completed"
        assert "usage" not in end_result["response"]

    def test_finish_without_context_backward_compat(self):
        """FinishEvent without context produces response.completed (backward compat)."""
        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "stop"}},
        )
        results = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(event)
        )
        completed = next(r for r in results if r["type"] == "response.completed")
        assert completed["response"]["status"] == "completed"

    def test_no_duplicate_response_completed_with_context(self):
        """With context, UsageEvent + FinishEvent + StreamEndEvent produce one response.completed."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()

        # First: UsageEvent → stored in context, returns empty
        usage_event = cast(
            UsageEvent,
            {
                "type": "usage",
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
            },
        )
        usage_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(usage_event, context=ctx),
        )
        assert usage_result == {}

        # Second: FinishEvent → deferred, no response.completed yet
        finish_event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "stop"}},
        )
        finish_results = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(finish_event, context=ctx),
        )
        assert not any(r.get("type") == "response.completed" for r in finish_results)
        assert ctx.pending_response is not None
        assert ctx.pending_response["usage"]["input_tokens"] == 20

        # Third: StreamEndEvent → emits deferred response.completed
        end_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(StreamEndEvent, {"type": "stream_end"}),
                context=ctx,
            ),
        )
        assert end_result["type"] == "response.completed"
        assert end_result["response"]["usage"]["input_tokens"] == 20
        assert end_result["response"]["usage"]["output_tokens"] == 10

    def test_full_stream_sequence_with_context(self):
        """Full stream sequence produces correct events with no duplicates."""
        ctx = OpenResponsesStreamContext()

        # 1. StreamStartEvent → [response.created, response.in_progress]
        start_results = self.converter.stream_response_to_provider(
            cast(
                StreamStartEvent,
                {
                    "type": "stream_start",
                    "response_id": "resp_123",
                    "model": "gpt-4o",
                },
            ),
            context=ctx,
        )
        assert isinstance(start_results, list)
        assert len(start_results) == 2
        assert start_results[0]["type"] == "response.created"
        assert start_results[1]["type"] == "response.in_progress"

        # 2. ContentBlockStartEvent — with context, first text block emits
        # both output_item.added and content_part.added as a list.
        block_start_results = self.converter.stream_response_to_provider(
            cast(
                ContentBlockStartEvent,
                {
                    "type": "content_block_start",
                    "block_index": 0,
                    "block_type": "text",
                },
            ),
            context=ctx,
        )
        assert isinstance(block_start_results, list)
        assert len(block_start_results) == 2
        assert block_start_results[0]["type"] == "response.output_item.added"
        assert block_start_results[1]["type"] == "response.content_part.added"

        # 3. TextDeltaEvent — output_item already emitted by ContentBlockStart,
        #    so this should return a single delta (not a list).
        text_results = self.converter.stream_response_to_provider(
            cast(TextDeltaEvent, {"type": "text_delta", "text": "Hello"}),
            context=ctx,
        )
        if isinstance(text_results, list):
            text_delta = next(
                r for r in text_results if r["type"] == "response.output_text.delta"
            )
        else:
            text_delta = text_results
        assert text_delta["type"] == "response.output_text.delta"

        # 4. ContentBlockEndEvent — returns output_text.done + content_part.done
        block_end_results = self.converter.stream_response_to_provider(
            cast(
                ContentBlockEndEvent,
                {"type": "content_block_end", "block_index": 0},
            ),
            context=ctx,
        )
        assert isinstance(block_end_results, list)
        assert len(block_end_results) == 2
        assert block_end_results[0]["type"] == "response.output_text.done"
        assert block_end_results[1]["type"] == "response.content_part.done"

        # 5. UsageEvent → stored, no output
        usage_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(
                    UsageEvent,
                    {
                        "type": "usage",
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        },
                    },
                ),
                context=ctx,
            ),
        )
        assert usage_result == {}

        # 6. FinishEvent → deferred, no response.completed yet
        finish_results = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(
                cast(
                    FinishEvent,
                    {"type": "finish", "finish_reason": {"reason": "stop"}},
                ),
                context=ctx,
            ),
        )
        assert not any(r.get("type") == "response.completed" for r in finish_results)
        assert ctx.pending_response is not None

        # 7. StreamEndEvent → emits deferred response.completed
        end_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(StreamEndEvent, {"type": "stream_end"}),
                context=ctx,
            ),
        )
        assert end_result["type"] == "response.completed"
        assert end_result["response"]["usage"]["input_tokens"] == 10

        # Verify: only ONE response.completed was produced in the entire sequence
        all_results: list[Any] = [
            *start_results,
            usage_result,
            end_result,
        ]
        # Flatten list results
        if isinstance(block_start_results, list):
            all_results.extend(block_start_results)
        else:
            all_results.append(block_start_results)
        if isinstance(block_end_results, list):
            all_results.extend(block_end_results)
        else:
            all_results.append(block_end_results)
        if isinstance(text_results, list):
            all_results.extend(text_results)
        else:
            all_results.append(text_results)
        all_results.extend(finish_results)
        completed_count = sum(
            1
            for r in all_results
            if isinstance(r, dict) and r.get("type") == "response.completed"
        )
        assert completed_count == 1

    def test_cross_chunk_usage_after_finish(self):
        """UsageEvent arriving after FinishEvent (OpenAI Chat pattern) is merged."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()

        # 1. FinishEvent arrives first (no pending_usage yet)
        finish_event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "stop"}},
        )
        finish_results = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(finish_event, context=ctx),
        )
        assert not any(r.get("type") == "response.completed" for r in finish_results)
        assert ctx.pending_response is not None
        assert "usage" not in ctx.pending_response

        # 2. UsageEvent arrives in a separate chunk
        usage_event = cast(
            UsageEvent,
            {
                "type": "usage",
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 25,
                    "total_tokens": 75,
                },
            },
        )
        usage_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(usage_event, context=ctx),
        )
        assert usage_result == {}

        # 3. StreamEndEvent merges the late usage into deferred response
        end_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(StreamEndEvent, {"type": "stream_end"}),
                context=ctx,
            ),
        )
        assert end_result["type"] == "response.completed"
        assert end_result["response"]["usage"]["input_tokens"] == 50
        assert end_result["response"]["usage"]["output_tokens"] == 25
        assert end_result["response"]["usage"]["total_tokens"] == 75


class TestCustomToolCallStreaming:
    """Tests for custom_tool_call streaming events."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    # --- From provider ---

    def test_custom_tool_call_output_item_added(self):
        """response.output_item.added with custom_tool_call produces ToolCallStartEvent."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "ctc_001",
                "type": "custom_tool_call",
                "call_id": "call_custom_1",
                "name": "my_tool",
                "input": "",
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert [e["type"] for e in events] == [
            "content_block_start",
            "tool_call_start",
        ]
        assert events[0]["block_type"] == "tool_use"
        start = events[1]
        assert start["type"] == "tool_call_start"
        assert start["tool_call_id"] == "call_custom_1"
        assert start["tool_name"] == "my_tool"
        assert start["tool_type"] == "custom"
        assert start["tool_call_index"] == 0
        # Context should register the custom tool type
        assert ctx.get_tool_name("call_custom_1") == "my_tool"
        assert ctx.get_tool_type("call_custom_1") == "custom"
        assert ctx.get_tool_call_item_id("call_custom_1") == "ctc_001"

    def test_custom_tool_call_input_delta(self):
        """response.custom_tool_call_input.delta produces ToolCallDeltaEvent."""
        ctx = OpenResponsesStreamContext()
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        event = {
            "type": "response.custom_tool_call_input.delta",
            "call_id": "call_custom_1",
            "delta": "hello ",
            "output_index": 0,
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "tool_call_delta"
        assert events[0]["tool_call_id"] == "call_custom_1"
        assert events[0]["arguments_delta"] == "hello "
        assert ctx.get_tool_call_args("call_custom_1") == "hello "

    def test_custom_tool_call_input_done_after_deltas_emits_residual(self):
        """Residual not covered by deltas is emitted as a ToolCallDeltaEvent.

        Same pattern as function_call_arguments.done (#800).  See #803.
        """
        ctx = OpenResponsesStreamContext()
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        ctx.append_tool_call_args("call_custom_1", "hello ")
        event = {
            "type": "response.custom_tool_call_input.done",
            "call_id": "call_custom_1",
            "input": "hello world",
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        deltas = [e for e in events if e["type"] == "tool_call_delta"]
        assert len(deltas) == 1
        assert deltas[0]["arguments_delta"] == "world"
        assert ctx.get_tool_call_args("call_custom_1") == "hello world"

    def test_custom_tool_call_input_done_after_full_deltas_emits_nothing(self):
        """When deltas already delivered the full input, .done stays silent."""
        ctx = OpenResponsesStreamContext()
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        ctx.append_tool_call_args("call_custom_1", "hello world")
        event = {
            "type": "response.custom_tool_call_input.done",
            "call_id": "call_custom_1",
            "input": "hello world",
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert [e for e in events if e["type"] == "tool_call_delta"] == []
        assert ctx.get_tool_call_args("call_custom_1") == "hello world"

    def test_custom_tool_call_input_done_without_deltas_emits_delta(self):
        """A .done carrying the whole input with no preceding deltas must emit.

        Mirrors test_function_call_args_done_without_deltas_emits_delta.
        Some upstreams (e.g. ARGO cached turns) send .done-only with no
        preceding .delta for custom tool calls.  See #803.
        """
        ctx = OpenResponsesStreamContext()
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        event = {
            "type": "response.custom_tool_call_input.done",
            "call_id": "call_custom_1",
            "input": "the full input text",
            "output_index": 0,
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        deltas = [e for e in events if e["type"] == "tool_call_delta"]
        assert len(deltas) == 1
        assert deltas[0]["arguments_delta"] == "the full input text"
        assert deltas[0]["tool_call_index"] == 0
        assert ctx.get_tool_call_args("call_custom_1") == "the full input text"

    def test_custom_tool_call_output_item_done(self):
        """response.output_item.done with custom_tool_call stores input in context."""
        ctx = OpenResponsesStreamContext()
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        event = {
            "type": "response.output_item.done",
            "item": {
                "type": "custom_tool_call",
                "call_id": "call_custom_1",
                "name": "my_tool",
                "input": "final input text",
            },
        }
        self.converter.stream_response_from_provider(event, context=ctx)
        assert ctx.get_tool_call_args("call_custom_1") == "final input text"

    # --- To provider ---

    def test_tool_call_start_custom_to_p(self):
        """ToolCallStartEvent with tool_type='custom' → custom_tool_call item."""
        ctx = OpenResponsesStreamContext()
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_custom_1",
                "tool_name": "my_tool",
                "tool_type": "custom",
                "tool_call_index": 0,
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["type"] == "response.output_item.added"
        assert result["item"]["type"] == "custom_tool_call"
        assert result["item"]["call_id"] == "call_custom_1"
        assert result["item"]["name"] == "my_tool"
        assert result["item"]["input"] == ""
        assert result["item"]["status"] == "in_progress"
        # Context should have registered the custom type
        assert ctx.get_tool_type("call_custom_1") == "custom"

    @pytest.mark.parametrize(
        ("tool_type", "item_type"),
        [("function", "function_call"), ("custom", "custom_tool_call")],
    )
    def test_tool_call_start_group_reaches_the_wire(self, tool_type, item_type):
        """An IR ``tool_group`` is written back as the Responses ``namespace``."""
        ctx = OpenResponsesStreamContext()
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_1",
                "tool_name": "wait",
                "tool_type": tool_type,
                "tool_group": "agents",
                "tool_call_index": 0,
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["item"]["type"] == item_type
        assert result["item"]["namespace"] == "agents"

    def test_tool_call_start_legacy_metadata_group_reaches_the_wire(self):
        """A call carrying only the old metadata spelling still emits it."""
        ctx = OpenResponsesStreamContext()
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_1",
                "tool_name": "wait",
                "tool_type": "function",
                "provider_metadata": {"namespace": "agents"},
                "tool_call_index": 0,
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["item"]["namespace"] == "agents"

    def test_tool_call_delta_custom_to_p(self):
        """ToolCallDeltaEvent for custom tool → custom_tool_call_input.delta."""
        ctx = OpenResponsesStreamContext()
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        ctx.register_tool_call_item("call_custom_1", "call_custom_1")
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_custom_1",
                "arguments_delta": "hello ",
                "tool_call_index": 0,
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["type"] == "response.custom_tool_call_input.delta"
        assert result["delta"] == "hello "

    def test_tool_call_delta_function_to_p(self):
        """ToolCallDeltaEvent for function tool → function_call_arguments.delta."""
        ctx = OpenResponsesStreamContext()
        ctx.register_tool_call("call_fn_1", "get_weather", "function")
        ctx.register_tool_call_item("call_fn_1", "call_fn_1")
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_fn_1",
                "arguments_delta": '{"city":',
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["type"] == "response.function_call_arguments.delta"

    def test_finish_with_custom_tool_call(self):
        """FinishEvent emits custom_tool_call done events and output items."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        ctx.register_tool_call_item("call_custom_1", "ctc_001")
        ctx.set_tool_call_args("call_custom_1", "hello world")

        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "tool_calls"}},
        )
        results = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event, context=ctx),
        )

        # Should have custom_tool_call_input.done and output_item.done
        done_events = [
            r
            for r in results
            if r.get("type") == "response.custom_tool_call_input.done"
        ]
        assert len(done_events) == 1
        assert done_events[0]["input"] == "hello world"
        assert done_events[0]["item_id"] == "ctc_001"

        item_done_events = [
            r for r in results if r.get("type") == "response.output_item.done"
        ]
        assert len(item_done_events) == 1
        assert item_done_events[0]["item"]["type"] == "custom_tool_call"
        assert item_done_events[0]["item"]["input"] == "hello world"
        assert item_done_events[0]["item"]["name"] == "my_tool"
        assert item_done_events[0]["item"]["status"] == "completed"

        # Deferred response should have custom_tool_call output
        assert ctx.pending_response is not None
        output = ctx.pending_response["output"]
        assert len(output) == 1
        assert output[0]["type"] == "custom_tool_call"
        assert output[0]["input"] == "hello world"

    def test_finish_with_mixed_tool_calls(self):
        """FinishEvent with both function and custom tool calls emits correct types."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        ctx.register_tool_call("call_fn_1", "get_weather", "function")
        ctx.register_tool_call_item("call_fn_1", "fc_001")
        ctx.set_tool_call_args("call_fn_1", '{"city": "NYC"}')
        ctx.register_tool_call("call_custom_1", "my_tool", "custom")
        ctx.register_tool_call_item("call_custom_1", "ctc_001")
        ctx.set_tool_call_args("call_custom_1", "do something")

        event = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "tool_calls"}},
        )
        results = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event, context=ctx),
        )

        # Function call done events
        fn_done = [
            r
            for r in results
            if r.get("type") == "response.function_call_arguments.done"
        ]
        assert len(fn_done) == 1
        assert fn_done[0]["arguments"] == '{"city": "NYC"}'

        # Custom tool call done events
        custom_done = [
            r
            for r in results
            if r.get("type") == "response.custom_tool_call_input.done"
        ]
        assert len(custom_done) == 1
        assert custom_done[0]["input"] == "do something"

        # Output items
        item_done = [r for r in results if r.get("type") == "response.output_item.done"]
        assert len(item_done) == 2
        assert item_done[0]["item"]["type"] == "function_call"
        assert item_done[1]["item"]["type"] == "custom_tool_call"

    # --- Round-trip ---

    def test_custom_tool_call_stream_round_trip(self):
        """Custom tool call round-trips through streaming: provider → IR → provider."""
        ctx_from = OpenResponsesStreamContext()
        ctx_to = OpenResponsesStreamContext()

        # 1. output_item.added
        added_event = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "ctc_001",
                "type": "custom_tool_call",
                "call_id": "call_custom_1",
                "name": "my_tool",
                "input": "",
            },
        }
        ir_events = cast(
            list[Any],
            self.converter.stream_response_from_provider(added_event, context=ctx_from),
        )
        assert [e["type"] for e in ir_events] == [
            "content_block_start",
            "tool_call_start",
        ]
        restored = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(ir_events[1], context=ctx_to),
        )
        assert restored["item"]["type"] == "custom_tool_call"
        assert restored["item"]["name"] == "my_tool"
        assert restored["item"]["input"] == ""

        # 2. custom_tool_call_input.delta
        delta_event = {
            "type": "response.custom_tool_call_input.delta",
            "call_id": "call_custom_1",
            "delta": "search query",
            "output_index": 0,
        }
        ir_events = cast(
            list[Any],
            self.converter.stream_response_from_provider(delta_event, context=ctx_from),
        )
        assert len(ir_events) == 1
        restored = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(ir_events[0], context=ctx_to),
        )
        assert restored["type"] == "response.custom_tool_call_input.delta"
        assert restored["delta"] == "search query"


class TestFunctionCallItemIdPreservation:
    """Tests for preserving Responses function_call item id (fc_ prefix)
    through streaming round-trip, distinct from call_id (call_ prefix).

    Covers issue #401.
    """

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    # --- from_p: ToolCallStartEvent carries responses_item_id ---

    def test_from_p_carries_item_id_in_provider_metadata(self):
        """output_item.added with distinct id/call_id stores responses_item_id."""
        chunk = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_abc123",
                "call_id": "call_xyz789",
                "name": "get_weather",
                "arguments": "",
                "status": "in_progress",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        event = events[0]
        assert event["type"] == "tool_call_start"
        assert event["tool_call_id"] == "call_xyz789"
        pm = event.get("provider_metadata", {})
        assert pm.get("responses_item_id") == "fc_abc123"

    def test_from_p_no_metadata_when_ids_equal(self):
        """output_item.added where id == call_id does not set provider_metadata."""
        chunk = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "call_abc",
                "call_id": "call_abc",
                "name": "search",
                "arguments": "",
                "status": "in_progress",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert "provider_metadata" not in events[0]

    def test_from_p_no_metadata_when_id_empty(self):
        """output_item.added with empty id does not set provider_metadata."""
        chunk = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "",
                "call_id": "call_abc",
                "name": "search",
                "arguments": "",
                "status": "in_progress",
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert "provider_metadata" not in events[0]

    # --- to_p: restores fc_ item id from provider_metadata ---

    def test_to_p_restores_fc_item_id(self):
        """ToolCallStartEvent with provider_metadata restores fc_ item id."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_001"
        ctx.model = "gpt-4"
        ctx.mark_started()

        event = ToolCallStartEvent(
            type="tool_call_start",
            tool_call_id="call_xyz789",
            tool_name="get_weather",
            provider_metadata={"responses_item_id": "fc_abc123"},
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["item"]["id"] == "fc_abc123"
        assert result["item"]["call_id"] == "call_xyz789"

    def test_to_p_fallback_without_metadata(self):
        """ToolCallStartEvent without provider_metadata uses call_id as id."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_001"
        ctx.model = "gpt-4"
        ctx.mark_started()

        event = ToolCallStartEvent(
            type="tool_call_start",
            tool_call_id="call_xyz789",
            tool_name="get_weather",
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["item"]["id"] == "call_xyz789"
        assert result["item"]["call_id"] == "call_xyz789"

    # --- Full round-trip ---

    def test_round_trip_preserves_fc_item_id(self):
        """Full streaming round-trip preserves distinct fc_ item id."""
        ctx_from = OpenResponsesStreamContext()
        ctx_to = OpenResponsesStreamContext()
        ctx_to.response_id = "resp_001"
        ctx_to.model = "gpt-4"
        ctx_to.mark_started()

        added_chunk = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_abc123",
                "call_id": "call_xyz789",
                "name": "get_weather",
                "arguments": "",
                "status": "in_progress",
            },
        }
        ir_events = cast(
            list[Any],
            self.converter.stream_response_from_provider(added_chunk, context=ctx_from),
        )
        tool_start = next(e for e in ir_events if e["type"] == "tool_call_start")
        restored = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(tool_start, context=ctx_to),
        )
        assert restored["item"]["id"] == "fc_abc123"
        assert restored["item"]["call_id"] == "call_xyz789"

    def test_done_and_completed_use_fc_item_id(self):
        """Done and completed events use the fc_ item id from start event."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_001"
        ctx.model = "gpt-4"
        ctx.mark_started()

        # Register tool call with distinct ids via start event
        start_event = ToolCallStartEvent(
            type="tool_call_start",
            tool_call_id="call_xyz789",
            tool_name="get_weather",
            provider_metadata={"responses_item_id": "fc_abc123"},
        )
        self.converter.stream_response_to_provider(start_event, context=ctx)

        # Delta should use fc_ item_id
        delta_event = ToolCallDeltaEvent(
            type="tool_call_delta",
            tool_call_id="call_xyz789",
            arguments_delta='{"city": "London"}',
        )
        delta_result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(delta_event, context=ctx),
        )
        assert delta_result["item_id"] == "fc_abc123"

        # Finish triggers done events
        finish_event = FinishEvent(
            type="finish",
            finish_reason={"reason": "tool_calls"},
        )
        results = self.converter.stream_response_to_provider(finish_event, context=ctx)
        result_list = results if isinstance(results, list) else [results]

        # output_item.done should have fc_ id
        done_events = [
            e
            for e in result_list
            if isinstance(e, dict) and e.get("type") == "response.output_item.done"
        ]
        assert len(done_events) == 1
        assert done_events[0]["item"]["id"] == "fc_abc123"
        assert done_events[0]["item"]["call_id"] == "call_xyz789"

        # response.completed output should have fc_ id
        assert ctx.pending_response is not None
        output = ctx.pending_response.get("output", [])
        fc_items = [o for o in output if o.get("type") == "function_call"]
        assert len(fc_items) == 1
        assert fc_items[0]["id"] == "fc_abc123"
        assert fc_items[0]["call_id"] == "call_xyz789"


class TestUnifiedOutputIndex:
    """Tests for unified output_index management (#418)."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def _run_stream(self, ir_events):
        """Run a sequence of IR events through the converter and collect output."""
        ctx = StreamContext()
        ctx.response_id = "resp_test"
        ctx.model = "test-model"
        results = []
        for ev in ir_events:
            out = self.converter.stream_response_to_provider(ev, context=ctx)
            if isinstance(out, list):
                results.extend(out)
            elif isinstance(out, dict) and out:
                results.append(out)
        return results

    def _get_output_indices(self, events):
        """Extract (type, output_index) from output_item.added events."""
        return [
            (ev["item"]["type"], ev["output_index"])
            for ev in events
            if ev.get("type") == "response.output_item.added"
        ]

    def test_message_only(self):
        """[message] → output_index [0]."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "text_delta", "text": "hi"},
            ]
        )
        indices = self._get_output_indices(events)
        assert indices == [("message", 0)]

    def test_reasoning_then_message(self):
        """[reasoning, message] → output_index [0, 1]."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "think"},
                {"type": "text_delta", "text": "hi"},
            ]
        )
        indices = self._get_output_indices(events)
        assert indices == [("reasoning", 0), ("message", 1)]

    def test_reasoning_then_tool_call(self):
        """[reasoning, fc] → output_index [0, 1]."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "think"},
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_1",
                    "tool_name": "search",
                    "tool_call_index": 0,
                },
            ]
        )
        indices = self._get_output_indices(events)
        assert indices == [("reasoning", 0), ("function_call", 1)]

    def test_reasoning_then_parallel_tools(self):
        """[reasoning, fc, fc, fc] → output_index [0, 1, 2, 3]."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "think"},
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_1",
                    "tool_name": "fn1",
                    "tool_call_index": 0,
                },
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_2",
                    "tool_name": "fn2",
                    "tool_call_index": 1,
                },
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_3",
                    "tool_name": "fn3",
                    "tool_call_index": 2,
                },
            ]
        )
        indices = self._get_output_indices(events)
        assert indices == [
            ("reasoning", 0),
            ("function_call", 1),
            ("function_call", 2),
            ("function_call", 3),
        ]

    def test_reasoning_message_then_tools(self):
        """[reasoning, message, fc, fc] → output_index [0, 1, 2, 3]."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "think"},
                {"type": "text_delta", "text": "hi"},
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_1",
                    "tool_name": "fn1",
                    "tool_call_index": 0,
                },
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_2",
                    "tool_name": "fn2",
                    "tool_call_index": 1,
                },
            ]
        )
        indices = self._get_output_indices(events)
        assert indices == [
            ("reasoning", 0),
            ("message", 1),
            ("function_call", 2),
            ("function_call", 3),
        ]

    def test_no_reasoning_backward_compat(self):
        """[message, fc, fc] → output_index [0, 1, 2] (no reasoning)."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "text_delta", "text": "hi"},
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_1",
                    "tool_name": "fn1",
                    "tool_call_index": 0,
                },
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_2",
                    "tool_name": "fn2",
                    "tool_call_index": 1,
                },
            ]
        )
        indices = self._get_output_indices(events)
        assert indices == [
            ("message", 0),
            ("function_call", 1),
            ("function_call", 2),
        ]

    def test_tools_only_no_message(self):
        """[fc, fc] → output_index [0, 1]."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_1",
                    "tool_name": "fn1",
                    "tool_call_index": 0,
                },
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_2",
                    "tool_name": "fn2",
                    "tool_call_index": 1,
                },
            ]
        )
        indices = self._get_output_indices(events)
        assert indices == [
            ("function_call", 0),
            ("function_call", 1),
        ]


class TestReasoningStreamingLifecycle:
    """Tests for reasoning streaming lifecycle events (#408)."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def _run_stream(self, ir_events):
        ctx = StreamContext()
        ctx.response_id = "resp_test"
        ctx.model = "test-model"
        results = []
        for ev in ir_events:
            out = self.converter.stream_response_to_provider(ev, context=ctx)
            if isinstance(out, list):
                results.extend(out)
            elif isinstance(out, dict) and out:
                results.append(out)
        return results

    def test_reasoning_delta_has_lifecycle_preamble(self):
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "step 1"},
            ]
        )
        types = [e.get("type") for e in events]
        assert "response.output_item.added" in types
        assert "response.reasoning_summary_part.added" in types
        assert "response.reasoning_summary_text.delta" in types

    def test_reasoning_item_added_has_id_and_status(self):
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "step 1"},
            ]
        )
        added = [e for e in events if e.get("type") == "response.output_item.added"]
        assert len(added) == 1
        item = added[0]["item"]
        assert item["type"] == "reasoning"
        assert item["id"].startswith("rs_")
        assert item["status"] == "in_progress"

    def test_reasoning_delta_has_required_fields(self):
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "step 1"},
            ]
        )
        deltas = [
            e
            for e in events
            if e.get("type") == "response.reasoning_summary_text.delta"
        ]
        assert len(deltas) == 1
        d = deltas[0]
        assert "item_id" in d
        assert d["item_id"].startswith("rs_")
        assert "output_index" in d
        assert d["summary_index"] == 0
        assert d["delta"] == "step 1"

    def test_function_call_closes_reasoning_before_it_opens(self):
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "step 1"},
                {
                    "type": "tool_call_start",
                    "tool_call_id": "call_1",
                    "tool_name": "shell",
                },
                {"type": "finish", "finish_reason": {"reason": "tool_calls"}},
            ]
        )
        call_added = next(
            position
            for position, event in enumerate(events)
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "function_call"
        )
        reasoning_done = [
            position
            for position, event in enumerate(events)
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        ]

        assert len(reasoning_done) == 1
        assert reasoning_done[0] < call_added

    def test_reasoning_done_events_at_finish(self):
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "step 1"},
                {"type": "text_delta", "text": "result"},
                {
                    "type": "finish",
                    "finish_reason": {"reason": "stop"},
                },
            ]
        )
        types = [e.get("type") for e in events]
        assert "response.reasoning_summary_text.done" in types
        assert "response.reasoning_summary_part.done" in types
        # output_item.done should appear for both reasoning and message
        done_events = [
            e for e in events if e.get("type") == "response.output_item.done"
        ]
        done_types = [e["item"]["type"] for e in done_events]
        assert "reasoning" in done_types
        assert "message" in done_types

    def test_reasoning_in_response_completed_output(self):
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "thinking"},
                {"type": "text_delta", "text": "answer"},
                {
                    "type": "finish",
                    "finish_reason": {"reason": "stop"},
                },
                {"type": "stream_end"},
            ]
        )
        completed = [e for e in events if e.get("type") == "response.completed"]
        assert len(completed) == 1
        output = completed[0]["response"]["output"]
        output_types = [item["type"] for item in output]
        assert "reasoning" in output_types
        assert "message" in output_types

    def test_second_reasoning_delta_no_duplicate_preamble(self):
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "step 1"},
                {"type": "reasoning_delta", "reasoning": "step 2"},
            ]
        )
        added = [e for e in events if e.get("type") == "response.output_item.added"]
        assert len(added) == 1
        deltas = [
            e
            for e in events
            if e.get("type") == "response.reasoning_summary_text.delta"
        ]
        assert len(deltas) == 2
        assert deltas[0]["item_id"] == deltas[1]["item_id"]

    def test_reasoning_without_responses_provenance_uses_generated_id(self):
        """Cross-format reasoning uses one generated ID for its full lifecycle."""
        events = self._run_stream(
            [
                {"type": "stream_start", "response_id": "resp_1", "model": "m"},
                {"type": "reasoning_delta", "reasoning": "step 1"},
                {"type": "finish", "finish_reason": {"reason": "stop"}},
                {"type": "stream_end"},
            ]
        )
        added = next(
            event
            for event in events
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "reasoning"
        )
        delta = next(
            event
            for event in events
            if event["type"] == "response.reasoning_summary_text.delta"
        )
        done = next(
            event
            for event in events
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        )
        completed = next(
            event for event in events if event["type"] == "response.completed"
        )
        completed_reasoning = next(
            item
            for item in completed["response"]["output"]
            if item["type"] == "reasoning"
        )
        item_ids = {
            added["item"]["id"],
            delta["item_id"],
            done["item"]["id"],
            completed_reasoning["id"],
        }

        assert len(item_ids) == 1
        assert next(iter(item_ids)).startswith("rs_")


class TestStreamingResponseIdPrefix:
    """Tests for response ID prefix handling in streaming path."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def test_from_provider_strips_prefix_in_stream_start(self):
        """stream_response_from_provider strips resp_ prefix."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.created",
            "response": {
                "id": "resp_stream_test_123",
                "model": "gpt-4o",
                "created_at": 1700000000,
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert events[0]["response_id"] == "stream_test_123"
        assert ctx.response_id == "stream_test_123"

    def test_to_provider_adds_prefix_in_response_created(self):
        """stream_response_to_provider adds resp_ prefix."""
        ctx = OpenResponsesStreamContext()
        ir_event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "abc123",
            "model": "gpt-4o",
            "created": 1700000000,
        }
        result = self.converter.stream_response_to_provider(ir_event, context=ctx)
        assert isinstance(result, list)
        assert result[0]["type"] == "response.created"
        assert result[0]["response"]["id"] == "resp_abc123"
        assert result[1]["type"] == "response.in_progress"
        # Context stores the stem (without prefix)
        assert ctx.response_id == "abc123"

    def test_finish_response_has_prefixed_id(self):
        """response.completed event includes prefixed response ID."""
        ctx = OpenResponsesStreamContext()
        # Simulate stream start
        start_event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "finish_test",
            "model": "gpt-4o",
            "created": 1700000000,
        }
        self.converter.stream_response_to_provider(start_event, context=ctx)

        # Send a text delta so there's content
        delta_event: TextDeltaEvent = {"type": "text_delta", "text": "Hello"}
        self.converter.stream_response_to_provider(delta_event, context=ctx)

        # Finish
        finish_event: FinishEvent = {
            "type": "finish",
            "finish_reason": {"reason": "stop"},
        }
        self.converter.stream_response_to_provider(finish_event, context=ctx)

        # stream_end triggers the deferred response.completed
        end_event: StreamEndEvent = {"type": "stream_end"}
        end_result = self.converter.stream_response_to_provider(end_event, context=ctx)
        # Find response.completed event
        completed = None
        for r in [end_result] if isinstance(end_result, dict) else end_result:
            if isinstance(r, dict) and r.get("type") == "response.completed":
                completed = r
                break
        assert completed is not None
        assert completed["response"]["id"] == "resp_finish_test"

    def test_finish_response_has_completed_at(self):
        """response.completed event includes completed_at timestamp."""
        ctx = OpenResponsesStreamContext()
        start_event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "ts_test",
            "model": "gpt-4o",
            "created": 1700000000,
        }
        self.converter.stream_response_to_provider(start_event, context=ctx)
        delta_event: TextDeltaEvent = {"type": "text_delta", "text": "Hi"}
        self.converter.stream_response_to_provider(delta_event, context=ctx)
        finish_event: FinishEvent = {
            "type": "finish",
            "finish_reason": {"reason": "stop"},
        }
        self.converter.stream_response_to_provider(finish_event, context=ctx)

        # stream_end triggers the deferred response.completed
        end_event: StreamEndEvent = {"type": "stream_end"}
        end_result = self.converter.stream_response_to_provider(end_event, context=ctx)
        completed = None
        for r in [end_result] if isinstance(end_result, dict) else end_result:
            if isinstance(r, dict) and r.get("type") == "response.completed":
                completed = r
                break
        assert completed is not None
        assert "completed_at" in completed["response"]
        assert isinstance(completed["response"]["completed_at"], int)
        assert completed["response"]["completed_at"] > 0


class TestStreamingPrefixFromContext:
    """Tests for reading response_id_prefix from StreamContext options."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def test_from_provider_uses_context_prefix(self):
        """stream_response_from_provider strips prefix from context."""
        ctx = OpenResponsesStreamContext()
        ctx.options["response_id_prefix"] = "custom_"
        event = {
            "type": "response.created",
            "response": {
                "id": "custom_stream_abc",
                "model": "gpt-4o",
                "created_at": 1700000000,
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert events[0]["response_id"] == "stream_abc"
        assert ctx.response_id == "stream_abc"

    def test_to_provider_uses_context_prefix(self):
        """stream_response_to_provider adds prefix from context."""
        ctx = OpenResponsesStreamContext()
        ctx.options["response_id_prefix"] = "custom_"
        ir_event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "abc123",
            "model": "gpt-4o",
            "created": 1700000000,
        }
        result = self.converter.stream_response_to_provider(ir_event, context=ctx)
        assert isinstance(result, list)
        assert result[0]["response"]["id"] == "custom_abc123"

    def test_finish_uses_context_prefix(self):
        """Finish response uses prefix from context."""
        ctx = OpenResponsesStreamContext()
        ctx.options["response_id_prefix"] = "custom_"
        start_event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "ctx_test",
            "model": "gpt-4o",
            "created": 1700000000,
        }
        self.converter.stream_response_to_provider(start_event, context=ctx)
        delta_event: TextDeltaEvent = {"type": "text_delta", "text": "Hi"}
        self.converter.stream_response_to_provider(delta_event, context=ctx)
        finish_event: FinishEvent = {
            "type": "finish",
            "finish_reason": {"reason": "stop"},
        }
        self.converter.stream_response_to_provider(finish_event, context=ctx)
        end_event: StreamEndEvent = {"type": "stream_end"}
        end_result = self.converter.stream_response_to_provider(end_event, context=ctx)
        completed = None
        for r in [end_result] if isinstance(end_result, dict) else end_result:
            if isinstance(r, dict) and r.get("type") == "response.completed":
                completed = r
                break
        assert completed is not None
        assert completed["response"]["id"] == "custom_ctx_test"


class TestStreamingMessagePhase:
    """Tests for message phase in streaming (#440)."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    def _run_stream(self, ir_events):
        ctx = StreamContext()
        ctx.response_id = "resp_test"
        ctx.model = "test-model"
        results = []
        for ev in ir_events:
            out = self.converter.stream_response_to_provider(ev, context=ctx)
            if isinstance(out, list):
                results.extend(out)
            elif isinstance(out, dict) and out:
                results.append(out)
        return results, ctx

    def test_p_to_ir_tags_the_block_with_its_message_item(self):
        """The block that follows a message item carries that item's id/phase."""
        ctx = OpenResponsesStreamContext()
        ctx.mark_started()
        added = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "phase": "commentary",
                "status": "in_progress",
                "content": [],
            },
        }
        self.converter.stream_response_from_provider(added, context=ctx)
        events = self.converter.stream_response_from_provider(
            {
                "type": "response.content_part.added",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": ""},
            },
            context=ctx,
        )
        assert events[0]["type"] == "content_block_start"
        assert events[0]["provider_metadata"] == {
            "responses_item_id": "msg_1",
            "responses_phase": "commentary",
        }

    def test_ir_to_p_emits_phase_from_the_block(self):
        """A tagged block opens an item carrying that phase."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_test"
        result = self.converter.stream_response_to_provider(
            cast(
                ContentBlockStartEvent,
                {
                    "type": "content_block_start",
                    "block_index": 0,
                    "block_type": "text",
                    "provider_metadata": {
                        "responses_item_id": "msg_1",
                        "responses_phase": "final_answer",
                    },
                },
            ),
            context=ctx,
        )
        assert isinstance(result, list)
        assert result[0]["type"] == "response.output_item.added"
        assert result[0]["item"]["phase"] == "final_answer"

    def test_streaming_same_format_phase_round_trip(self):
        """Responses streaming → IR → Responses streaming preserves phase."""
        from_ctx = OpenResponsesStreamContext()
        from_ctx.mark_started()
        from_ctx.response_id = "resp_test"
        to_ctx = OpenResponsesStreamContext()
        to_ctx.response_id = "resp_test"

        upstream = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "phase": "commentary",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": ""},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "Let me check.",
            },
        ]

        added: list[dict[str, Any]] = []
        for chunk in upstream:
            for ir_event in self.converter.stream_response_from_provider(
                chunk, context=from_ctx
            ):
                out = self.converter.stream_response_to_provider(
                    ir_event, context=to_ctx
                )
                for emitted in out if isinstance(out, list) else [out]:
                    if emitted.get("type") == "response.output_item.added":
                        added.append(emitted)

        assert len(added) == 1
        assert added[0]["item"].get("phase") == "commentary"


class TestStreamingRefusal:
    """Tests for streaming refusal events (response.refusal.delta / .done)."""

    def setup_method(self):
        self.converter = OpenAIResponsesConverter()

    # --- p→ir ---

    def test_refusal_delta_from_provider(self):
        """response.refusal.delta produces RefusalDeltaEvent."""
        event = {
            "type": "response.refusal.delta",
            "delta": "I cannot help",
            "output_index": 0,
            "content_index": 0,
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "refusal_delta"
        assert events[0]["refusal"] == "I cannot help"

    @pytest.mark.parametrize("prefix", ["", "Not", "Not allowed"])
    def test_done_emits_only_missing_refusal(self, prefix):
        ctx = self.converter.create_stream_context()
        part = {"output_index": 0, "content_index": 0, "item_id": "msg_1"}
        chunks = []
        if prefix:
            chunks.append(dict(part, type="response.refusal.delta", delta=prefix))
        chunks.append(dict(part, type="response.refusal.done", refusal="Not allowed"))
        events = [
            event
            for chunk in chunks
            for event in self.converter.stream_response_from_provider(
                chunk, context=ctx
            )
        ]
        assert (
            "".join(e["refusal"] for e in events if e["type"] == "refusal_delta")
            == "Not allowed"
        )

    @pytest.mark.parametrize(
        "profile", [OpenResponsesConverter, OpenAIResponsesConverter]
    )
    @pytest.mark.parametrize("prefix", ["", "Not", "Not allowed"])
    def test_public_context_preserves_refusal_on_completed_wire(self, profile, prefix):
        converter = profile()
        text = "Not allowed"
        complete = {"type": "refusal", "refusal": text}
        item = dict(
            type="message",
            role="assistant",
            id="msg_1",
            status="completed",
            content=[complete],
        )
        response = dict(
            id="resp_1",
            model="test",
            created_at=1,
            object="response",
            status="completed",
            output=[item],
        )
        # Keep all the lifecycle frames and their full snapshots. Only the
        # amount of refusal text delivered before the done frame varies.
        chunks = []
        for chunk in converter.replay_response_stream(response):
            if chunk["type"] == "response.refusal.delta":
                if not prefix:
                    continue
                chunk = dict(chunk, delta=prefix)
            chunks.append(chunk)
        reader = StreamContext()
        writer = converter.create_stream_context()
        wire = []
        for event in converter.iter_stream_from_provider(chunks, context=reader):
            out = converter.stream_response_to_provider(event, context=writer)
            wire.extend(out if isinstance(out, list) else [out])
        assert (
            "".join(e["delta"] for e in wire if e["type"] == "response.refusal.delta")
            == text
        )
        assert [e["refusal"] for e in wire if e["type"] == "response.refusal.done"] == [
            text
        ]
        (completed,) = [
            e["response"] for e in wire if e["type"] == "response.completed"
        ]
        assert [message["content"] for message in completed["output"]] == [[complete]]
        assert reader.current_block_index == 0
        assert reader.model == "test"

    def test_base_contexts_with_shared_metadata_keep_independent_progress(self):
        shared = {"trace": "same request metadata"}
        left = StreamContext(metadata=shared)
        right = StreamContext(metadata=shared)
        part = dict(item_id="msg_1", output_index=0, content_index=0)
        prefix = dict(part, type="response.refusal.delta", delta="Not")
        done = dict(part, type="response.refusal.done", refusal="Not now")
        read = self.converter.stream_response_from_provider
        added = dict(
            part,
            type="response.content_part.added",
            part={"type": "refusal", "refusal": ""},
        )
        for ctx in (left, right):
            read(added, context=ctx)
        read(prefix, context=left)
        assert read(done, context=right) == [
            {"type": "refusal_delta", "refusal": "Not now", "block_index": 0}
        ]
        assert read(done, context=left) == [
            {"type": "refusal_delta", "refusal": " now", "block_index": 0}
        ]

    @pytest.mark.parametrize(
        "context_factory", [StreamContext, OpenResponsesStreamContext]
    )
    def test_refusal_progress_is_local_to_its_part(self, context_factory):
        from llm_rosetta.ir.primitives import fold_response_events

        def part_event(kind, index, **fields):
            return dict(
                type=f"response.{kind}", output_index=0, content_index=index, **fields
            )

        part = {"type": "refusal", "refusal": ""}
        chunks = [
            part_event("content_part.added", 0, part=part),
            part_event("refusal.delta", 0, delta="Not"),
            part_event("content_part.added", 1, part=part),
            part_event("refusal.done", 1, refusal="Never"),
            part_event("refusal.done", 0, refusal="Not now"),
            part_event("content_part.done", 0, part=dict(part, refusal="Not now")),
            part_event("content_part.done", 1, part=dict(part, refusal="Never")),
        ]
        events = list(
            self.converter.iter_stream_from_provider(chunks, context=context_factory())
        )
        content = fold_response_events(events)["choices"][0]["message"]["content"]
        assert [p["refusal"] for p in content if p["type"] == "refusal"] == [
            "Not now",
            "Never",
        ]
        starts = [
            e["block_index"] for e in events if e["type"] == "content_block_start"
        ]
        first, second = starts
        assert [
            e.get("block_index") for e in events if e["type"] == "refusal_delta"
        ] == [first, second, first]
        assert [
            e["block_index"] for e in events if e["type"] == "content_block_end"
        ] == starts

    def test_refusal_delta_empty_string(self):
        """Empty refusal delta still produces an event."""
        event = {"type": "response.refusal.delta", "delta": ""}
        events = cast(list[Any], self.converter.stream_response_from_provider(event))
        assert len(events) == 1
        assert events[0]["type"] == "refusal_delta"
        assert events[0]["refusal"] == ""

    def test_content_part_added_refusal(self):
        """response.content_part.added with refusal type maps to refusal block type."""
        ctx = OpenResponsesStreamContext()
        event = {
            "type": "response.content_part.added",
            "part": {"type": "refusal", "refusal": ""},
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(event, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "content_block_start"
        assert events[0]["block_type"] == "refusal"

    # --- ir→p (without context) ---

    def test_refusal_delta_to_provider(self):
        """RefusalDeltaEvent → response.refusal.delta."""
        event = cast(
            RefusalDeltaEvent, {"type": "refusal_delta", "refusal": "I cannot"}
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.refusal.delta"
        assert result["delta"] == "I cannot"

    def test_content_block_start_refusal_to_provider(self):
        """ContentBlockStartEvent (refusal) → response.content_part.added with refusal part."""
        event = cast(
            ContentBlockStartEvent,
            {"type": "content_block_start", "block_index": 0, "block_type": "refusal"},
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["type"] == "response.content_part.added"
        assert result["part"]["type"] == "refusal"
        assert result["part"]["refusal"] == ""

    # --- ir→p (with context) ---

    def test_refusal_delta_with_context_emits_preamble(self):
        """First RefusalDeltaEvent with context emits preamble + delta."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_test"
        event = cast(RefusalDeltaEvent, {"type": "refusal_delta", "refusal": "Sorry"})
        result = self.converter.stream_response_to_provider(event, context=ctx)
        assert isinstance(result, list)
        assert len(result) == 3  # output_item.added + content_part.added + delta
        assert result[0]["type"] == "response.output_item.added"
        assert result[1]["type"] == "response.content_part.added"
        assert result[1]["part"]["type"] == "refusal"
        assert result[2]["type"] == "response.refusal.delta"
        assert result[2]["delta"] == "Sorry"

    def test_refusal_delta_accumulates_on_the_item(self):
        """Refusal deltas accumulate on the message item they belong to."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_test"
        for text in ["I ", "cannot ", "help"]:
            event = cast(RefusalDeltaEvent, {"type": "refusal_delta", "refusal": text})
            self.converter.stream_response_to_provider(event, context=ctx)
        item = ctx.current_message_item
        assert item is not None
        assert item.accumulated_refusal == "I cannot help"

    def test_content_block_end_refusal_with_context(self):
        """ContentBlockEndEvent after refusal emits refusal.done + content_part.done."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_test"
        ctx.current_block_type = "refusal"
        item = ctx.start_message_item("msg_resp_test", 0, content_part_type="refusal")
        item.accumulated_refusal = "I cannot help with that."
        end_event = cast(
            ContentBlockEndEvent,
            {"type": "content_block_end", "block_index": 0},
        )
        result = self.converter.stream_response_to_provider(end_event, context=ctx)
        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["type"] == "response.refusal.done"
        assert result[0]["refusal"] == "I cannot help with that."
        assert result[1]["type"] == "response.content_part.done"
        assert result[1]["part"]["type"] == "refusal"
        assert result[1]["part"]["refusal"] == "I cannot help with that."

    def test_a_refusal_the_turn_already_wrote_is_not_written_twice(self):
        """The finish synthesises a refusal part only when none was written.

        A source dialect may record a refusal with no content block, and then
        the finish event's ``refusal_text`` is the only place the words exist
        (#1314), so the writer opens the part.  A folded response carries the
        part already, and opening a second one put the words on the wire twice
        — ``'I cannot help.I cannot help.'`` in a Responses body.
        """
        pipeline = ConversionPipeline("open_responses", "open_responses")
        pipeline.convert_request({"model": "m", "input": "hi"})
        events = [
            {"type": "stream_start", "response_id": "r1", "model": "m", "created": 1},
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
            {
                "type": "finish",
                "finish_reason": {"reason": "refusal"},
                "choice_index": 0,
                "provider_metadata": {"refusal_text": "I cannot help."},
            },
        ]

        body = pipeline.convert_stream_events(events)

        parts = body["output"][0]["content"]
        assert [part for part in parts if part["type"] == "refusal"] == [
            {
                "type": "refusal",
                "refusal": "I cannot help.",
                "annotations": [],
                "logprobs": [],
            }
        ]

    def test_a_refusal_with_no_block_is_still_written(self):
        """#1314's shape: the words exist only in the finish metadata.

        The writer synthesises the part for this turn, which is the reason the
        synthesis exists at all.  A guard that suppressed it unconditionally
        would answer a refusal turn with nothing behind the status.
        """
        pipeline = ConversionPipeline("open_responses", "open_responses")
        pipeline.convert_request({"model": "m", "input": "hi"})
        events = [
            {"type": "stream_start", "response_id": "r1", "model": "m", "created": 1},
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
            {
                "type": "finish",
                "finish_reason": {"reason": "refusal"},
                "choice_index": 0,
                "provider_metadata": {"refusal_text": "I cannot help."},
            },
        ]

        body = pipeline.convert_stream_events(events)

        refusal = [p for p in body["output"][0]["content"] if p["type"] == "refusal"]
        assert len(refusal) == 1
        assert refusal[0]["refusal"] == "I cannot help."

    def test_an_empty_refusal_delta_does_not_claim_the_words(self):
        """The guard is the words, not the event: ``refusal: ''`` writes none.

        A reader can emit an empty delta to open the block.  Counting that as
        "already wrote" would suppress the finish's synthesis and leave the
        turn with an empty refusal part.
        """
        pipeline = ConversionPipeline("open_responses", "open_responses")
        pipeline.convert_request({"model": "m", "input": "hi"})
        events = [
            {"type": "stream_start", "response_id": "r1", "model": "m", "created": 1},
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
            {
                "type": "content_block_start",
                "block_index": 1,
                "block_type": "refusal",
                "choice_index": 0,
            },
            {
                "type": "refusal_delta",
                "refusal": "",
                "block_index": 1,
                "choice_index": 0,
            },
            {"type": "content_block_end", "block_index": 1, "choice_index": 0},
            {
                "type": "finish",
                "finish_reason": {"reason": "refusal"},
                "choice_index": 0,
                "provider_metadata": {"refusal_text": "I cannot help."},
            },
        ]

        body = pipeline.convert_stream_events(events)

        refusal = [p for p in body["output"][0]["content"] if p["type"] == "refusal"]
        assert len(refusal) == 1
        assert refusal[0]["refusal"] == "I cannot help."

    def test_an_empty_refusal_block_does_not_swallow_the_finish_words(self):
        """The guard records words, not a block.

        A refusal block that opens and never receives a delta writes nothing.
        Recording that as "already written" suppressed the finish's synthesis
        too, and the turn answered with no refusal at all — the words dropped
        by the very guard that exists to stop them being doubled.
        """
        pipeline = ConversionPipeline("open_responses", "open_responses")
        pipeline.convert_request({"model": "m", "input": "hi"})
        events = [
            {"type": "stream_start", "response_id": "r1", "model": "m", "created": 1},
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
            {
                "type": "content_block_start",
                "block_index": 1,
                "block_type": "refusal",
                "choice_index": 0,
            },
            {"type": "content_block_end", "block_index": 1, "choice_index": 0},
            {
                "type": "finish",
                "finish_reason": {"reason": "refusal"},
                "choice_index": 0,
                "provider_metadata": {"refusal_text": "I cannot help."},
            },
        ]

        body = pipeline.convert_stream_events(events)

        parts = body["output"][0]["content"]
        refusal = [part for part in parts if part["type"] == "refusal"]
        assert len(refusal) == 1
        assert refusal[0]["refusal"] == "I cannot help."

    def test_content_block_end_text_unchanged(self):
        """ContentBlockEndEvent for text blocks still emits output_text.done."""
        ctx = OpenResponsesStreamContext()
        ctx.response_id = "resp_test"
        ctx.current_block_type = "text"
        item = ctx.start_message_item("msg_resp_test", 0)
        item.accumulated_text = "Hello world"
        end_event = cast(
            ContentBlockEndEvent,
            {"type": "content_block_end", "block_index": 0},
        )
        result = self.converter.stream_response_to_provider(end_event, context=ctx)
        assert isinstance(result, list)
        assert result[0]["type"] == "response.output_text.done"
        assert result[0]["text"] == "Hello world"

    # --- Round-trip ---

    def test_refusal_delta_round_trip(self):
        """Refusal delta p→ir→p preserves content."""
        original = {
            "type": "response.refusal.delta",
            "delta": "I'm sorry, I can't do that.",
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(original))
        assert len(events) == 1
        assert events[0]["type"] == "refusal_delta"
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["type"] == "response.refusal.delta"
        assert restored["delta"] == "I'm sorry, I can't do that."

    def test_content_block_start_refusal_round_trip(self):
        """Refusal content_block_start p→ir→p preserves block type."""
        ctx = OpenResponsesStreamContext()
        original = {
            "type": "response.content_part.added",
            "part": {"type": "refusal", "refusal": ""},
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(original, context=ctx),
        )
        assert events[0]["block_type"] == "refusal"
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["type"] == "response.content_part.added"
        assert restored["part"]["type"] == "refusal"

    def test_function_call_args_done_without_deltas_emits_delta(self):
        """A .done carrying the whole payload must still reach the IR.

        ARGO's native /v1/responses sends no
        ``response.function_call_arguments.delta`` for some turns and puts the
        complete arguments on ``.done``.  The delta handler is the only path
        that moves arguments into the IR, so without this the target format
        emits ``arguments: ""`` and clients fail to parse the tool call.
        """
        ctx = OpenResponsesStreamContext()
        added = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_001",
                "call_id": "call_001",
                "name": "get_weather",
                "arguments": "",
            },
        }
        self.converter.stream_response_from_provider(added, context=ctx)

        done = {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_001",
            "output_index": 0,
            "arguments": '{"city":"NYC"}',
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(done, context=ctx),
        )
        deltas = [e for e in events if e["type"] == "tool_call_delta"]
        assert len(deltas) == 1
        assert deltas[0]["arguments_delta"] == '{"city":"NYC"}'

    def test_function_call_args_done_after_deltas_emits_nothing(self):
        """When deltas already delivered the payload, .done stays silent."""
        ctx = OpenResponsesStreamContext()
        added = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_001",
                "call_id": "call_001",
                "name": "get_weather",
                "arguments": "",
            },
        }
        self.converter.stream_response_from_provider(added, context=ctx)
        for fragment in ('{"city":', '"NYC"}'):
            self.converter.stream_response_from_provider(
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_001",
                    "output_index": 0,
                    "delta": fragment,
                },
                context=ctx,
            )

        done = {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_001",
            "output_index": 0,
            "arguments": '{"city":"NYC"}',
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(done, context=ctx),
        )
        assert [e for e in events if e["type"] == "tool_call_delta"] == []


class TestStreamingMultipleMessageItems:
    """A turn's several message items stream as several items (#997)."""

    @staticmethod
    def _message_item_chunks(
        item_id: str, phase: str, text: str, output_index: int
    ) -> list[dict[str, Any]]:
        """One upstream message item, from added through done.

        ``output_index`` is the index the upstream reports for the item.  The
        client-side indices are allocated by the write leg from the IR blocks
        instead, so the tests below assert the client's numbering separately
        from what the fixture sends here.
        """
        item = {
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": phase,
            "content": [
                {
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                    "logprobs": [],
                }
            ],
        }
        return [
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": {**item, "status": "in_progress", "content": []},
            },
            {
                "type": "response.content_part.added",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": text,
            },
            {
                "type": "response.output_text.done",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "text": text,
            },
            {
                "type": "response.content_part.done",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": {
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                    "logprobs": [],
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item,
            },
        ]

    @classmethod
    def _run(cls, *chunks: dict[str, Any]) -> list[dict[str, Any]]:
        pipeline = ConversionPipeline(
            "openai--open_responses", "openai--open_responses", baseline=False
        )
        pipeline.convert_request({"model": "gpt-test", "input": "hi", "stream": True})
        processor = pipeline.create_stream_processor()
        return [event for chunk in chunks for event in processor.process_chunk(chunk)]

    @classmethod
    def _commentary_then_final_answer(cls) -> list[dict[str, Any]]:
        return [
            {
                "type": "response.created",
                "response": {
                    "id": "resp_phase_1",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                },
            },
            *cls._message_item_chunks("msg_1", "commentary", "X.", 0),
            *cls._message_item_chunks("msg_2", "final_answer", "X.", 1),
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_phase_1",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "completed",
                    "output": [],
                },
            },
        ]

    def test_each_item_opens_its_own_output_item(self):
        """The second item must not fold into the first one's index."""
        events = self._run(*self._commentary_then_final_answer())
        added = [
            event
            for event in events
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "message"
        ]
        assert [event["item"]["phase"] for event in added] == [
            "commentary",
            "final_answer",
        ]
        assert [event["output_index"] for event in added] == [0, 1]
        assert len({event["item"]["id"] for event in added}) == 2

    def test_client_indices_come_from_the_ir_not_the_upstream(self):
        """Our numbering is the blocks', not the upstream's index numbers.

        The upstream index is only advisory: the read leg allocates block
        indices and the write leg numbers items as it opens them, so a
        stream that reports the same index for both items still reaches
        the client as two items.
        """
        chunks = [
            {
                "type": "response.created",
                "response": {
                    "id": "resp_phase_1",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                },
            },
            *self._message_item_chunks("msg_1", "commentary", "X.", 0),
            *self._message_item_chunks("msg_2", "final_answer", "X.", 0),
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_phase_1",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "completed",
                    "output": [],
                },
            },
        ]
        events = self._run(*chunks)
        added = [
            event
            for event in events
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "message"
        ]
        assert [event["output_index"] for event in added] == [0, 1]
        assert len({event["item"]["id"] for event in added}) == 2

    def test_no_delta_lands_on_the_previous_item(self):
        """Every part event names the item it belongs to."""
        events = self._run(*self._commentary_then_final_answer())
        by_item: dict[str, int] = {}
        for event in events:
            if event["type"] not in (
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
            ):
                continue
            item_id = event.get("item_id") or event["item"]["id"]
            by_item[item_id] = by_item.get(item_id, 0) + 1
        # One delta, one text done, one part done, one item done — per item.
        assert sorted(by_item.values()) == [4, 4]

    def test_first_item_is_closed_before_the_second_opens(self):
        """The done of item 1 precedes the added of item 2, as upstream does."""
        events = self._run(*self._commentary_then_final_answer())
        kinds = [
            (event["type"], event.get("output_index"))
            for event in events
            if event["type"]
            in ("response.output_item.added", "response.output_item.done")
        ]
        assert kinds.index(("response.output_item.done", 0)) < kinds.index(
            ("response.output_item.added", 1)
        )

    def test_completed_response_holds_both_items_once(self):
        """response.completed carries each item's text once, with its phase."""
        events = self._run(*self._commentary_then_final_answer())
        completed = next(
            event for event in events if event["type"] == "response.completed"
        )
        messages = [
            item
            for item in completed["response"]["output"]
            if item["type"] == "message"
        ]
        assert [item["phase"] for item in messages] == ["commentary", "final_answer"]
        assert [[part["text"] for part in item["content"]] for item in messages] == [
            ["X."],
            ["X."],
        ]
        assert len({item["id"] for item in messages}) == 2

    def test_a_single_item_stream_keeps_one_id(self):
        """An ordinary stream still emits one item, opened once."""
        events = self._run(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_single",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                },
            },
            *self._message_item_chunks("msg_1", "final_answer", "Only once.", 0),
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_single",
                    "model": "gpt-test",
                    "created_at": 1_700_000_000,
                    "status": "completed",
                    "output": [],
                },
            },
        )
        added = [
            event
            for event in events
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "message"
        ]
        done = [
            event
            for event in events
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "message"
        ]
        assert len(added) == 1
        assert len(done) == 1
        assert added[0]["item"]["id"] == done[0]["item"]["id"]


class TestStreamingContentPartAndItemIdentity:
    """Responses streaming keeps content-part and message identity (#2109)."""

    @staticmethod
    def _created() -> list[dict[str, Any]]:
        return [
            {
                "type": "response.created",
                "response": {"id": "resp_1", "model": "m", "created_at": 1},
            },
            {
                "type": "response.in_progress",
                "response": {
                    "id": "resp_1",
                    "model": "m",
                    "created_at": 1,
                    "status": "in_progress",
                },
            },
        ]

    @staticmethod
    def _round_trip(
        converter: Any, chunks: list[dict[str, Any]]
    ) -> tuple[list[Any], list[dict[str, Any]]]:
        reader = converter.create_stream_context()
        writer = converter.create_stream_context()
        ir = list(converter.iter_stream_from_provider(chunks, context=reader))
        wire: list[dict[str, Any]] = []
        for event in ir:
            produced = converter.stream_response_to_provider(event, context=writer)
            if isinstance(produced, list):
                wire.extend(item for item in produced if item)
            elif produced:
                wire.append(produced)
        return ir, wire

    @pytest.mark.parametrize(
        "converter_cls", [OpenResponsesConverter, OpenAIResponsesConverter]
    )
    def test_two_sequential_refusals_keep_separate_content_parts(
        self, converter_cls: Any
    ) -> None:
        """Two refusals in one message stay two indexed parts (#2109)."""
        converter = converter_cls()
        chunks = [
            *self._created(),
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "A",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "a",
            },
            {
                "type": "response.refusal.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "refusal": "Aa",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": "Aa"},
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "delta": "B",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "delta": "b",
            },
            {
                "type": "response.refusal.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "refusal": "Bb",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": "Bb"},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "refusal", "refusal": "Aa"},
                        {"type": "refusal", "refusal": "Bb"},
                    ],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_A",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {"type": "refusal", "refusal": "Aa"},
                                {"type": "refusal", "refusal": "Bb"},
                            ],
                        }
                    ],
                },
            },
        ]

        ir, wire = self._round_trip(converter, chunks)

        starts = [e for e in ir if e["type"] == "content_block_start"]
        assert [e["block_index"] for e in starts] == [0, 1]
        assert [e["block_type"] for e in starts] == ["refusal", "refusal"]
        assert [e["provider_metadata"]["responses_item_id"] for e in starts] == [
            "msg_A",
            "msg_A",
        ]

        refusals_done = [e for e in wire if e["type"] == "response.refusal.done"]
        assert [(e["content_index"], e["refusal"]) for e in refusals_done] == [
            (0, "Aa"),
            (1, "Bb"),
        ]
        parts_done = [e for e in wire if e["type"] == "response.content_part.done"]
        assert [
            (e["content_index"], e["part"]["type"], e["part"]["refusal"])
            for e in parts_done
        ] == [(0, "refusal", "Aa"), (1, "refusal", "Bb")]

        completed = next(e for e in wire if e["type"] == "response.completed")
        output = completed["response"]["output"]
        assert len(output) == 1
        assert output[0]["content"] == [
            {"type": "refusal", "refusal": "Aa"},
            {"type": "refusal", "refusal": "Bb"},
        ]

    @pytest.mark.parametrize(
        "converter_cls", [OpenResponsesConverter, OpenAIResponsesConverter]
    )
    def test_interleaved_text_and_refusal_keep_their_parts(
        self, converter_cls: Any
    ) -> None:
        """Text and refusal parts interleaved in one item stay apart (#2109)."""
        converter = converter_cls()
        chunks = [
            *self._created(),
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "A",
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "delta": "B",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "a",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "Aa", "annotations": []},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "delta": "b",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": "Bb"},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "Aa", "annotations": []},
                        {"type": "refusal", "refusal": "Bb"},
                    ],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_A",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Aa",
                                    "annotations": [],
                                },
                                {"type": "refusal", "refusal": "Bb"},
                            ],
                        }
                    ],
                },
            },
        ]

        ir, wire = self._round_trip(converter, chunks)

        starts = [e for e in ir if e["type"] == "content_block_start"]
        assert [e["block_index"] for e in starts] == [0, 1]
        assert [e["block_type"] for e in starts] == ["text", "refusal"]
        assert [e["provider_metadata"]["responses_item_id"] for e in starts] == [
            "msg_A",
            "msg_A",
        ]
        assert [e["block_index"] for e in ir if e["type"] == "text_delta"] == [0, 0]
        assert [e["block_index"] for e in ir if e["type"] == "refusal_delta"] == [1, 1]

        text_done = [e for e in wire if e["type"] == "response.output_text.done"]
        assert [(e["content_index"], e["text"]) for e in text_done] == [(0, "Aa")]
        refusal_done = [e for e in wire if e["type"] == "response.refusal.done"]
        assert [(e["content_index"], e["refusal"]) for e in refusal_done] == [(1, "Bb")]

        completed = next(e for e in wire if e["type"] == "response.completed")
        assert completed["response"]["output"][0]["content"] == [
            {"type": "output_text", "text": "Aa"},
            {"type": "refusal", "refusal": "Bb"},
        ]

    @pytest.mark.parametrize(
        "converter_cls", [OpenResponsesConverter, OpenAIResponsesConverter]
    )
    def test_two_announced_items_keep_their_own_parts(self, converter_cls: Any) -> None:
        """Both message items announced first still stay two items (#2109)."""
        converter = converter_cls()
        chunks = [
            *self._created(),
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "id": "msg_B",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "A",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "delta": "B",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "a",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "delta": "b",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": "Aa"},
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": "Bb"},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "refusal", "refusal": "Aa"}],
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "id": "msg_B",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "refusal", "refusal": "Bb"}],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_A",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "refusal", "refusal": "Aa"}],
                        },
                        {
                            "id": "msg_B",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "refusal", "refusal": "Bb"}],
                        },
                    ],
                },
            },
        ]

        ir, wire = self._round_trip(converter, chunks)

        starts = [e for e in ir if e["type"] == "content_block_start"]
        assert [e["provider_metadata"]["responses_item_id"] for e in starts] == [
            "msg_A",
            "msg_B",
        ]

        added = [
            e
            for e in wire
            if e["type"] == "response.output_item.added"
            and e["item"]["type"] == "message"
        ]
        assert [e["output_index"] for e in added] == [0, 1]
        assert len({e["item"]["id"] for e in added}) == 2
        done = [e for e in wire if e["type"] == "response.refusal.done"]
        assert sorted((e["output_index"], e["refusal"]) for e in done) == [
            (0, "Aa"),
            (1, "Bb"),
        ]
        assert len({e["item_id"] for e in done}) == 2

        completed = next(e for e in wire if e["type"] == "response.completed")
        messages = completed["response"]["output"]
        assert len(messages) == 2
        assert [m["content"] for m in messages] == [
            [{"type": "refusal", "refusal": "Aa"}],
            [{"type": "refusal", "refusal": "Bb"}],
        ]


class TestStreamingIdentityReviewFindings:
    """Edge cases around multi-part message items (#2109 review)."""

    @staticmethod
    def _created() -> list[dict[str, Any]]:
        return [
            {
                "type": "response.created",
                "response": {"id": "resp_1", "model": "m", "created_at": 1},
            }
        ]

    @staticmethod
    def _run(
        converter: Any,
        chunks: list[dict[str, Any]],
        reader: Any | None = None,
    ) -> tuple[list[Any], list[dict[str, Any]]]:
        read_ctx = reader if reader is not None else converter.create_stream_context()
        write_ctx = converter.create_stream_context()
        ir = list(converter.iter_stream_from_provider(chunks, context=read_ctx))
        wire: list[dict[str, Any]] = []
        for event in ir:
            produced = converter.stream_response_to_provider(event, context=write_ctx)
            if isinstance(produced, list):
                wire.extend(item for item in produced if item)
            elif produced:
                wire.append(produced)
        return ir, wire

    @pytest.mark.parametrize(
        "converter_cls", [OpenResponsesConverter, OpenAIResponsesConverter]
    )
    def test_later_part_of_earlier_item_joins_that_item(
        self, converter_cls: Any
    ) -> None:
        """A part opened for item A after item B started still belongs to A."""
        converter = converter_cls()
        chunks = [
            *self._created(),
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "id": "msg_B",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "A",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "delta": "B",
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "delta": "R",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "a",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "Aa", "annotations": []},
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": "R"},
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "output_text", "text": "B", "annotations": []},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "Aa", "annotations": []},
                        {"type": "refusal", "refusal": "R"},
                    ],
                },
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "id": "msg_B",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "B", "annotations": []}
                    ],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_A",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Aa",
                                    "annotations": [],
                                },
                                {"type": "refusal", "refusal": "R"},
                            ],
                        },
                        {
                            "id": "msg_B",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "B",
                                    "annotations": [],
                                }
                            ],
                        },
                    ],
                },
            },
        ]

        ir, wire = self._run(converter, chunks)

        starts = [e for e in ir if e["type"] == "content_block_start"]
        assert [e["provider_metadata"]["responses_item_id"] for e in starts] == [
            "msg_A",
            "msg_B",
            "msg_A",
        ]

        added = [
            e
            for e in wire
            if e["type"] == "response.output_item.added"
            and e["item"]["type"] == "message"
        ]
        assert [e["output_index"] for e in added] == [0, 1]
        completed = next(e for e in wire if e["type"] == "response.completed")
        messages = completed["response"]["output"]
        assert len(messages) == 2
        assert messages[0]["content"] == [
            {"type": "output_text", "text": "Aa"},
            {"type": "refusal", "refusal": "R"},
        ]
        assert messages[1]["content"] == [{"type": "output_text", "text": "B"}]

    def test_annotation_keeps_its_content_index(self) -> None:
        """An annotation names the part it annotates, not part 0."""
        converter = OpenResponsesConverter()
        chunks = [
            *self._created(),
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "No",
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "delta": "Hi",
            },
            {
                "type": "response.output_text.annotation.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "annotation": {
                    "type": "url_citation",
                    "url": "https://a",
                    "title": "A",
                },
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": "No"},
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "output_text", "text": "Hi", "annotations": []},
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_A",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {"type": "refusal", "refusal": "No"},
                                {
                                    "type": "output_text",
                                    "text": "Hi",
                                    "annotations": [],
                                },
                            ],
                        }
                    ],
                },
            },
        ]

        ir, wire = self._run(converter, chunks)
        citation = next(e for e in ir if e["type"] == "citation_delta")
        assert citation["block_index"] == 1
        annotation = next(
            e for e in wire if e["type"] == "response.output_text.annotation.added"
        )
        assert annotation["content_index"] == 1

    def test_empty_content_part_keeps_its_slot(self) -> None:
        """An empty part stays in completed content so indices still match."""
        converter = OpenResponsesConverter()
        chunks = [
            *self._created(),
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "delta": "No",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": "No"},
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_A",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "",
                                    "annotations": [],
                                },
                                {"type": "refusal", "refusal": "No"},
                            ],
                        }
                    ],
                },
            },
        ]

        _ir, wire = self._run(converter, chunks)
        completed = next(e for e in wire if e["type"] == "response.completed")
        assert completed["response"]["output"][0]["content"] == [
            {"type": "output_text", "text": ""},
            {"type": "refusal", "refusal": "No"},
        ]
        done = next(
            e
            for e in wire
            if e["type"] == "response.output_item.done"
            and e["item"]["type"] == "message"
        )
        assert done["item"]["content"] == [
            {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
            {"type": "refusal", "refusal": "No"},
        ]

    def test_block_type_mismatch_closes_the_announced_part(self) -> None:
        """A delta of another type closes the block's first part cleanly."""
        converter = OpenResponsesConverter()
        ctx = converter.create_stream_context()
        events: list[Any] = [
            {"type": "stream_start", "response_id": "r1", "model": "m", "created": 1},
            {
                "type": "content_block_start",
                "block_index": 0,
                "block_type": "text",
            },
            {"type": "text_delta", "text": "A", "block_index": 0},
            {"type": "refusal_delta", "refusal": "R", "block_index": 0},
            {"type": "content_block_end", "block_index": 0},
            {"type": "finish", "finish_reason": {"reason": "stop"}},
            {"type": "stream_end"},
        ]
        wire: list[dict[str, Any]] = []
        for event in events:
            produced = converter.stream_response_to_provider(event, context=ctx)
            if isinstance(produced, list):
                wire.extend(item for item in produced if item)
            elif produced:
                wire.append(produced)
        text_done = [e for e in wire if e["type"] == "response.output_text.done"]
        refusal_done = [e for e in wire if e["type"] == "response.refusal.done"]
        assert [(e["content_index"], e["text"]) for e in text_done] == [(0, "A")]
        assert [(e["content_index"], e["refusal"]) for e in refusal_done] == [(1, "R")]
        completed = next(e for e in wire if e["type"] == "response.completed")
        assert completed["response"]["output"][0]["content"] == [
            {"type": "output_text", "text": "A"},
            {"type": "refusal", "refusal": "R"},
        ]

    def test_base_reader_context_still_carries_item_identity(self) -> None:
        """A base StreamContext on the read leg tags message item identity."""
        converter = OpenResponsesConverter()
        chunks = [
            *self._created(),
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_A",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "id": "msg_B",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.content_part.added",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": ""},
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "delta": "Aa",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "delta": "Bb",
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_A",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": "Aa"},
            },
            {
                "type": "response.content_part.done",
                "item_id": "msg_B",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "refusal", "refusal": "Bb"},
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [],
                },
            },
        ]

        ir, wire = self._run(converter, chunks, reader=StreamContext())
        starts = [e for e in ir if e["type"] == "content_block_start"]
        assert [e["provider_metadata"]["responses_item_id"] for e in starts] == [
            "msg_A",
            "msg_B",
        ]
        completed = next(e for e in wire if e["type"] == "response.completed")
        messages = completed["response"]["output"]
        assert [m["content"] for m in messages] == [
            [{"type": "refusal", "refusal": "Aa"}],
            [{"type": "refusal", "refusal": "Bb"}],
        ]
