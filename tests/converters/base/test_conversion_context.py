"""Tests for ConversionContext and StreamContext inheritance."""

from typing import Any, cast

from llm_rosetta.converters.base import BaseConverter
from llm_rosetta.ir.context import ConversionContext, StreamContext
from llm_rosetta.converters.llm.chat_completions.converter import (
    ChatCompletionsConverter,
)
from llm_rosetta.converters.llm.open_responses.converter import OpenAIResponsesConverter
from llm_rosetta.converters.llm.messages.converter import MessagesConverter
from llm_rosetta.converters.llm.google_generate.converter import GoogleGenerateConverter
from llm_rosetta.converters.llm.open_responses.stream_context import (
    OpenResponsesStreamContext,
)
from llm_rosetta.ir.model import UserMessage
from llm_rosetta.ir.model.request import IRRequest


class TestConversionContext:
    """Test ConversionContext dataclass."""

    def test_defaults(self):
        ctx = ConversionContext()
        assert ctx.warnings == []
        assert ctx.options == {}
        assert ctx.metadata == {}

    def test_warnings_accumulation(self):
        ctx = ConversionContext()
        ctx.warnings.append("warn1")
        ctx.warnings.extend(["warn2", "warn3"])
        assert ctx.warnings == ["warn1", "warn2", "warn3"]

    def test_options(self):
        ctx = ConversionContext(options={"output_format": "rest"})
        assert ctx.options["output_format"] == "rest"

    def test_metadata(self):
        ctx = ConversionContext()
        ctx.metadata["debug_info"] = {"step": "request_to_provider"}
        assert ctx.metadata["debug_info"]["step"] == "request_to_provider"

    def test_instances_isolated(self):
        ctx1 = ConversionContext()
        ctx2 = ConversionContext()
        ctx1.warnings.append("only-in-ctx1")
        assert ctx2.warnings == []


class TestStreamContextInheritance:
    """Test that StreamContext IS-A ConversionContext."""

    def test_isinstance(self):
        sc = StreamContext()
        assert isinstance(sc, ConversionContext)

    def test_inherits_fields(self):
        sc = StreamContext()
        assert hasattr(sc, "warnings")
        assert hasattr(sc, "options")
        assert hasattr(sc, "metadata")
        assert sc.warnings == []
        assert sc.options == {}
        assert sc.metadata == {}

    def test_stream_fields_intact(self):
        sc = StreamContext()
        assert sc.response_id == ""
        assert sc.model == ""
        assert sc.created == 0
        assert sc.current_block_index == -1
        assert sc.tool_call_id_map == {}

    def test_stream_methods_work(self):
        sc = StreamContext()
        sc.register_tool_call("tc_1", "get_weather")
        assert sc.get_tool_name("tc_1") == "get_weather"
        sc.append_tool_call_args("tc_1", '{"city":')
        sc.append_tool_call_args("tc_1", '"NYC"}')
        assert sc.get_tool_call_args("tc_1") == '{"city":"NYC"}'

    def test_warnings_in_stream_context(self):
        sc = StreamContext()
        sc.warnings.append("stream warning")
        assert sc.warnings == ["stream warning"]

    def test_options_in_stream_context(self):
        sc = StreamContext(options={"output_format": "rest"})
        assert sc.options["output_format"] == "rest"
        assert sc.response_id == ""  # stream fields still default


class TestOpenResponsesStreamContextInheritance:
    """Test the full inheritance chain: OpenResponsesStreamContext -> StreamContext -> ConversionContext."""

    def test_isinstance_chain(self):
        ctx = OpenResponsesStreamContext()
        assert isinstance(ctx, StreamContext)
        assert isinstance(ctx, ConversionContext)

    def test_has_all_fields(self):
        ctx = OpenResponsesStreamContext()
        # ConversionContext fields
        assert ctx.warnings == []
        assert ctx.options == {}
        # StreamContext fields
        assert ctx.response_id == ""
        assert ctx.tool_call_id_map == {}
        # OpenResponsesStreamContext fields
        assert ctx.item_id_to_call_id == {}
        assert ctx._message_items == []
        assert ctx.current_message_item is None


class TestStreamContextBufferMethods:
    """Test StreamContext buffer/pop convenience methods."""

    def test_buffer_usage_sets_pending(self):
        ctx = StreamContext()
        ctx.buffer_usage({"prompt_tokens": 10, "completion_tokens": 5})
        assert ctx.pending_usage == {"prompt_tokens": 10, "completion_tokens": 5}

    def test_buffer_usage_copies_dict(self):
        ctx = StreamContext()
        original = {"prompt_tokens": 10}
        ctx.buffer_usage(original)
        original["prompt_tokens"] = 99
        assert ctx.pending_usage is not None
        assert ctx.pending_usage["prompt_tokens"] == 10

    def test_buffer_usage_merges_different_keys(self):
        """Two buffer_usage calls with different keys merge correctly."""
        ctx = StreamContext()
        ctx.buffer_usage({"prompt_tokens": 25, "completion_tokens": 0})
        ctx.buffer_usage({"completion_tokens": 42})
        assert ctx.pending_usage is not None
        assert ctx.pending_usage["prompt_tokens"] == 25
        assert ctx.pending_usage["completion_tokens"] == 42

    def test_buffer_usage_accumulates_same_key(self):
        """Two buffer_usage calls with the same numeric key add up."""
        ctx = StreamContext()
        ctx.buffer_usage({"prompt_tokens": 10})
        ctx.buffer_usage({"prompt_tokens": 5})
        assert ctx.pending_usage is not None
        assert ctx.pending_usage["prompt_tokens"] == 15

    def test_pop_pending_usage_returns_and_clears(self):
        ctx = StreamContext()
        ctx.buffer_usage({"prompt_tokens": 10})
        result = ctx.pop_pending_usage()
        assert result == {"prompt_tokens": 10}
        assert ctx.pending_usage is None

    def test_pop_pending_usage_returns_none_when_empty(self):
        ctx = StreamContext()
        assert ctx.pop_pending_usage() is None

    def test_buffer_finish_sets_pending(self):
        ctx = StreamContext()
        ctx.buffer_finish({"stop_reason": "end_turn"})
        assert ctx.pending_finish == {"stop_reason": "end_turn"}

    def test_buffer_finish_copies_dict(self):
        ctx = StreamContext()
        original = {"stop_reason": "end_turn"}
        ctx.buffer_finish(original)
        original["stop_reason"] = "changed"
        assert ctx.pending_finish is not None
        assert ctx.pending_finish["stop_reason"] == "end_turn"

    def test_pop_pending_finish_returns_and_clears(self):
        ctx = StreamContext()
        ctx.buffer_finish({"stop_reason": "end_turn"})
        result = ctx.pop_pending_finish()
        assert result == {"stop_reason": "end_turn"}
        assert ctx.pending_finish is None

    def test_pop_pending_finish_returns_none_when_empty(self):
        ctx = StreamContext()
        assert ctx.pop_pending_finish() is None


class TestBaseConverterDispatch:
    """Test BaseConverter._IR_TO_P_DISPATCH and dispatch skeleton."""

    def test_dispatch_table_has_14_entries(self):
        assert len(BaseConverter._IR_TO_P_DISPATCH) == 14

    def test_dispatch_table_keys(self):
        expected = {
            "stream_start",
            "stream_end",
            "content_block_start",
            "content_block_end",
            "text_delta",
            "reasoning_delta",
            "citation_delta",
            "refusal_delta",
            "tool_call_start",
            "tool_call_delta",
            "approval_request",
            "finish",
            "usage",
            "provider_passthrough",
        }
        assert set(BaseConverter._IR_TO_P_DISPATCH.keys()) == expected

    def test_post_process_noop(self):
        # Google inherits base _post_process_ir_to_p without override
        converter = GoogleGenerateConverter()
        result: dict[str, Any] = {"test": True}
        out = converter._post_process_ir_to_p(
            result,
            {"type": "text_delta"},  # ty: ignore[invalid-argument-type]
            None,
        )
        assert out is result

    def test_unknown_event_returns_empty(self):
        converter = ChatCompletionsConverter()
        result = converter.stream_response_to_provider(
            {"type": "nonexistent"}  # ty: ignore[invalid-argument-type]
        )
        assert result == {}


class TestFactoryMethods:
    """Test create_conversion_context and create_stream_context."""

    def test_create_conversion_context(self):
        ctx = BaseConverter.create_conversion_context()
        assert isinstance(ctx, ConversionContext)
        assert ctx.warnings == []
        assert ctx.options == {}

    def test_create_conversion_context_with_options(self):
        ctx = BaseConverter.create_conversion_context(output_format="rest")
        assert ctx.options["output_format"] == "rest"

    def test_create_stream_context_is_conversion_context(self):
        sc = BaseConverter.create_stream_context()
        assert isinstance(sc, StreamContext)
        assert isinstance(sc, ConversionContext)


class TestWarningsSingleSource:
    """Test that request_to_provider uses context.warnings as single source of truth."""

    @staticmethod
    def _make_ir_request() -> IRRequest:
        return {
            "model": "test-model",
            "messages": [
                cast(
                    UserMessage,
                    {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                )
            ],
        }

    def test_with_context_returns_same_list_object_openai_chat(self):
        ctx = ConversionContext()
        converter = ChatCompletionsConverter()
        _, warnings = converter.request_to_provider(
            self._make_ir_request(), context=ctx
        )
        assert warnings is ctx.warnings

    def test_with_context_returns_same_list_object_openai_responses(self):
        ctx = ConversionContext()
        converter = OpenAIResponsesConverter()
        _, warnings = converter.request_to_provider(
            self._make_ir_request(), context=ctx
        )
        assert warnings is ctx.warnings

    def test_with_context_returns_same_list_object_anthropic(self):
        ctx = ConversionContext()
        converter = MessagesConverter()
        _, warnings = converter.request_to_provider(
            self._make_ir_request(), context=ctx
        )
        assert warnings is ctx.warnings

    def test_with_context_returns_same_list_object_google(self):
        ctx = ConversionContext()
        converter = GoogleGenerateConverter()
        _, warnings = converter.request_to_provider(
            self._make_ir_request(), context=ctx
        )
        assert warnings is ctx.warnings

    def test_without_context_still_returns_warnings(self):
        converter = ChatCompletionsConverter()
        _, warnings = converter.request_to_provider(self._make_ir_request())
        assert isinstance(warnings, list)

    def test_no_double_write(self):
        """Warnings must not appear duplicated in context.warnings."""
        ctx = ConversionContext()
        converter = ChatCompletionsConverter()
        ir = self._make_ir_request()
        # Provide tools so strip_orphaned_tool_config doesn't remove tool_config
        ir["tools"] = [
            {
                "type": "function",
                "name": "dummy",
                "description": "A dummy tool",
                "parameters": {"type": "object", "properties": {}},
            }
        ]
        ir["tool_config"] = {"max_calls": 5}
        _, warnings = converter.request_to_provider(ir, context=ctx)
        max_calls_warnings = [w for w in ctx.warnings if "max_tool_calls" in w]
        assert len(max_calls_warnings) == 1
        assert warnings is ctx.warnings

    def test_pre_existing_context_warnings_preserved(self):
        """Warnings from earlier pipeline steps are not lost."""
        ctx = ConversionContext()
        ctx.warnings.append("earlier-step-warning")
        converter = ChatCompletionsConverter()
        _, warnings = converter.request_to_provider(
            self._make_ir_request(), context=ctx
        )
        assert "earlier-step-warning" in warnings
        assert warnings is ctx.warnings
