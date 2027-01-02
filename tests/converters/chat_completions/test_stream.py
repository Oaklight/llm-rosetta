"""
OpenAI Chat Completions stream converter unit tests.
"""

from typing import Any, cast

from llm_rosetta.ir.context import StreamContext
from llm_rosetta.converters.llm.chat_completions import ChatCompletionsConverter
from llm_rosetta.ir.model.stream import (
    ContentBlockEndEvent,
    ContentBlockStartEvent,
    FinishEvent,
    ReasoningDeltaEvent,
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
        self.converter = ChatCompletionsConverter()

    def test_error_frame_without_context(self):
        """A stand-alone error must survive conversion without lifecycle events."""
        error = {"code": "bad_response_status_code", "message": "Gateway timeout"}
        assert self.converter.stream_response_from_provider({"error": error}) == [
            {
                "type": "finish",
                "finish_reason": {"reason": "error"},
                "provider_metadata": {"chat_completions_error": error},
            }
        ]

    def test_error_after_partial_output(self):
        """An error terminates the stream exactly once, even on an EOF flush."""
        context = StreamContext()
        self.converter.stream_response_from_provider(
            {
                "id": "chatcmpl-1",
                "model": "test",
                "choices": [{"index": 0, "delta": {"content": "partial"}}],
            },
            context,
        )
        events = self.converter.stream_response_from_provider(
            {"error": {"message": "timeout"}}, context
        )
        assert [event["type"] for event in events] == ["finish", "stream_end"]
        assert events[0]["type"] == "finish"
        assert events[0]["finish_reason"]["reason"] == "error"
        assert context.is_ended
        assert self.converter.stream_response_from_provider(None, context) == []

    # --- Text delta ---

    def test_text_delta(self):
        """Text content delta is converted to TextDeltaEvent."""
        chunk = {
            "choices": [
                {"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == "Hello"
        assert events[0]["choice_index"] == 0

    def test_text_delta_empty_string_is_skipped(self):
        """Empty string content is skipped to avoid inflating events.

        The first OpenAI chunk typically has delta: {role: "assistant",
        content: ""} — the empty content should NOT produce a TextDeltaEvent.
        """
        chunk = {
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": None}]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 0

    def test_text_delta_choice_index(self):
        """Choice index is preserved in the event."""
        chunk = {
            "choices": [{"index": 2, "delta": {"content": "Hi"}, "finish_reason": None}]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert events[0]["choice_index"] == 2

    # --- Reasoning delta ---

    def test_reasoning_content_delta(self):
        """reasoning_content delta is converted to ReasoningDeltaEvent."""
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": "Let me think..."},
                    "finish_reason": None,
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "reasoning_delta"
        assert events[0]["reasoning"] == "Let me think..."
        assert events[0]["choice_index"] == 0

    # --- Tool call start ---

    def test_tool_call_start(self):
        """Tool call with id produces ToolCallStartEvent."""
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "index": 0,
                                "function": {
                                    "name": "get_weather",
                                    "arguments": "",
                                },
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        start_events = [e for e in events if e["type"] == "tool_call_start"]
        assert len(start_events) == 1
        assert start_events[0]["tool_call_id"] == "call_abc"
        assert start_events[0]["tool_name"] == "get_weather"
        assert start_events[0]["tool_call_index"] == 0
        assert start_events[0]["choice_index"] == 0

    def test_tool_call_missing_id_synthesizes_stable_start(self):
        """An indexed tool call without an upstream ID still opens once."""
        context = StreamContext()
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path":',
                                },
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(chunk, context)
        )
        starts = [e for e in events if e["type"] == "tool_call_start"]
        deltas = [e for e in events if e["type"] == "tool_call_delta"]
        assert starts[0]["tool_call_id"] == "call_0_0"
        assert starts[0]["tool_name"] == "read_file"
        assert deltas[0]["tool_call_id"] == "call_0_0"

    def test_tool_call_parallel_missing_ids_use_distinct_ids(self):
        """Parallel indexed calls without IDs stay distinct."""
        context = StreamContext()
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"name": "read", "arguments": "{}"},
                            },
                            {
                                "index": 1,
                                "function": {"name": "write", "arguments": "{}"},
                            },
                        ]
                    },
                }
            ]
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(chunk, context)
        )
        starts = [e for e in events if e["type"] == "tool_call_start"]
        assert [e["tool_call_id"] for e in starts] == ["call_0_0", "call_0_1"]

    def test_tool_call_synthetic_id_includes_choice_index(self):
        """Synthetic IDs remain distinct across choices."""
        context = StreamContext()
        chunk = {
            "choices": [
                {
                    "index": 1,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"name": "read", "arguments": "{}"},
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(chunk, context)
        )
        start = next(e for e in events if e["type"] == "tool_call_start")
        assert start["tool_call_id"] == "call_1_0"

    def test_tool_call_late_provider_id_does_not_open_second_block(self):
        """A later provider ID cannot split an already recovered call."""
        context = StreamContext()
        first = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"name": "read", "arguments": "{}"},
                            }
                        ]
                    },
                }
            ]
        }
        late = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "provider_id",
                                "function": {"arguments": "{}"},
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(first, context)
        )
        events.extend(self.converter.stream_response_from_provider(late, context))
        starts = [e for e in events if e["type"] == "tool_call_start"]
        assert [e["tool_call_id"] for e in starts] == ["call_0_0"]

    def test_tool_call_continuation_without_index_reuses_last_call(self):
        """A continuation missing both ID and index keeps the call identity."""
        context = StreamContext()
        first = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"name": "read_file", "arguments": '{"p'},
                            }
                        ]
                    },
                }
            ]
        }
        continuation = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"function": {"arguments": 'ath":1}'}}]},
                }
            ]
        }
        self.converter.stream_response_from_provider(first, context)
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(continuation, context),
        )
        delta = next(e for e in events if e["type"] == "tool_call_delta")
        assert delta["tool_call_id"] == "call_0_0"
        assert delta["tool_call_index"] == 0

    # --- Tool call arguments delta ---

    def test_unresolved_tool_call_arguments_delta_is_dropped(self):
        """An initial tool delta without an ID cannot be safely associated."""
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 1,
                                "function": {"arguments": '{"city":'},
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        delta_events = [e for e in events if e["type"] == "tool_call_delta"]
        assert delta_events == []

    def test_tool_call_arguments_delta_resolves_by_provider_index(self):
        """An ID-less continuation resolves through its observed provider index."""
        context = StreamContext()
        start = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "index": 3,
                                "function": {"name": "get_weather", "arguments": ""},
                            }
                        ]
                    },
                }
            ]
        }
        self.converter.stream_response_from_provider(start, context=context)
        continuation = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 3,
                                "function": {"arguments": '{"city":'},
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(continuation, context=context),
        )
        delta_events = [e for e in events if e["type"] == "tool_call_delta"]
        assert len(delta_events) == 1
        assert delta_events[0]["tool_call_id"] == "call_abc"
        assert delta_events[0]["arguments_delta"] == '{"city":'
        # A sparse index must not be read as a registration position.
        assert not [e for e in events if e["type"] == "tool_call_start"]

    def test_repeated_provider_id_keeps_index_mapping_stable(self):
        """Repeated IDs for the same choice/index retain the same identity."""
        context = StreamContext()
        first_chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "index": 2,
                                "function": {"name": "search", "arguments": ""},
                            }
                        ]
                    },
                }
            ]
        }
        repeated_chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "index": 2,
                                "function": {"arguments": "{}"},
                            }
                        ]
                    },
                }
            ]
        }
        self.converter.stream_response_from_provider(first_chunk, context=context)
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                repeated_chunk, context=context
            ),
        )
        deltas = [event for event in events if event["type"] == "tool_call_delta"]
        assert len(deltas) == 1
        assert deltas[0]["tool_call_id"] == "call_abc"
        # A repeated ID is the same call, not a second start.
        assert not [event for event in events if event["type"] == "tool_call_start"]

    def test_conflicting_provider_id_keeps_first_identity(self):
        """A conflicting ID cannot open a second call for the same index."""
        context = StreamContext()

        def tool_chunk(tool_id: str | None, arguments: str) -> dict[str, Any]:
            tool_call: dict[str, Any] = {
                "index": 2,
                "function": {"arguments": arguments},
            }
            if tool_id is not None:
                tool_call["id"] = tool_id
                tool_call["function"]["name"] = "search"
            return {"choices": [{"index": 0, "delta": {"tool_calls": [tool_call]}}]}

        self.converter.stream_response_from_provider(
            tool_chunk("call_first", ""), context=context
        )
        conflicting = self.converter.stream_response_from_provider(
            tool_chunk("call_second", '{"wrong":true}'), context=context
        )
        # The client was already told about call_first; a later ID cannot
        # retract it, so the fragment is routed with the first identity.
        assert not [
            event for event in conflicting if event["type"] == "tool_call_start"
        ]
        deltas = [event for event in conflicting if event["type"] == "tool_call_delta"]
        assert [
            (event["tool_call_id"], event["arguments_delta"]) for event in deltas
        ] == [("call_first", '{"wrong":true}')]
        continuation = self.converter.stream_response_from_provider(
            tool_chunk(None, '{"also_wrong":true}'), context=context
        )
        deltas = [event for event in continuation if event["type"] == "tool_call_delta"]
        assert [
            (event["tool_call_id"], event["arguments_delta"]) for event in deltas
        ] == [("call_first", '{"also_wrong":true}')]
        assert context.metadata["_chat_completions_tool_ids_by_index"][(0, 2)] == (
            "call_first"
        )

    def test_tool_call_delta_without_id_or_index_resolves_single_call(self):
        """A lone in-flight call recovers a fragment carrying no identity."""
        context = StreamContext()
        start = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "index": 0,
                                "function": {"name": "get_weather", "arguments": ""},
                            }
                        ]
                    },
                }
            ]
        }
        self.converter.stream_response_from_provider(start, context=context)
        continuation = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "function": {"arguments": '{"city":'},
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(continuation, context=context),
        )
        assert [
            (event["tool_call_id"], event["arguments_delta"])
            for event in events
            if event["type"] == "tool_call_delta"
        ] == [("call_abc", '{"city":')]

    def test_provider_index_mapping_is_choice_scoped(self):
        """Identical tool indices in separate choices resolve independently."""
        context = StreamContext()
        starts = {
            "choices": [
                {
                    "index": choice_index,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": f"call_{choice_index}",
                                "index": 0,
                                "function": {"name": "search", "arguments": ""},
                            }
                        ]
                    },
                }
                for choice_index in (0, 1)
            ]
        }
        self.converter.stream_response_from_provider(starts, context=context)
        continuations = {
            "choices": [
                {
                    "index": choice_index,
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]
                    },
                }
                for choice_index in (0, 1)
            ]
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                continuations, context=context
            ),
        )
        deltas = [e for e in events if e["type"] == "tool_call_delta"]
        assert [(event["choice_index"], event["tool_call_id"]) for event in deltas] == [
            (0, "call_0"),
            (1, "call_1"),
        ]

    def test_provider_index_mapping_clears_at_stream_end(self):
        """Provider-index associations do not outlive their response stream."""
        context = StreamContext()
        start = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "index": 0,
                                "function": {"name": "search", "arguments": ""},
                            }
                        ]
                    },
                }
            ]
        }
        self.converter.stream_response_from_provider(start, context=context)
        assert "_chat_completions_tool_ids_by_index" in context.metadata
        finish = {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
        }
        self.converter.stream_response_from_provider(finish, context=context)
        assert "_chat_completions_tool_ids_by_index" not in context.metadata
        assert "_chat_completions_conflicted_tool_indices" not in context.metadata

    def test_provider_index_mapping_clears_at_eof_without_deferred_finish(self):
        """Bare EOF clears both identity maps without adding stream events."""
        context = StreamContext()
        self.converter.stream_response_from_provider(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "call_first",
                                    "index": 2,
                                    "function": {"name": "search", "arguments": ""},
                                }
                            ]
                        },
                    }
                ]
            },
            context=context,
        )
        assert context._stream_end_deferred is False
        assert "_chat_completions_tool_ids_by_index" in context.metadata
        assert "_chat_completions_tool_choices" in context.metadata

        events = self.converter.stream_response_from_provider(None, context=context)

        assert events == []
        assert "_chat_completions_tool_ids_by_index" not in context.metadata
        assert "_chat_completions_tool_choices" not in context.metadata

    def test_tool_call_start_and_delta_combined(self):
        """Tool call with id and arguments produces both start and delta events."""
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_xyz",
                                "index": 0,
                                "function": {
                                    "name": "search",
                                    "arguments": '{"q":',
                                },
                            }
                        ]
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        types = [e["type"] for e in events]
        assert "tool_call_start" in types
        assert "tool_call_delta" in types

    def test_multiple_tool_calls_index(self):
        """Multiple tool calls with different indices are handled correctly."""
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "index": 0,
                                "function": {"name": "func_a", "arguments": ""},
                            },
                            {
                                "id": "call_2",
                                "index": 1,
                                "function": {"name": "func_b", "arguments": ""},
                            },
                        ]
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        start_events = [e for e in events if e["type"] == "tool_call_start"]
        assert len(start_events) == 2
        assert start_events[0]["tool_call_index"] == 0
        assert start_events[1]["tool_call_index"] == 1

    # --- Finish event ---

    def test_finish_stop(self):
        """finish_reason 'stop' produces FinishEvent with reason 'stop'."""
        chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "finish"
        assert events[0]["finish_reason"]["reason"] == "stop"

    def test_finish_length(self):
        """finish_reason 'length' maps to 'length'."""
        chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert events[0]["finish_reason"]["reason"] == "length"

    def test_finish_tool_calls(self):
        """finish_reason 'tool_calls' maps to 'tool_calls'."""
        chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert events[0]["finish_reason"]["reason"] == "tool_calls"

    def test_finish_content_filter(self):
        """finish_reason 'content_filter' maps to 'content_filter'."""
        chunk = {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert events[0]["finish_reason"]["reason"] == "content_filter"

    def test_finish_function_call(self):
        """finish_reason 'function_call' maps to 'tool_calls'."""
        chunk = {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "function_call"}]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert events[0]["finish_reason"]["reason"] == "tool_calls"

    # --- Usage event ---

    def test_usage_event(self):
        """Usage in chunk produces UsageEvent."""
        chunk = {
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "usage"
        assert events[0]["usage"]["prompt_tokens"] == 10
        assert events[0]["usage"]["completion_tokens"] == 5
        assert events[0]["usage"]["total_tokens"] == 15

    # --- Empty / irrelevant events ---

    def test_empty_delta(self):
        """Empty delta with no finish_reason produces no events."""
        chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": None}]}
        events = self.converter.stream_response_from_provider(chunk)
        assert events == []

    def test_null_delta_is_ignored(self):
        """A provider may send an annotation chunk with an explicit null delta."""
        chunk = {"choices": [{"index": 0, "delta": None, "finish_reason": None}]}
        events = self.converter.stream_response_from_provider(chunk)
        assert events == []

    def test_null_choice_is_ignored(self):
        """A null choice in a provider chunk does not terminate the stream."""
        events = self.converter.stream_response_from_provider({"choices": [None]})
        assert events == []

    def test_no_choices(self):
        """Chunk with no choices and no usage produces no events."""
        chunk = {"choices": []}
        events = self.converter.stream_response_from_provider(chunk)
        assert events == []

    def test_content_none_not_emitted(self):
        """content: None should NOT produce a TextDeltaEvent."""
        chunk = {
            "choices": [{"index": 0, "delta": {"content": None}, "finish_reason": None}]
        }
        events = self.converter.stream_response_from_provider(chunk)
        assert events == []

    # --- SDK object normalization ---

    def test_normalize_sdk_object(self):
        """SDK objects with model_dump() are normalized."""

        class MockChunk:
            def model_dump(self):
                return {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "sdk"},
                            "finish_reason": None,
                        }
                    ]
                }

        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                cast(dict[str, Any], MockChunk())
            ),
        )
        assert len(events) == 1
        assert events[0]["text"] == "sdk"


class TestStreamResponseToProvider:
    """Tests for stream_response_to_provider."""

    def setup_method(self):
        self.converter = ChatCompletionsConverter()

    def test_text_delta(self):
        """TextDeltaEvent → OpenAI chunk."""
        event = cast(
            TextDeltaEvent,
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["choices"][0]["index"] == 0
        assert result["choices"][0]["delta"]["content"] == "Hello"

    def test_reasoning_delta(self):
        """ReasoningDeltaEvent → OpenAI chunk with reasoning_content."""
        event = cast(
            ReasoningDeltaEvent,
            {
                "type": "reasoning_delta",
                "reasoning": "thinking...",
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["choices"][0]["delta"]["reasoning_content"] == "thinking..."

    def test_tool_call_start(self):
        """ToolCallStartEvent → OpenAI chunk."""
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_1",
                "tool_name": "search",
                "tool_call_index": 0,
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        tc = result["choices"][0]["delta"]["tool_calls"][0]
        assert tc["id"] == "call_1"
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "search"
        assert tc["function"]["arguments"] == ""
        assert tc["index"] == 0

    def test_tool_call_start_no_index(self):
        """ToolCallStartEvent without tool_call_index defaults index to 0."""
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_1",
                "tool_name": "search",
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        tc = result["choices"][0]["delta"]["tool_calls"][0]
        assert tc["index"] == 0

    def test_tool_call_delta(self):
        """ToolCallDeltaEvent → OpenAI chunk."""
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_1",
                "arguments_delta": '{"city":',
                "tool_call_index": 0,
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        tc = result["choices"][0]["delta"]["tool_calls"][0]
        assert tc["function"]["arguments"] == '{"city":'
        assert tc["index"] == 0

    def test_tool_call_delta_no_index(self):
        """ToolCallDeltaEvent without tool_call_index defaults index to 0."""
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_1",
                "arguments_delta": '{"x":1}',
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        tc = result["choices"][0]["delta"]["tool_calls"][0]
        assert tc["index"] == 0

    def test_finish_event(self):
        """FinishEvent → OpenAI chunk."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "stop"},
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["choices"][0]["delta"] == {}

    def test_finish_event_length(self):
        """FinishEvent with 'length' → OpenAI chunk with finish_reason 'length'."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "length"},
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["choices"][0]["finish_reason"] == "length"

    def test_finish_event_tool_calls(self):
        """FinishEvent with 'tool_calls' → OpenAI chunk with finish_reason 'tool_calls'."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "tool_calls"},
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["choices"][0]["finish_reason"] == "tool_calls"

    def test_finish_event_content_filter(self):
        """FinishEvent with 'content_filter' → OpenAI chunk with finish_reason 'content_filter'."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "content_filter"},
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["choices"][0]["finish_reason"] == "content_filter"

    def test_usage_event(self):
        """UsageEvent → OpenAI chunk."""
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
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 5
        assert result["usage"]["total_tokens"] == 15

    def test_unknown_event_type(self):
        """Unknown event type returns empty dict."""
        event = cast(TextDeltaEvent, {"type": "unknown_event"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_default_choice_index(self):
        """Default choice_index is 0 when not specified."""
        event = cast(TextDeltaEvent, {"type": "text_delta", "text": "Hi"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["choices"][0]["index"] == 0


class TestStreamRoundTrip:
    """Round-trip tests: provider → IR → provider."""

    def setup_method(self):
        self.converter = ChatCompletionsConverter()

    def test_text_delta_round_trip(self):
        """Text delta round-trip preserves content."""
        chunk = {
            "choices": [
                {"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["choices"][0]["delta"]["content"] == "Hello"

    def test_reasoning_delta_round_trip(self):
        """Reasoning delta round-trip preserves content."""
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": "step 1"},
                    "finish_reason": None,
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["choices"][0]["delta"]["reasoning_content"] == "step 1"

    def test_empty_reasoning_delta_round_trip(self):
        """An empty reasoning delta is relayed, not swallowed.

        Upstreams send ``reasoning_content: ""`` placeholder chunks inside a
        same-format stream, so the writer keeps the field rather than dropping
        the event.  The Anthropic writer makes the opposite choice for its own
        reason, see ``MessagesConverter._ir_reasoning_deltas``.
        """
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": ""},
                    "finish_reason": None,
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert [e["type"] for e in events] == ["reasoning_delta"]
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        delta = restored["choices"][0]["delta"]
        assert "reasoning_content" in delta
        assert delta["reasoning_content"] == ""

    def test_finish_round_trip(self):
        """Finish event round-trip preserves reason."""
        chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["choices"][0]["finish_reason"] == "stop"

    def test_usage_round_trip(self):
        """Usage event round-trip preserves token counts."""
        chunk = {
            "choices": [],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["usage"]["total_tokens"] == 30

    def test_full_stream_round_trip_no_inflation(self):
        """Full stream round-trip: output ≤ input (no inflation).

        With context, the role chunk is buffered and merged into the
        first content delta.  5 input → 4 output (deflated, not inflated).
        """
        input_events = [
            {
                "id": "chatcmpl-001",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "created": 1700000000,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-001",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "created": 1700000000,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Hello"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-001",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "created": 1700000000,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": " world!"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-001",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "created": 1700000000,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
            {
                "id": "chatcmpl-001",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "created": 1700000000,
                "choices": [],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 5,
                    "total_tokens": 17,
                },
            },
        ]

        from_ctx = StreamContext()
        to_ctx = StreamContext()
        output_events: list[dict[str, Any]] = []

        for inp in input_events:
            ir_events = self.converter.stream_response_from_provider(
                inp, context=from_ctx
            )
            for ir_event in ir_events:
                result = self.converter.stream_response_to_provider(
                    ir_event, context=to_ctx
                )
                if isinstance(result, list):
                    output_events.extend(e for e in result if e)
                elif result:
                    output_events.append(result)

        # Role merged into first content delta → 4 output from 5 input.
        assert len(output_events) == 4
        assert output_events[0]["choices"][0]["delta"]["role"] == "assistant"
        assert output_events[0]["choices"][0]["delta"]["content"] == "Hello"
        assert output_events[1]["choices"][0]["delta"]["content"] == " world!"
        assert output_events[2]["choices"][0]["finish_reason"] == "stop"
        assert output_events[3]["choices"] == []
        assert output_events[3]["usage"]["total_tokens"] == 17


class TestStreamResponseFromProviderWithContext:
    """Tests for stream_response_from_provider with StreamContext."""

    def setup_method(self):
        self.converter = ChatCompletionsConverter()

    def test_stream_start_event_emitted(self):
        """First chunk with id/model/created emits StreamStartEvent when context provided."""
        ctx = StreamContext()
        chunk = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "created": 1700000000,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=ctx),
        )
        start_events = [e for e in events if e["type"] == "stream_start"]
        assert len(start_events) == 1
        assert start_events[0]["response_id"] == "chatcmpl-abc123"
        assert start_events[0]["model"] == "gpt-4"
        assert start_events[0]["created"] == 1700000000

    def test_stream_start_updates_context(self):
        """StreamStartEvent stores metadata in context and marks started."""
        ctx = StreamContext()
        chunk = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "created": 1700000000,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
        self.converter.stream_response_from_provider(chunk, context=ctx)
        assert ctx.response_id == "abc123"
        assert ctx.model == "gpt-4"
        assert ctx.created == 1700000000
        assert ctx.is_started is True

    def test_stream_start_only_emitted_once(self):
        """StreamStartEvent is only emitted for the first chunk."""
        ctx = StreamContext()
        first_chunk = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "created": 1700000000,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
        second_chunk = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "created": 1700000000,
            "choices": [
                {"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}
            ],
        }
        self.converter.stream_response_from_provider(first_chunk, context=ctx)
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(second_chunk, context=ctx),
        )
        start_events = [e for e in events if e["type"] == "stream_start"]
        assert len(start_events) == 0

    def test_stream_start_before_other_events(self):
        """StreamStartEvent is emitted before other events from the same chunk."""
        ctx = StreamContext()
        chunk = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "created": 1700000000,
            "choices": [
                {"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}
            ],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=ctx),
        )
        assert events[0]["type"] == "stream_start"
        assert events[1]["type"] == "text_delta"

    def test_stream_end_event_on_empty_choices(self):
        """Empty choices list emits StreamEndEvent when context provided."""
        ctx = StreamContext()
        ctx.mark_started()
        chunk = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "created": 1700000000,
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=ctx),
        )
        types = [e["type"] for e in events]
        assert "usage" in types
        assert "stream_end" in types
        assert ctx.is_ended is True

    def test_stream_end_after_usage(self):
        """StreamEndEvent is emitted after UsageEvent in the same chunk."""
        ctx = StreamContext()
        ctx.mark_started()
        chunk = {
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=ctx),
        )
        usage_idx = next(i for i, e in enumerate(events) if e["type"] == "usage")
        end_idx = next(i for i, e in enumerate(events) if e["type"] == "stream_end")
        assert end_idx > usage_idx

    def test_tool_call_registered_in_context(self):
        """ToolCallStartEvent registers tool call in context."""
        ctx = StreamContext()
        ctx.mark_started()
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "index": 0,
                                "function": {
                                    "name": "get_weather",
                                    "arguments": "",
                                },
                            }
                        ]
                    },
                }
            ]
        }
        self.converter.stream_response_from_provider(chunk, context=ctx)
        assert ctx.get_tool_name("call_abc") == "get_weather"

    def test_no_context_no_new_events(self):
        """Without context, no StreamStartEvent or StreamEndEvent are emitted."""
        # First chunk with metadata
        chunk = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "created": 1700000000,
            "choices": [
                {"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}
            ],
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        types = [e["type"] for e in events]
        assert "stream_start" not in types
        assert "stream_end" not in types

        # Last chunk with empty choices
        end_chunk = {
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(end_chunk)
        )
        types = [e["type"] for e in events]
        assert "stream_end" not in types
        # Usage should still be emitted
        assert "usage" in types

    def test_no_context_tool_call_not_registered(self):
        """Without context, tool calls are not registered anywhere."""
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "index": 0,
                                "function": {
                                    "name": "get_weather",
                                    "arguments": "",
                                },
                            }
                        ]
                    },
                }
            ]
        }
        # Should not raise, just no context to register in
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        start_events = [e for e in events if e["type"] == "tool_call_start"]
        assert len(start_events) == 1


class TestStreamResponseToProviderWithContext:
    """Tests for stream_response_to_provider with StreamContext."""

    def setup_method(self):
        self.converter = ChatCompletionsConverter()

    def test_stream_start_event_to_initial_chunk(self):
        """StreamStartEvent produces initial chunk with role and metadata."""
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "chatcmpl-abc123",
                "model": "gpt-4",
                "created": 1700000000,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["id"] == "chatcmpl-abc123"
        assert result["object"] == "chat.completion.chunk"
        assert result["model"] == "gpt-4"
        assert result["created"] == 1700000000
        assert result["choices"][0]["index"] == 0
        assert result["choices"][0]["delta"]["role"] == "assistant"
        assert result["choices"][0]["finish_reason"] is None

    def test_stream_start_updates_context(self):
        """StreamStartEvent stores metadata in context."""
        ctx = StreamContext()
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "abc123",
                "model": "gpt-4",
                "created": 1700000000,
            },
        )
        self.converter.stream_response_to_provider(event, context=ctx)
        assert ctx.response_id == "abc123"
        assert ctx.model == "gpt-4"
        assert ctx.created == 1700000000
        assert ctx.is_started is True

    def test_stream_start_without_context(self):
        """StreamStartEvent works without context."""
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "chatcmpl-abc123",
                "model": "gpt-4",
                "created": 1700000000,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["id"] == "chatcmpl-abc123"

    def test_content_chunk_with_context_has_top_level_fields(self):
        """Content chunks include top-level fields when context is started."""
        ctx = StreamContext()
        ctx.response_id = "chatcmpl-abc123"
        ctx.model = "gpt-4"
        ctx.created = 1700000000
        ctx.mark_started()

        event = cast(
            TextDeltaEvent,
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["id"] == "chatcmpl-abc123"
        assert result["object"] == "chat.completion.chunk"
        assert result["model"] == "gpt-4"
        assert result["created"] == 1700000000
        assert result["choices"][0]["delta"]["content"] == "Hello"

    def test_content_chunk_without_context_no_top_level_fields(self):
        """Content chunks without context do not have top-level fields."""
        event = cast(
            TextDeltaEvent,
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert "id" not in result
        assert "object" not in result
        assert "model" not in result
        assert "created" not in result

    def test_content_chunk_with_unstarted_context_no_top_level_fields(self):
        """Content chunks with unstarted context do not have top-level fields."""
        ctx = StreamContext()
        event = cast(
            TextDeltaEvent,
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert "id" not in result
        assert "object" not in result

    def test_stream_end_event_no_pending_usage_returns_empty(self):
        """StreamEndEvent without pending_usage returns empty dict."""
        ctx = StreamContext()
        ctx.response_id = "chatcmpl-abc123"
        ctx.model = "gpt-4"
        ctx.created = 1700000000
        ctx.mark_started()

        event = cast(StreamEndEvent, {"type": "stream_end"})
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result == {}
        assert ctx.is_ended is True

    def test_stream_end_event_flushes_pending_usage(self):
        """StreamEndEvent with pending_usage emits combined usage chunk."""
        ctx = StreamContext()
        ctx.response_id = "chatcmpl-abc123"
        ctx.model = "gpt-4"
        ctx.created = 1700000000
        ctx.mark_started()
        ctx.pending_usage = {
            "prompt_tokens": 12,
            "completion_tokens": 5,
            "total_tokens": 17,
        }

        event = cast(StreamEndEvent, {"type": "stream_end"})
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["id"] == "chatcmpl-abc123"
        assert result["object"] == "chat.completion.chunk"
        assert result["model"] == "gpt-4"
        assert result["created"] == 1700000000
        assert result["choices"] == []
        assert result["usage"]["prompt_tokens"] == 12
        assert result["usage"]["completion_tokens"] == 5
        assert result["usage"]["total_tokens"] == 17
        assert ctx.is_ended is True
        assert ctx.pending_usage is None

    def test_stream_end_without_context(self):
        """StreamEndEvent without context produces chunk with empty fields."""
        event = cast(StreamEndEvent, {"type": "stream_end"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["id"] == ""
        assert result["model"] == ""
        assert result["created"] == 0
        assert result["choices"] == []

    def test_content_block_start_returns_empty(self):
        """ContentBlockStartEvent returns empty dict for OpenAI Chat."""
        event = cast(
            ContentBlockStartEvent,
            {
                "type": "content_block_start",
                "block_index": 0,
                "block_type": "text",
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_content_block_end_returns_empty(self):
        """ContentBlockEndEvent returns empty dict for OpenAI Chat."""
        event = cast(
            ContentBlockEndEvent,
            {"type": "content_block_end", "block_index": 0},
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_finish_event_with_context_has_top_level_fields(self):
        """FinishEvent includes top-level fields when context is started."""
        ctx = StreamContext()
        ctx.response_id = "chatcmpl-abc123"
        ctx.model = "gpt-4"
        ctx.created = 1700000000
        ctx.mark_started()

        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "stop"},
                "choice_index": 0,
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        assert result["id"] == "chatcmpl-abc123"
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_usage_event_with_context_buffers_pending_usage(self):
        """UsageEvent with context buffers into pending_usage instead of emitting."""
        ctx = StreamContext()
        ctx.response_id = "chatcmpl-abc123"
        ctx.model = "gpt-4"
        ctx.created = 1700000000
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
        assert ctx.pending_usage["total_tokens"] == 15


class TestStreamingRefusal:
    """Tests for streaming refusal handling (#430)."""

    def setup_method(self):
        from llm_rosetta.converters.llm.chat_completions import ChatCompletionsConverter

        self.converter = ChatCompletionsConverter()

    def test_streaming_role_chunk_has_refusal_null(self):
        """First streaming delta includes refusal: null."""
        from llm_rosetta.ir.model.stream import StreamStartEvent

        ctx = StreamContext()
        event = StreamStartEvent(type="stream_start", response_id="test", model="gpt-4")
        self.converter.stream_response_to_provider(event, context=ctx)
        # Role chunk is buffered in context.pending_response
        assert ctx.pending_response is not None
        delta = ctx.pending_response["choices"][0]["delta"]
        assert "refusal" in delta
        assert delta["refusal"] is None

    def test_streaming_p_to_ir_accumulates_refusal(self):
        """delta.refusal is accumulated on context metadata."""
        ctx = StreamContext()
        ctx.mark_started()
        ctx.response_id = "test"
        ctx.model = "gpt-4"

        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"refusal": "I cannot "},
                }
            ]
        }
        self.converter.stream_response_from_provider(chunk, context=ctx)

        chunk2 = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"refusal": "help with that."},
                }
            ]
        }
        self.converter.stream_response_from_provider(chunk2, context=ctx)

        assert ctx.metadata.get("_refusal_text") == "I cannot help with that."

    def test_streaming_refusal_finish_reason(self):
        """Accumulated refusal sets finish_reason to refusal in IR."""
        ctx = StreamContext()
        ctx.mark_started()
        ctx.response_id = "test"
        ctx.model = "gpt-4"
        ctx.metadata["_refusal_text"] = "I cannot help."

        chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        events = self.converter.stream_response_from_provider(chunk, context=ctx)
        finish_events = [e for e in events if e.get("type") == "finish"]
        assert len(finish_events) == 1
        fe: dict = dict(finish_events[0])
        assert fe["finish_reason"]["reason"] == "refusal"
        assert (
            finish_events[0].get("provider_metadata", {}).get("refusal_text")
            == "I cannot help."
        )


class TestDeferredStreamEnd:
    """Tests for #838: deferred StreamEndEvent when upstream has no usage."""

    def setup_method(self):
        self.converter = ChatCompletionsConverter()

    def _make_started_ctx(self) -> StreamContext:
        ctx = StreamContext()
        ctx.mark_started()
        ctx.response_id = "chatcmpl-test"
        ctx.model = "gpt-4"
        return ctx

    def _feed_chunks(
        self, chunks: list[dict | None], ctx: StreamContext | None = None
    ) -> list[dict]:
        if ctx is None:
            ctx = self._make_started_ctx()
        all_events: list[dict] = []
        for chunk in chunks:
            events = cast(
                list[Any],
                self.converter.stream_response_from_provider(chunk, context=ctx),
            )
            all_events.extend(events)
        return all_events

    def test_deferred_when_no_usage(self):
        """finish_reason without usage defers StreamEndEvent."""
        ctx = self._make_started_ctx()
        chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=ctx),
        )
        types = [e["type"] for e in events]
        assert "finish" in types
        assert "stream_end" not in types
        assert ctx._stream_end_deferred is True
        assert ctx.is_ended is False

    def test_flushed_on_none_sentinel(self):
        """None sentinel flushes deferred StreamEndEvent."""
        ctx = self._make_started_ctx()
        # finish chunk without usage
        self.converter.stream_response_from_provider(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            context=ctx,
        )
        assert ctx._stream_end_deferred is True

        # EOF sentinel
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(None, context=ctx),
        )
        assert len(events) == 1
        assert events[0]["type"] == "stream_end"
        assert ctx.is_ended is True
        assert ctx._stream_end_deferred is False

    def test_flushed_on_next_chunk(self):
        """Deferred StreamEndEvent flushes on the next normal chunk."""
        ctx = self._make_started_ctx()
        # finish chunk without usage
        self.converter.stream_response_from_provider(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            context=ctx,
        )
        # next chunk (e.g. trailing data)
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider({"choices": []}, context=ctx),
        )
        types = [e["type"] for e in events]
        assert "stream_end" in types
        assert ctx.is_ended is True

    def test_not_deferred_when_usage_present(self):
        """finish_reason WITH usage emits StreamEndEvent immediately."""
        ctx = self._make_started_ctx()
        chunk = {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "total_tokens": 8,
            },
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=ctx),
        )
        types = [e["type"] for e in events]
        assert "stream_end" in types
        assert ctx.is_ended is True
        assert ctx._stream_end_deferred is False

    def test_deferred_then_usage_only_chunk(self):
        """finish without usage, then usage-only chunk (empty choices).

        The usage-only chunk should produce UsageEvent + StreamEndEvent,
        preserving the ordering: finish → usage → stream_end.
        """
        ctx = StreamContext()  # fresh context — not pre-started
        chunks: list[dict | None] = [
            # Start + content
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "gpt-4",
                "created": 1700000000,
                "choices": [{"index": 0, "delta": {"content": "ok"}}],
            },
            # Finish (no usage)
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            # Usage-only chunk (empty choices — OpenAI include_usage pattern)
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        ]
        events = self._feed_chunks(chunks, ctx)
        types = [e["type"] for e in events]

        assert "stream_start" in types
        assert "text_delta" in types
        assert "finish" in types
        assert "usage" in types
        assert "stream_end" in types

        # Ordering: finish before usage before stream_end
        finish_idx = types.index("finish")
        usage_idx = types.index("usage")
        end_idx = types.index("stream_end")
        assert finish_idx < usage_idx < end_idx

    def test_none_sentinel_no_deferred_is_noop(self):
        """None sentinel with no deferred state returns empty list."""
        ctx = self._make_started_ctx()
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(None, context=ctx),
        )
        assert events == []

    def test_none_sentinel_already_ended_is_noop(self):
        """None sentinel after stream already ended returns empty list."""
        ctx = self._make_started_ctx()
        ctx.mark_ended()
        ctx._stream_end_deferred = True  # shouldn't matter if already ended
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(None, context=ctx),
        )
        assert events == []

    def test_full_pipeline_no_usage(self):
        """Full OpenAI Chat → IR → Anthropic pipeline without usage.

        Verifies that message_delta (with stop_reason) and message_stop
        are present — the exact bug reported in #838.
        """
        from llm_rosetta.converters.llm.messages import MessagesConverter

        oc = ChatCompletionsConverter()
        ac = MessagesConverter()
        from_ctx = oc.create_stream_context()
        to_ctx = ac.create_stream_context()

        chunks: list[dict | None] = [
            {
                "id": "chatcmpl-abc",
                "object": "chat.completion.chunk",
                "model": "gpt-4",
                "created": 1700000000,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": ""}}
                ],
            },
            {"choices": [{"index": 0, "delta": {"content": "Hello"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            None,  # EOF sentinel
        ]

        anth_types: list[str] = []
        stop_reason = None
        for chunk in chunks:
            ir_events = oc.stream_response_from_provider(chunk, context=from_ctx)
            for ir_ev in ir_events:
                results = ac.stream_response_to_provider(ir_ev, context=to_ctx)
                if isinstance(results, dict):
                    results = [results] if results else []
                for r in results:
                    if not r:
                        continue
                    anth_types.append(r.get("type", "?"))
                    if r.get("type") == "message_delta":
                        d = r.get("delta", {})
                        if d.get("stop_reason"):
                            stop_reason = d["stop_reason"]

        assert "message_start" in anth_types
        assert "content_block_start" in anth_types
        assert "content_block_delta" in anth_types
        assert "content_block_stop" in anth_types
        assert "message_delta" in anth_types, "message_delta missing — #838 regression"
        assert "message_stop" in anth_types, "message_stop missing — #838 regression"
        assert stop_reason == "end_turn"


class TestIterStreamFromProvider:
    """Tests for BaseConverter.iter_stream_from_provider (#872)."""

    def setup_method(self):
        self.converter = ChatCompletionsConverter()

    def test_iter_stream_yields_all_events(self):
        """iter_stream_from_provider yields events from all chunks."""
        chunks = [
            {
                "id": "chatcmpl-abc",
                "object": "chat.completion.chunk",
                "model": "gpt-4",
                "created": 1700000000,
                "choices": [{"index": 0, "delta": {"content": "Hi"}}],
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        ctx = self.converter.create_stream_context()
        events = list(self.converter.iter_stream_from_provider(chunks, context=ctx))
        types = [e["type"] for e in events]
        assert "stream_start" in types
        assert "text_delta" in types
        assert "finish" in types
        assert "stream_end" in types

    def test_iter_stream_flushes_deferred_stream_end(self):
        """iter_stream_from_provider auto-flushes deferred StreamEndEvent."""
        chunks = [
            {
                "id": "chatcmpl-abc",
                "object": "chat.completion.chunk",
                "model": "gpt-4",
                "created": 1700000000,
                "choices": [{"index": 0, "delta": {"content": "ok"}}],
            },
            # Finish without usage — defers StreamEndEvent
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            # No usage-only chunk follows — iter_stream flushes via None
        ]
        ctx = self.converter.create_stream_context()
        events = list(self.converter.iter_stream_from_provider(chunks, context=ctx))
        types = [e["type"] for e in events]
        assert "stream_end" in types
        assert ctx.is_ended is True

    def test_iter_stream_without_context(self):
        """The iterator supplies a context of its own.

        A caller that passes none still gets the lifecycle events and the
        cross-chunk memory a context provides: the terminal reason of a turn
        is decided from the calls the stream opened, so the iterator must not
        answer differently from the pipeline (``#1601``).
        """
        chunks = [
            {
                "id": "chatcmpl-abc",
                "object": "chat.completion.chunk",
                "model": "gpt-4",
                "created": 1700000000,
                "choices": [{"index": 0, "delta": {"content": "Hi"}}],
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        events = list(self.converter.iter_stream_from_provider(chunks))
        types = [e["type"] for e in events]
        assert "stream_start" in types
        assert "text_delta" in types
        assert "finish" in types
        assert "stream_end" in types

    def test_iter_stream_safe_for_converters_without_none_support(self):
        """iter_stream_from_provider gracefully handles converters that reject None."""
        from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter

        gc = GoogleGenerateConverter()
        chunks = [
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "ok"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 6,
                },
            },
        ]
        ctx = gc.create_stream_context()
        # Should not raise even though GoogleGenerateConverter
        # doesn't support None sentinel
        events = list(gc.iter_stream_from_provider(chunks, context=ctx))
        types = [e["type"] for e in events]
        assert "finish" in types
        assert len(events) > 0


def test_a_conflicting_tool_id_is_recorded_in_the_warning_sink():
    """The fragment is rerouted, and the caller can see that it was."""
    converter = ChatCompletionsConverter()
    context = StreamContext()
    converter.stream_response_from_provider(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_a",
                                "type": "function",
                                "index": 0,
                                "function": {"name": "f", "arguments": ""},
                            }
                        ]
                    },
                }
            ]
        },
        context,
    )

    converter.stream_response_from_provider(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_b",
                                "type": "function",
                                "index": 0,
                                "function": {"arguments": "{}"},
                            }
                        ]
                    },
                }
            ]
        },
        context,
    )

    assert any(
        "Conflicting Chat Completions tool IDs" in str(w) for w in context.warnings
    )
