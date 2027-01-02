"""
Google GenAI stream converter unit tests.
"""

import json
from typing import Any, cast

import pytest

from llm_rosetta.ir.context import StreamContext
from llm_rosetta.converters.base.errors import UnrepresentableFinishReason
from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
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
        self.converter = GoogleGenerateConverter()

    # --- Text delta ---

    def test_text_delta(self):
        """Text part produces TextDeltaEvent."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello"}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == "Hello"
        assert events[0]["choice_index"] == 0

    GROUNDING: dict[str, Any] = {
        "groundingChunks": [
            {"web": {"uri": "https://example.com", "title": "Example"}}
        ],
        "groundingSupports": [
            {"segment": {"startIndex": 0, "endIndex": 6}, "groundingChunkIndices": [0]}
        ],
    }

    @staticmethod
    def _citation_events(events: list[Any]) -> list[dict[str, Any]]:
        return [e for e in events if e["type"] == "citation_delta"]

    @staticmethod
    def _search_metadata(event: Any) -> dict[str, Any]:
        return (event.get("provider_metadata") or {}).get("google", {})

    def test_grounding_metadata_on_final_chunk_becomes_a_citation_delta(self):
        """A citation rides its own event, where Google reported it."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "Answer"}]},
                    "finishReason": "STOP",
                    "groundingMetadata": self.GROUNDING,
                }
            ]
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, StreamContext()),
        )
        deltas = self._citation_events(events)
        assert len(deltas) == 1
        citation = deltas[0]["citation"]
        assert citation["citation_type"] == "url_citation"
        assert citation["url"] == "https://example.com"
        assert (citation["start_index"], citation["end_index"]) == (0, 6)
        # The answer and its citation cross the IR separately, once each.
        assert [e["text"] for e in events if e["type"] == "text_delta"] == ["Answer"]

    def test_terminal_candidates_keep_their_own_text_and_finish(self):
        chunk = {
            "responseId": "r",
            "modelVersion": "m",
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "A"}]},
                    "finishReason": "STOP",
                },
                {
                    "index": 1,
                    "content": {"role": "model", "parts": [{"text": "B"}]},
                    "finishReason": "MAX_TOKENS",
                },
            ],
        }
        from_ctx = StreamContext()
        to_ctx = StreamContext()
        events = self.converter.stream_response_from_provider(chunk, from_ctx)
        assert [
            (event["choice_index"], event["finish_reason"]["reason"])
            for event in events
            if event["type"] == "finish"
        ] == [(0, "stop"), (1, "length")]

        output = []
        for event in events:
            written = self.converter.stream_response_to_provider(event, to_ctx)
            output.extend(written if isinstance(written, list) else [written])
        finishes = [chunk for chunk in output if chunk]
        assert [
            (
                chunk["candidates"][0]["index"],
                chunk["candidates"][0]["content"]["parts"][0]["text"],
                chunk["candidates"][0]["finishReason"],
            )
            for chunk in finishes
        ] == [(0, "A", "STOP"), (1, "B", "MAX_TOKENS")]

    def test_staggered_candidate_finishes_end_the_stream_once(self):
        context = StreamContext()
        first = self.converter.stream_response_from_provider(
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {"parts": [{"text": "A"}]},
                        "finishReason": "STOP",
                    },
                    {"index": 1, "content": {"parts": [{"text": "B"}]}},
                ]
            },
            context,
        )
        assert not [event for event in first if event["type"] == "stream_end"]
        second = self.converter.stream_response_from_provider(
            {
                "candidates": [
                    {
                        "index": 1,
                        "content": {"parts": [{"text": "C"}]},
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {"totalTokenCount": 3},
            },
            context,
        )
        assert [event["type"] for event in second].count("stream_end") == 1
        assert context.is_ended

    def test_eof_rejects_a_candidate_that_never_finished(self):
        context = StreamContext()
        self.converter.stream_response_from_provider(
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {"parts": [{"text": "A"}]},
                        "finishReason": "STOP",
                    },
                    {"index": 1, "content": {"parts": [{"text": "B"}]}},
                ]
            },
            context,
        )
        context._stream_end_deferred = True
        with pytest.raises(ValueError, match="every choice finished"):
            self.converter.stream_response_from_provider(None, context)
        assert not context.is_ended

    def test_search_metadata_rides_the_finish_event(self):
        """Queries and the rendered entry point are not citations.

        They describe the search the turn ran, so they are held until the finish
        event rather than repeated on every source.
        """
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finishReason": "STOP",
                    "groundingMetadata": {
                        **self.GROUNDING,
                        "webSearchQueries": ["population of Tokyo"],
                        "searchEntryPoint": {"renderedContent": "<style>x</style>"},
                    },
                }
            ]
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, StreamContext()),
        )
        finish = next(event for event in events if event["type"] == "finish")
        search = self._search_metadata(finish)
        assert search["web_search_queries"] == ["population of Tokyo"]
        assert search["search_entry_point"] == {"rendered_content": "<style>x</style>"}
        # And no citation carries it (they only record which chunk wrapper
        # their source came from).
        for delta in self._citation_events(events):
            assert set(delta["citation"].get("provider_metadata", {})) <= {"google"}
            assert "web_search_queries" not in str(delta["citation"])

    def test_citation_arrives_before_the_finish(self):
        """Grounding on an earlier chunk is emitted there, not deferred."""
        context = StreamContext()
        first = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "Answer"}]},
                    "groundingMetadata": self.GROUNDING,
                }
            ]
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(first, context)
        )
        assert len(self._citation_events(events)) == 1
        assert not [e for e in events if e["type"] == "finish"]

        last = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finishReason": "STOP",
                }
            ]
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(last, context)
        )
        assert self._citation_events(events) == []

    def test_grounding_never_invents_a_text_delta(self):
        """A search followed by a client tool call produces no text at all."""
        context = StreamContext()
        searched = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_weather",
                                    "args": {"city": "SF"},
                                }
                            }
                        ],
                    },
                    "groundingMetadata": self.GROUNDING,
                }
            ]
        }
        events = cast(
            list[Any], self.converter.stream_response_from_provider(searched, context)
        )
        assert not [e for e in events if e["type"] == "text_delta"]
        assert len(self._citation_events(events)) == 1

    def test_grounding_reported_on_two_chunks_is_not_duplicated(self):
        """Google may repeat the same metadata; the source is emitted once."""
        context = StreamContext()
        events: list[Any] = []
        for text in ("A", "B"):
            repeated = {
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": text}]},
                        "groundingMetadata": self.GROUNDING,
                    }
                ]
            }
            events += cast(
                list[Any],
                self.converter.stream_response_from_provider(repeated, context),
            )
        deltas = self._citation_events(events)
        assert [d["citation"]["url"] for d in deltas] == ["https://example.com"]

    def test_two_different_sources_are_both_kept(self):
        """Dedupe is by source and span, not by "we already saw grounding"."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "Answer"}]},
                    "groundingMetadata": {
                        "groundingChunks": [
                            {"web": {"uri": "https://a.example", "title": "A"}},
                            {"web": {"uri": "https://b.example", "title": "B"}},
                        ],
                        "groundingSupports": [
                            {
                                "segment": {"startIndex": 0, "endIndex": 3},
                                "groundingChunkIndices": [0, 1],
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, StreamContext()),
        )
        assert [d["citation"]["url"] for d in self._citation_events(events)] == [
            "https://a.example",
            "https://b.example",
        ]

    def test_text_delta_empty_string(self):
        """Empty text part still produces TextDeltaEvent."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": ""}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == ""

    def test_text_delta_choice_index(self):
        """Choice index is preserved from candidate index."""
        chunk = {
            "candidates": [
                {
                    "index": 1,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hi"}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert events[0]["choice_index"] == 1

    # --- Reasoning delta (thought) ---

    def test_thought_text_delta(self):
        """Text part with thought: true produces ReasoningDeltaEvent."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Let me think...", "thought": True}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "reasoning_delta"
        assert events[0]["reasoning"] == "Let me think..."
        assert events[0]["choice_index"] == 0

    def test_thought_false_is_text(self):
        """Text part with thought: false produces TextDeltaEvent."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "regular text", "thought": False}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"

    # --- Tool call (functionCall) ---

    def test_function_call_produces_start_and_delta(self):
        """functionCall part produces both ToolCallStartEvent and ToolCallDeltaEvent."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": "get_weather",
                                    "args": {"city": "NYC"},
                                }
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        types = [e["type"] for e in events]
        assert "tool_call_start" in types
        assert "tool_call_delta" in types

        start = [e for e in events if e["type"] == "tool_call_start"][0]
        assert start["tool_name"] == "get_weather"
        assert start["tool_call_id"].startswith("call_")

        delta = [e for e in events if e["type"] == "tool_call_delta"][0]
        args = json.loads(delta["arguments_delta"])
        assert args == {"city": "NYC"}

    def test_function_call_camel_case(self):
        """functionCall (camelCase) key is also handled."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "search",
                                    "args": {"q": "test"},
                                }
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        start_events = [e for e in events if e["type"] == "tool_call_start"]
        assert len(start_events) == 1
        assert start_events[0]["tool_name"] == "search"

    def test_function_call_with_id(self):
        """functionCall with explicit id uses that id."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "id": "custom_id",
                                    "name": "func",
                                    "args": {},
                                }
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        start = [e for e in events if e["type"] == "tool_call_start"][0]
        assert start["tool_call_id"] == "custom_id"

    def test_function_call_empty_args(self):
        """functionCall with empty args produces valid JSON."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": "no_args_func",
                                    "args": {},
                                }
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        delta = [e for e in events if e["type"] == "tool_call_delta"][0]
        assert json.loads(delta["arguments_delta"]) == {}

    # --- Finish event ---

    def test_finish_stop(self):
        """finish_reason STOP maps to 'stop'."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "STOP",
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert len(finish_events) == 1
        assert finish_events[0]["finish_reason"]["reason"] == "stop"

    def test_finish_max_tokens(self):
        """finish_reason MAX_TOKENS maps to 'length'."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "MAX_TOKENS",
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "length"

    def test_finish_safety(self):
        """finish_reason SAFETY maps to 'content_filter'."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "SAFETY",
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "content_filter"

    def test_finish_recitation(self):
        """finish_reason RECITATION maps to 'content_filter'."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "RECITATION",
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "content_filter"

    def test_finish_malformed_function_call(self):
        """finish_reason MALFORMED_FUNCTION_CALL maps to 'error'."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "MALFORMED_FUNCTION_CALL",
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "error"

    def test_finish_other(self):
        """finish_reason OTHER maps to 'error'."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "OTHER",
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        finish_events = [e for e in events if e["type"] == "finish"]
        assert finish_events[0]["finish_reason"]["reason"] == "error"

    # --- Usage event ---

    def test_usage_metadata(self):
        """usage_metadata produces UsageEvent."""
        chunk = {
            "candidates": [],
            "usage_metadata": {
                "prompt_token_count": 10,
                "candidates_token_count": 5,
                "total_token_count": 15,
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "usage"
        assert events[0]["usage"]["prompt_tokens"] == 10
        assert events[0]["usage"]["completion_tokens"] == 5
        assert events[0]["usage"]["total_tokens"] == 15

    def test_usage_with_reasoning_tokens(self):
        """usage_metadata with thoughts_token_count includes reasoning_tokens."""
        chunk = {
            "candidates": [],
            "usage_metadata": {
                "prompt_token_count": 10,
                "candidates_token_count": 20,
                "total_token_count": 30,
                "thoughts_token_count": 8,
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert events[0]["usage"]["reasoning_tokens"] == 8

    # --- Empty / irrelevant ---

    def test_empty_candidates(self):
        """Chunk with empty candidates and no usage produces no events."""
        chunk = {"candidates": []}
        events = self.converter.stream_response_from_provider(chunk)
        assert events == []

    def test_empty_parts(self):
        """Candidate with empty parts and no finish_reason produces no events."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                }
            ]
        }
        events = self.converter.stream_response_from_provider(chunk)
        assert events == []

    def test_text_none_not_emitted(self):
        """Part with text: None should NOT produce an event."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": None}],
                    },
                }
            ]
        }
        events = self.converter.stream_response_from_provider(chunk)
        assert events == []

    # --- SDK object normalization ---

    def test_normalize_sdk_object(self):
        """SDK objects with model_dump() are normalized."""

        class MockChunk:
            def model_dump(self):
                return {
                    "candidates": [
                        {
                            "index": 0,
                            "content": {
                                "role": "model",
                                "parts": [{"text": "sdk"}],
                            },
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

    def test_normalize_tuple(self):
        """Tuple input is unwrapped (first element)."""
        inner = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "tuple"}],
                    },
                }
            ]
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                cast(dict[str, Any], (inner,))
            ),
        )
        assert len(events) == 1
        assert events[0]["text"] == "tuple"


class TestStreamResponseToProvider:
    """Tests for stream_response_to_provider."""

    def setup_method(self):
        self.converter = GoogleGenerateConverter()

    def test_text_delta(self):
        """TextDeltaEvent → Google chunk."""
        event = cast(
            TextDeltaEvent,
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        candidate = result["candidates"][0]
        assert candidate["index"] == 0
        assert candidate["content"]["role"] == "model"
        assert candidate["content"]["parts"][0]["text"] == "Hello"

    def test_reasoning_delta(self):
        """ReasoningDeltaEvent → Google chunk with thought: true."""
        event = cast(
            ReasoningDeltaEvent,
            {
                "type": "reasoning_delta",
                "reasoning": "thinking...",
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        part = result["candidates"][0]["content"]["parts"][0]
        assert part["thought"] is True
        assert part["text"] == "thinking..."

    def test_tool_call_start(self):
        """ToolCallStartEvent → empty dict (deferred to delta)."""
        ctx = StreamContext()
        event = cast(
            ToolCallStartEvent,
            {
                "type": "tool_call_start",
                "tool_call_id": "call_1",
                "tool_name": "search",
                "choice_index": 0,
            },
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        # tool_call_start stores name in context, emits nothing
        assert result == {}
        assert ctx.get_tool_name("call_1") == "search"

    def test_tool_call_delta_accumulates(self):
        """ToolCallDeltaEvent accumulates args in context, emits nothing."""
        ctx = StreamContext()
        ctx.register_tool_call("call_1", "search")
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_1",
                "arguments_delta": '{"q": ',
                "choice_index": 0,
            },
        )
        result = self.converter.stream_response_to_provider(event, context=ctx)
        assert result == {}
        # Args accumulated in context
        assert ctx.get_tool_call_args("call_1") == '{"q": '

        # Second delta
        event2 = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_1",
                "arguments_delta": '"test"}',
                "choice_index": 0,
            },
        )
        result2 = self.converter.stream_response_to_provider(event2, context=ctx)
        assert result2 == {}
        assert ctx.get_tool_call_args("call_1") == '{"q": "test"}'

    def test_finish_emits_accumulated_tool_calls(self):
        """FinishEvent merges accumulated tool_calls into finish chunk.

        Tool call parts are included in the finish candidate's content
        parts, matching Google's native format where functionCall and
        finishReason appear in the same chunk.
        """
        ctx = StreamContext()
        ctx.register_tool_call("call_1", "search")
        ctx.append_tool_call_args("call_1", '{"q": "test"}')

        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "tool_calls"},
                "choice_index": 0,
            },
        )
        result = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event, context=ctx),
        )
        # Tool calls merged into the single finish chunk.
        assert len(result) == 1
        candidate = result[0]["candidates"][0]
        fc = candidate["content"]["parts"][0]["functionCall"]
        assert fc["name"] == "search"
        assert fc["args"] == {"q": "test"}
        assert candidate["finishReason"] == "STOP"

    def test_finish_event_stop(self):
        """FinishEvent with 'stop' → [finish_chunk] with STOP."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "stop"},
                "choice_index": 0,
            },
        )
        result = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event),
        )
        assert len(result) == 1
        assert result[-1]["candidates"][0]["finishReason"] == "STOP"

    def test_finish_event_length(self):
        """FinishEvent with 'length' → [finish_chunk] with MAX_TOKENS."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "length"},
                "choice_index": 0,
            },
        )
        result = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event),
        )
        assert result[-1]["candidates"][0]["finishReason"] == "MAX_TOKENS"

    def test_finish_event_content_filter(self):
        """FinishEvent with 'content_filter' → [finish_chunk] with SAFETY."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "content_filter"},
                "choice_index": 0,
            },
        )
        result = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event),
        )
        assert result[-1]["candidates"][0]["finishReason"] == "SAFETY"

    def test_finish_event_error_without_a_google_word_raises(self):
        """A failure the source was not Google for has no Google reason (#1234)."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "error"},
                "choice_index": 0,
                "provider_metadata": {"responses_error": {"type": "server_error"}},
            },
        )
        with pytest.raises(UnrepresentableFinishReason) as raised:
            self.converter.stream_response_to_provider(event)
        assert raised.value.reason == "error"

    def test_finish_event_error_restores_the_google_word(self):
        """Google's own odd stop keeps the word the reader recorded."""
        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "error"},
                "choice_index": 0,
                "provider_metadata": {
                    "_native_finish_reason": {
                        "base": "google_generate",
                        "reason": "MALFORMED_FUNCTION_CALL",
                    }
                },
            },
        )
        result = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event),
        )
        assert result[-1]["candidates"][0]["finishReason"] == "MALFORMED_FUNCTION_CALL"

    def test_usage_event(self):
        """UsageEvent → Google usage_metadata."""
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
        assert result["usageMetadata"]["promptTokenCount"] == 10
        assert result["usageMetadata"]["candidatesTokenCount"] == 5
        assert result["usageMetadata"]["totalTokenCount"] == 15

    def test_usage_event_with_reasoning_tokens(self):
        """UsageEvent with reasoning_tokens includes thoughts_token_count."""
        event = cast(
            UsageEvent,
            {
                "type": "usage",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                    "reasoning_tokens": 8,
                },
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["usageMetadata"]["thoughtsTokenCount"] == 8

    def test_unknown_event_type(self):
        """Unknown event type returns empty dict."""
        event = cast(TextDeltaEvent, {"type": "unknown_event"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_default_choice_index(self):
        """Default choice_index is 0 when not specified."""
        event = cast(TextDeltaEvent, {"type": "text_delta", "text": "Hi"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result["candidates"][0]["index"] == 0


class TestStreamRoundTrip:
    """Round-trip tests: provider → IR → provider."""

    def setup_method(self):
        self.converter = GoogleGenerateConverter()

    def test_text_delta_round_trip(self):
        """Text delta round-trip preserves content."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello"}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["candidates"][0]["content"]["parts"][0]["text"] == "Hello"

    def test_reasoning_delta_round_trip(self):
        """Reasoning delta round-trip preserves content."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "step 1", "thought": True}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        part = restored["candidates"][0]["content"]["parts"][0]
        assert part["text"] == "step 1"
        assert part["thought"] is True

    def test_finish_round_trip(self):
        """Finish event round-trip preserves reason mapping."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "STOP",
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        finish = [e for e in events if e["type"] == "finish"][0]
        restored = cast(
            list[dict[str, Any]], self.converter.stream_response_to_provider(finish)
        )
        assert restored[-1]["candidates"][0]["finishReason"] == "STOP"

    def test_usage_round_trip(self):
        """Usage event round-trip preserves token counts."""
        chunk = {
            "candidates": [],
            "usage_metadata": {
                "prompt_token_count": 20,
                "candidates_token_count": 10,
                "total_token_count": 30,
            },
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        assert restored["usageMetadata"]["totalTokenCount"] == 30

    def test_full_stream_round_trip_no_inflation(self):
        """Full stream round-trip produces same event count (3→3)."""
        input_events = [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Hello"}],
                            "role": "model",
                        },
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-2.0-flash",
            },
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": " world!"}],
                            "role": "model",
                        },
                        "index": 0,
                    }
                ],
            },
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": ""}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 17,
                },
                "modelVersion": "gemini-2.0-flash",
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

        assert len(output_events) == 3
        # text, text, finish+usage
        assert (
            output_events[0]["candidates"][0]["content"]["parts"][0]["text"] == "Hello"
        )
        assert (
            output_events[1]["candidates"][0]["content"]["parts"][0]["text"]
            == " world!"
        )
        assert output_events[2]["candidates"][0]["finishReason"] == "STOP"
        assert output_events[2]["usageMetadata"]["totalTokenCount"] == 17


class TestStreamResponseFromProviderWithContext:
    """Tests for stream_response_from_provider with StreamContext."""

    def setup_method(self):
        self.converter = GoogleGenerateConverter()

    def test_first_chunk_emits_stream_start(self):
        """First chunk with context emits StreamStartEvent."""
        context = StreamContext()
        chunk = {
            "model_version": "gemini-2.0-flash",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello"}],
                    },
                }
            ],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=context),
        )
        assert events[0]["type"] == "stream_start"
        assert events[0]["response_id"] == ""
        assert events[0]["model"] == "gemini-2.0-flash"
        assert context.is_started
        # Text delta should follow
        assert events[1]["type"] == "text_delta"
        assert events[1]["text"] == "Hello"

    def test_stream_start_with_response_id(self):
        """StreamStartEvent captures response_id from chunk."""
        context = StreamContext()
        chunk = {
            "response_id": "resp_abc123",
            "model_version": "gemini-2.0-flash",
            "candidates": [],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=context),
        )
        assert events[0]["type"] == "stream_start"
        assert events[0]["response_id"] == "resp_abc123"
        assert context.response_id == "resp_abc123"
        assert context.model == "gemini-2.0-flash"

    def test_stream_start_only_on_first_chunk(self):
        """StreamStartEvent is only emitted for the first chunk."""
        context = StreamContext()
        chunk1 = {
            "model_version": "gemini-2.0-flash",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello"}],
                    },
                }
            ],
        }
        chunk2 = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": " world"}],
                    },
                }
            ],
        }
        events1 = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk1, context=context),
        )
        events2 = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk2, context=context),
        )
        assert any(e["type"] == "stream_start" for e in events1)
        assert not any(e["type"] == "stream_start" for e in events2)

    def test_finish_reason_emits_stream_end(self):
        """Chunk with finish_reason emits StreamEndEvent when context provided."""
        context = StreamContext()
        # First chunk to start the stream
        chunk1 = {
            "model_version": "gemini-2.0-flash",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hi"}],
                    },
                }
            ],
        }
        self.converter.stream_response_from_provider(chunk1, context=context)

        # Final chunk with finish_reason
        chunk2 = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "STOP",
                }
            ],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk2, context=context),
        )
        types = [e["type"] for e in events]
        assert "finish" in types
        # The end waits for the ``usageMetadata`` chunk Google sends after the
        # one carrying ``finishReason``: ending here put ``usage`` behind
        # ``stream_end`` and a target dialect stopped reading before it.
        assert "stream_end" not in types
        assert not context.is_ended

        flushed = cast(
            list[Any],
            self.converter.stream_response_from_provider(None, context=context),
        )
        assert [e["type"] for e in flushed] == ["stream_end"]
        assert context.is_ended

    def test_a_usage_chunk_closes_the_stream_it_was_waited_for(self):
        """The usage chunk ends the stream, after the usage event."""
        context = StreamContext()
        self.converter.stream_response_from_provider(
            {
                "model_version": "gemini-2.0-flash",
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "Hi"}]},
                        "finish_reason": "STOP",
                    }
                ],
            },
            context=context,
        )
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                {"usage_metadata": {"prompt_token_count": 1}}, context=context
            ),
        )
        types = [e["type"] for e in events]
        assert types.index("usage") < types.index("stream_end")
        assert context.is_ended

    def test_no_stream_end_without_finish_reason(self):
        """No StreamEndEvent when chunk has no finish_reason."""
        context = StreamContext()
        chunk = {
            "model_version": "gemini-2.0-flash",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "partial"}],
                    },
                }
            ],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=context),
        )
        assert not any(e["type"] == "stream_end" for e in events)
        assert not context.is_ended

    def test_tool_call_registered_in_context(self):
        """Tool calls are registered in context."""
        context = StreamContext()
        chunk = {
            "model_version": "gemini-2.0-flash",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": "get_weather",
                                    "args": {"city": "NYC"},
                                }
                            }
                        ],
                    },
                }
            ],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=context),
        )
        start = [e for e in events if e["type"] == "tool_call_start"][0]
        tool_call_id = start["tool_call_id"]
        assert context.get_tool_name(tool_call_id) == "get_weather"

    def test_parallel_tool_calls_get_distinct_tool_call_index(self):
        """Multiple function calls in one chunk get distinct tool_call_index."""
        context = StreamContext()
        chunk = {
            "model_version": "gemini-2.0-flash",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_weather",
                                    "args": {"city": "NYC"},
                                }
                            },
                            {
                                "functionCall": {
                                    "name": "get_time",
                                    "args": {"tz": "EST"},
                                }
                            },
                        ],
                    },
                }
            ],
        }
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(chunk, context=context),
        )
        starts = [e for e in events if e["type"] == "tool_call_start"]
        deltas = [e for e in events if e["type"] == "tool_call_delta"]
        assert len(starts) == 2
        assert starts[0]["tool_call_index"] == 0
        assert starts[1]["tool_call_index"] == 1
        assert len(deltas) == 2
        assert deltas[0]["tool_call_index"] == 0
        assert deltas[1]["tool_call_index"] == 1

    def test_without_context_no_lifecycle_events(self):
        """Without context, no StreamStartEvent or StreamEndEvent."""
        chunk = {
            "model_version": "gemini-2.0-flash",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello"}],
                    },
                    "finish_reason": "STOP",
                }
            ],
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        types = [e["type"] for e in events]
        assert "stream_start" not in types
        assert "stream_end" not in types
        # Original events should still be present
        assert "text_delta" in types
        assert "finish" in types

    def test_without_context_tool_call_still_works(self):
        """Without context, tool calls still produce start+delta events."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": "search",
                                    "args": {"q": "test"},
                                }
                            }
                        ],
                    },
                }
            ],
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        types = [e["type"] for e in events]
        assert "tool_call_start" in types
        assert "tool_call_delta" in types


class TestStreamResponseToProviderWithContext:
    """Tests for stream_response_to_provider with StreamContext."""

    def setup_method(self):
        self.converter = GoogleGenerateConverter()

    def test_stream_start_produces_initial_chunk(self):
        """StreamStartEvent returns empty dict (no SDK-visible chunk)."""
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_123",
                "model": "gemini-2.0-flash",
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_stream_start_stores_context(self):
        """StreamStartEvent stores metadata in context."""
        context = StreamContext()
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_123",
                "model": "gemini-2.0-flash",
            },
        )
        self.converter.stream_response_to_provider(event, context=context)
        assert context.response_id == "resp_123"
        assert context.model == "gemini-2.0-flash"
        assert context.is_started

    def test_stream_end_returns_empty_dict(self):
        """StreamEndEvent returns empty dict."""
        event = cast(StreamEndEvent, {"type": "stream_end"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_stream_end_marks_context_ended(self):
        """StreamEndEvent marks context as ended."""
        context = StreamContext()
        context.mark_started()
        event = cast(StreamEndEvent, {"type": "stream_end"})
        self.converter.stream_response_to_provider(event, context=context)
        assert context.is_ended

    def test_content_block_start_returns_empty_dict(self):
        """ContentBlockStartEvent returns empty dict."""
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

    def test_content_block_end_returns_empty_dict(self):
        """ContentBlockEndEvent returns empty dict."""
        event = cast(
            ContentBlockEndEvent,
            {
                "type": "content_block_end",
                "block_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_tool_call_delta_with_context_accumulates(self):
        """tool_call_delta with context accumulates args, emits nothing."""
        context = StreamContext()
        context.register_tool_call("call_1", "get_weather")

        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_1",
                "arguments_delta": '{"city": "NYC"}',
                "choice_index": 0,
            },
        )
        result = self.converter.stream_response_to_provider(event, context=context)
        assert result == {}
        assert context.get_tool_call_args("call_1") == '{"city": "NYC"}'

    def test_tool_call_delta_without_context_emits_nothing(self):
        """tool_call_delta without context emits nothing (no accumulation)."""
        event = cast(
            ToolCallDeltaEvent,
            {
                "type": "tool_call_delta",
                "tool_call_id": "call_1",
                "arguments_delta": '{"city": "NYC"}',
                "choice_index": 0,
            },
        )
        result = self.converter.stream_response_to_provider(event)
        assert result == {}

    def test_finish_flushes_tool_calls_from_context(self):
        """FinishEvent merges accumulated tool calls into finish chunk."""
        context = StreamContext()
        context.register_tool_call("call_1", "get_weather")
        context.append_tool_call_args("call_1", '{"city": "NYC"}')

        event = cast(
            FinishEvent,
            {
                "type": "finish",
                "finish_reason": {"reason": "tool_calls"},
                "choice_index": 0,
            },
        )
        result = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(event, context=context),
        )
        assert len(result) == 1
        candidate = result[0]["candidates"][0]
        fc = candidate["content"]["parts"][0]["functionCall"]
        assert fc["name"] == "get_weather"
        assert fc["args"] == {"city": "NYC"}
        assert candidate["finishReason"] == "STOP"

    def test_stream_start_without_context(self):
        """StreamStartEvent without context returns empty dict."""
        event = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_123",
                "model": "gemini-2.0-flash",
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_stream_end_without_context(self):
        """StreamEndEvent without context returns empty dict."""
        event = cast(StreamEndEvent, {"type": "stream_end"})
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        assert result == {}

    def test_text_delta_includes_response_id_and_model_version(self):
        """Text delta chunks include responseId and modelVersion from context."""
        context = StreamContext()
        start = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_abc",
                "model": "gemini-3.5-flash",
            },
        )
        self.converter.stream_response_to_provider(start, context=context)

        delta = cast(
            TextDeltaEvent,
            {"type": "text_delta", "text": "Hello", "choice_index": 0},
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(delta, context=context),
        )
        assert result["responseId"] == "resp_abc"
        assert result["modelVersion"] == "gemini-3.5-flash"
        assert result["candidates"][0]["content"]["parts"][0]["text"] == "Hello"

    def test_reasoning_delta_includes_response_id_and_model_version(self):
        """Reasoning delta chunks include responseId and modelVersion."""
        context = StreamContext()
        start = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_xyz",
                "model": "gemini-2.5-flash",
            },
        )
        self.converter.stream_response_to_provider(start, context=context)

        delta = cast(
            ReasoningDeltaEvent,
            {"type": "reasoning_delta", "reasoning": "Let me think", "choice_index": 0},
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(delta, context=context),
        )
        assert result["responseId"] == "resp_xyz"
        assert result["modelVersion"] == "gemini-2.5-flash"

    def test_finish_chunk_includes_response_id_and_model_version(self):
        """Finish chunk includes responseId and modelVersion."""
        context = StreamContext()
        start = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "resp_fin",
                "model": "gemini-3.5-flash",
            },
        )
        self.converter.stream_response_to_provider(start, context=context)

        finish = cast(
            FinishEvent,
            {"type": "finish", "finish_reason": {"reason": "stop"}, "choice_index": 0},
        )
        results = self.converter.stream_response_to_provider(finish, context=context)
        # _handle_ir_finish_to_p returns a list
        assert isinstance(results, list)
        chunk = results[0]
        assert chunk["responseId"] == "resp_fin"
        assert chunk["modelVersion"] == "gemini-3.5-flash"

    def test_cross_format_stream_carries_metadata(self):
        """IR from another provider (OpenAI) → Google streaming includes metadata."""
        context = StreamContext()
        # Simulate IR stream events that originated from an OpenAI response
        start = cast(
            StreamStartEvent,
            {
                "type": "stream_start",
                "response_id": "chatcmpl-abc123",
                "model": "gpt-4o",
            },
        )
        self.converter.stream_response_to_provider(start, context=context)

        delta = cast(
            TextDeltaEvent,
            {"type": "text_delta", "text": "Hi there", "choice_index": 0},
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(delta, context=context),
        )
        # Cross-format: responseId/modelVersion come from the original provider
        assert result["responseId"] == "chatcmpl-abc123"
        assert result["modelVersion"] == "gpt-4o"
        assert result["candidates"][0]["content"]["parts"][0]["text"] == "Hi there"

    def test_stream_end_flushes_pending_usage(self):
        """Usage buffered after finish is emitted on stream_end."""
        context = StreamContext()
        self.converter.stream_response_to_provider(
            cast(
                StreamStartEvent,
                {"type": "stream_start", "response_id": "resp_u", "model": "gemini-x"},
            ),
            context=context,
        )
        # Finish without usage (usage hasn't arrived yet)
        self.converter.stream_response_to_provider(
            cast(
                FinishEvent,
                {
                    "type": "finish",
                    "finish_reason": {"reason": "stop"},
                    "choice_index": 0,
                },
            ),
            context=context,
        )
        # Usage arrives late (cross-format: OpenAI sends it after finish)
        self.converter.stream_response_to_provider(
            cast(
                UsageEvent,
                {
                    "type": "usage",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                        "reasoning_tokens": 3,
                    },
                },
            ),
            context=context,
        )
        # stream_end should flush the buffered usage
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(StreamEndEvent, {"type": "stream_end"}),
                context=context,
            ),
        )
        assert result["usageMetadata"]["promptTokenCount"] == 10
        assert result["usageMetadata"]["candidatesTokenCount"] == 5
        assert result["usageMetadata"]["totalTokenCount"] == 15
        assert result["usageMetadata"]["thoughtsTokenCount"] == 3
        assert result["responseId"] == "resp_u"
        assert result["modelVersion"] == "gemini-x"
        assert context.pending_usage is None

    def test_stream_end_no_usage_returns_empty(self):
        """stream_end without pending usage returns empty dict."""
        context = StreamContext()
        self.converter.stream_response_to_provider(
            cast(
                StreamStartEvent,
                {"type": "stream_start", "response_id": "r", "model": "m"},
            ),
            context=context,
        )
        result = cast(
            dict[str, Any],
            self.converter.stream_response_to_provider(
                cast(StreamEndEvent, {"type": "stream_end"}),
                context=context,
            ),
        )
        assert result == {}


class TestStreamThoughtSignature:
    """Thought-signature capture and emission on the streaming paths (#939).

    Google returns a thinking turn's signature on its own part, where the empty
    ``text`` is a placeholder for the signature rather than content.  The
    signature cannot ride on a text delta -- ``TextDeltaEvent`` has no opaque
    slot -- so it travels on a signature-only reasoning delta.
    """

    def setup_method(self):
        self.converter = GoogleGenerateConverter()

    def _signature_part(self, signature: str, key: str = "thoughtSignature"):
        return {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "", key: signature}],
                    },
                }
            ]
        }

    # --- inbound ---

    def test_signature_only_part_produces_reasoning_delta(self):
        """Trailing signature part becomes a signature-only reasoning delta."""
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                self._signature_part("sig-abc")
            ),
        )
        assert len(events) == 1
        assert events[0]["type"] == "reasoning_delta"
        assert events[0]["reasoning"] == ""
        assert events[0]["signature"] == "sig-abc"
        assert events[0]["choice_index"] == 0
        assert (
            events[0]["provider_metadata"]["google"]["thought_signature"] == "sig-abc"
        )
        assert (
            events[0]["provider_metadata"]["_opaque_origin"]["signature"]
            == "google_generate"
        )

    def test_signature_only_part_emits_no_empty_text_delta(self):
        """The placeholder empty text does not leak out as a text delta."""
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                self._signature_part("sig-abc")
            ),
        )
        assert [e for e in events if e["type"] == "text_delta"] == []

    def test_snake_case_signature_key(self):
        """``thought_signature`` is accepted alongside ``thoughtSignature``."""
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                self._signature_part("sig-snake", key="thought_signature")
            ),
        )
        assert events[0]["signature"] == "sig-snake"

    def test_answer_then_signature_keeps_stream_order(self):
        """A real thinking turn sends the answer text first, signature last."""
        chunks = [
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "3 r's"}]},
                    }
                ]
            },
            self._signature_part("sig-trailing"),
        ]
        events: list[Any] = []
        for chunk in chunks:
            events.extend(
                cast(list[Any], self.converter.stream_response_from_provider(chunk))
            )
        assert [e["type"] for e in events] == ["text_delta", "reasoning_delta"]
        assert events[0]["text"] == "3 r's"
        assert events[1]["signature"] == "sig-trailing"

    def test_thought_part_with_signature_splits_text_from_signature(self):
        """A combined thought part yields the text and the signature separately."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "thought": True,
                                "text": "let me think",
                                "thoughtSignature": "sig-combined",
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert [e["type"] for e in events] == ["reasoning_delta", "reasoning_delta"]
        assert events[0]["reasoning"] == "let me think"
        assert "signature" not in events[0]
        assert events[1]["reasoning"] == ""
        assert events[1]["signature"] == "sig-combined"

    def test_empty_text_without_signature_still_emits_text_delta(self):
        """An empty part with no signature keeps the pre-existing behaviour."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": ""}]},
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["text"] == ""

    # --- outbound ---

    def test_outbound_emits_thought_signature(self):
        """An own-origin signature is written onto the thought part."""
        event = cast(
            ReasoningDeltaEvent,
            {
                "type": "reasoning_delta",
                "reasoning": "thinking",
                "signature": "sig-abc",
                "provider_metadata": {
                    "_opaque_origin": {"signature": "google_generate"},
                },
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        part = result["candidates"][0]["content"]["parts"][0]
        assert part["thought"] is True
        assert part["text"] == "thinking"
        assert part["thoughtSignature"] == "sig-abc"

    def test_outbound_prefers_google_namespace_carrier(self):
        """A signature ferried through a foreign hop is still emitted."""
        event = cast(
            ReasoningDeltaEvent,
            {
                "type": "reasoning_delta",
                "reasoning": "",
                "provider_metadata": {
                    "google": {"thought_signature": "sig-ferried"},
                },
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        part = result["candidates"][0]["content"]["parts"][0]
        assert part["thoughtSignature"] == "sig-ferried"
        assert part["text"] == ""

    def test_outbound_drops_foreign_signature_but_keeps_text(self):
        """A foreign signature is dropped without taking the reasoning text."""
        event = cast(
            ReasoningDeltaEvent,
            {
                "type": "reasoning_delta",
                "reasoning": "visible reasoning",
                "signature": "sig-openai",
                "provider_metadata": {
                    "_opaque_origin": {"signature": "open_responses"},
                },
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        part = result["candidates"][0]["content"]["parts"][0]
        assert part["text"] == "visible reasoning"
        assert "thoughtSignature" not in part

    def test_outbound_treats_google_interactions_signature_as_own(self):
        """Interactions and Generate share the Google signature family."""
        event = cast(
            ReasoningDeltaEvent,
            {
                "type": "reasoning_delta",
                "reasoning": "",
                "signature": "sig-interactions",
                "provider_metadata": {
                    "_opaque_origin": {"signature": "google_interactions"},
                },
                "choice_index": 0,
            },
        )
        result = cast(dict[str, Any], self.converter.stream_response_to_provider(event))
        part = result["candidates"][0]["content"]["parts"][0]
        assert part["thoughtSignature"] == "sig-interactions"

    def test_signature_round_trip(self):
        """provider → IR → provider preserves the thought signature."""
        events = cast(
            list[Any],
            self.converter.stream_response_from_provider(
                self._signature_part("sig-rt")
            ),
        )
        restored = cast(
            dict[str, Any], self.converter.stream_response_to_provider(events[0])
        )
        part = restored["candidates"][0]["content"]["parts"][0]
        assert part["thought"] is True
        assert part["thoughtSignature"] == "sig-rt"

    def test_function_call_signature_travels_on_one_carrier(self):
        """A functionCall part's signature stays on the tool call alone.

        ``_handle_p_function_call_to_ir`` already carries it on the
        ``tool_call_start``; the standalone signature carrier must not fire here
        too, or one signature would occupy two IR carriers.
        """
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_weather",
                                    "args": {"city": "Paris"},
                                },
                                "thoughtSignature": "sig-tool",
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert [e["type"] for e in events] == ["tool_call_start", "tool_call_delta"]
        assert (
            events[0]["provider_metadata"]["google"]["thought_signature"] == "sig-tool"
        )
        carriers = [
            e
            for e in events
            if e.get("signature") or (e.get("provider_metadata") or {})
        ]
        assert len(carriers) == 1

    def test_function_call_with_signature_round_trips_on_the_call(self):
        """The tool-call carrier survives the write path on the functionCall."""
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_weather",
                                    "args": {"city": "Paris"},
                                },
                                "thoughtSignature": "sig-tool",
                            }
                        ],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        ctx = StreamContext()
        for event in events:
            self.converter.stream_response_to_provider(event, context=ctx)
        finished = cast(
            list[dict[str, Any]],
            self.converter.stream_response_to_provider(
                cast(
                    FinishEvent, {"type": "finish", "finish_reason": {"reason": "stop"}}
                ),
                context=ctx,
            ),
        )
        parts = finished[-1]["candidates"][0]["content"]["parts"]
        calls = [p for p in parts if "functionCall" in p]
        assert calls[0]["thoughtSignature"] == "sig-tool"

    def test_plain_text_part_with_signature_splits_the_same_way(self):
        """A non-thought text part carrying a signature keeps both halves.

        This is the streaming twin of the non-streaming shape, where Google
        hangs the signature on the answering text part.  The text must reach the
        client as text and the signature as its own carrier; there is no test
        covering a single same-part text+sig payload otherwise.
        """
        chunk = {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "3 r's", "thoughtSignature": "SIG-TEXT"}],
                    },
                }
            ]
        }
        events = cast(list[Any], self.converter.stream_response_from_provider(chunk))
        assert [e["type"] for e in events] == ["text_delta", "reasoning_delta"]
        assert events[0]["text"] == "3 r's"
        assert events[0].get("signature") is None
        assert events[1]["reasoning"] == ""
        assert events[1]["signature"] == "SIG-TEXT"
