"""A tool call closes when its block does, not at the turn's finish (#1491).

The Responses writer used to emit ``response.function_call_arguments.done``
and ``response.output_item.done`` only from the finish flush, so a client
that could act on a completed call had to wait for the whole turn.  The IR
already marks the call's end: ``ContentBlockEndEvent`` for the block the call
opened.  These tests pin the position of the done frames — a later call's
deltas, or more text, must arrive *after* them — and that the finish flush
does not write a call twice.
"""

from __future__ import annotations

import json
from typing import Any

from llm_rosetta.converters.llm.open_responses import OpenResponsesConverter
from llm_rosetta.ir.context import StreamContext
from llm_rosetta.pipeline import ConversionPipeline


def _anthropic(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert an Anthropic stream to Responses events, in order."""

    pipeline = ConversionPipeline("open_responses", "messages")
    pipeline.convert_request(
        {
            "model": "demo",
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": "go"}],
            "tools": [
                {
                    "name": "read_file",
                    "description": "read",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
        }
    )
    processor = pipeline.create_stream_processor()
    out: list[dict[str, Any]] = []
    for chunk in chunks:
        out.extend(processor.process_chunk(chunk))
    out.extend(processor.process_chunk(None))
    return out


def _block_start(index: int, block: dict[str, Any]) -> dict[str, Any]:
    return {"type": "content_block_start", "index": index, "content_block": block}


def _block_stop(index: int) -> dict[str, Any]:
    return {"type": "content_block_stop", "index": index}


def _text_delta(index: int, text: str) -> dict[str, Any]:
    return {
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "text_delta", "text": text},
    }


def _json_delta(index: int, text: str) -> dict[str, Any]:
    return {
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "input_json_delta", "partial_json": text},
    }


def _stream_with_two_calls() -> list[dict[str, Any]]:
    return [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-x",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        },
        _block_start(0, {"type": "text", "text": ""}),
        _text_delta(0, "Checking. "),
        _block_stop(0),
        _block_start(
            1, {"type": "tool_use", "id": "toolu_a", "name": "read_file", "input": {}}
        ),
        _json_delta(1, '{"path":"a"}'),
        _block_stop(1),
        _block_start(
            2, {"type": "tool_use", "id": "toolu_b", "name": "read_file", "input": {}}
        ),
        _json_delta(2, '{"path":"b"}'),
        _block_stop(2),
        _block_start(3, {"type": "text", "text": ""}),
        _text_delta(3, "Done."),
        _block_stop(3),
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 10},
        },
        {"type": "message_stop"},
    ]


def _types(events: list[dict[str, Any]]) -> list[str]:
    return [e.get("type", "") for e in events]


def _index_of(events: list[dict[str, Any]], predicate: Any) -> int:
    for position, event in enumerate(events):
        if predicate(event):
            return position
    raise AssertionError(f"no event matched in {_types(events)}")


class TestCallClosesAtItsBlock:
    def test_first_call_closes_before_the_second_one_opens(self):
        events = _anthropic(_stream_with_two_calls())

        done_a = _index_of(
            events,
            lambda e: (
                e["type"] == "response.function_call_arguments.done"
                and e["item_id"] == "toolu_a"
            ),
        )
        item_done_a = _index_of(
            events,
            lambda e: (
                e["type"] == "response.output_item.done" and e["output_index"] == 1
            ),
        )
        added_b = _index_of(
            events,
            lambda e: (
                e["type"] == "response.output_item.added" and e["output_index"] == 2
            ),
        )
        assert done_a < item_done_a < added_b

        done_b = _index_of(
            events,
            lambda e: (
                e["type"] == "response.function_call_arguments.done"
                and e["item_id"] == "toolu_b"
            ),
        )
        # The second call closes on its own block too, before the turn ends.
        assert done_b > added_b
        completed = _types(events).index("response.completed")
        assert done_b < completed

    def test_the_closed_call_carries_its_arguments(self):
        events = _anthropic(_stream_with_two_calls())

        done = next(
            e for e in events if e["type"] == "response.function_call_arguments.done"
        )
        assert json.loads(done["arguments"]) == {"path": "a"}
        item = next(
            e
            for e in events
            if e["type"] == "response.output_item.done" and e["output_index"] == 1
        )["item"]
        assert item["type"] == "function_call"
        assert item["status"] == "completed"
        assert item["call_id"] == "toolu_a"

    def test_the_finish_flush_writes_no_second_done(self):
        events = _anthropic(_stream_with_two_calls())

        assert _types(events).count("response.function_call_arguments.done") == 2
        assert _types(events).count("response.output_item.done") == 3  # 1 message + 2

    def test_a_message_part_closes_once_per_block(self):
        """A tool block's end must not close the message part again."""
        events = _anthropic(_stream_with_two_calls())

        # Two text blocks opened two content parts; each gets one done pair.
        assert _types(events).count("response.output_text.done") == 2
        assert _types(events).count("response.content_part.done") == 2

    def test_text_after_a_call_arrives_after_the_call_closed(self):
        events = _anthropic(_stream_with_two_calls())

        done_b = _index_of(
            events,
            lambda e: (
                e["type"] == "response.function_call_arguments.done"
                and e["item_id"] == "toolu_b"
            ),
        )
        text_done = _index_of(
            events,
            lambda e: e["type"] == "response.output_text.done" and "Done." in e["text"],
        )
        assert done_b < text_done


class TestWriterClosesAtBlockEnd:
    """Direct writer checks, for kinds a stream fixture cannot reach."""

    @staticmethod
    def _writer(blocks: dict[int, str] | None = None) -> tuple[Any, StreamContext]:
        converter = OpenResponsesConverter()
        ctx = converter.create_stream_context()
        # The reader hands the writer which call opened at which block (the
        # pipeline bridges it); a direct writer test supplies it the same way.
        if blocks:
            ctx.block_index_to_tool_call_id.update(blocks)
        return converter, ctx

    def _write(
        self,
        events: list[dict[str, Any]],
        blocks: dict[int, str] | None = None,
    ) -> list[dict[str, Any]]:
        converter, ctx = self._writer(blocks)
        out: list[dict[str, Any]] = []
        for event in events:
            produced = converter.stream_response_to_provider(event, context=ctx)
            if isinstance(produced, list):
                out.extend(e for e in produced if e)
            elif produced:
                out.append(produced)
        return out

    def test_a_custom_call_closes_at_its_block(self):
        out = self._write(
            [
                {
                    "type": "content_block_start",
                    "block_index": 0,
                    "block_type": "tool_use",
                },
                {
                    "type": "tool_call_start",
                    "tool_call_id": "c1",
                    "tool_name": "shell",
                    "tool_type": "custom",
                },
                {
                    "type": "tool_call_delta",
                    "tool_call_id": "c1",
                    "arguments_delta": "ls",
                    "block_index": 0,
                },
                {"type": "content_block_end", "block_index": 0},
            ],
            {0: "c1"},
        )

        assert _types(out).count("response.custom_tool_call_input.done") == 1
        assert _types(out).count("response.output_item.done") == 1
        assert out[-1]["type"] == "response.output_item.done"

    def test_an_intrinsic_call_still_closes_at_finish(self):
        """A server call's result comes after its arguments; close there."""
        out = self._write(
            [
                {
                    "type": "content_block_start",
                    "block_index": 0,
                    "block_type": "tool_use",
                },
                {
                    "type": "tool_call_start",
                    "tool_call_id": "ws_1",
                    "tool_name": "web_search",
                    "tool_type": "intrinsic",
                    "intrinsic_kind": "web_search",
                },
                {
                    "type": "tool_call_delta",
                    "tool_call_id": "ws_1",
                    "arguments_delta": '{"query": "x"}',
                    "block_index": 0,
                },
                {"type": "content_block_end", "block_index": 0},
            ],
            {0: "ws_1"},
        )
        assert "response.output_item.done" not in _types(out)

        finished = self._write_finish(out, "ws_1")
        assert "response.output_item.done" in _types(finished)

    def _write_finish(self, _earlier: list[dict[str, Any]], call_id: str):
        # Same context as the block-end test: run the finish on a fresh writer
        # replaying the same events, since a context is consumed by the test.
        converter, ctx = self._writer({0: call_id})
        out: list[dict[str, Any]] = []
        for event in [
            {"type": "content_block_start", "block_index": 0, "block_type": "tool_use"},
            {
                "type": "tool_call_start",
                "tool_call_id": call_id,
                "tool_name": "web_search",
                "tool_type": "intrinsic",
                "intrinsic_kind": "web_search",
            },
            {
                "type": "tool_call_delta",
                "tool_call_id": call_id,
                "arguments_delta": '{"query": "x"}',
                "block_index": 0,
            },
            {"type": "content_block_end", "block_index": 0},
        ]:
            produced = converter.stream_response_to_provider(event, context=ctx)
            if isinstance(produced, list):
                out.extend(e for e in produced if e)
            elif produced:
                out.append(produced)
        produced = converter.stream_response_to_provider(
            {"type": "finish", "finish_reason": {"reason": "stop"}}, context=ctx
        )
        if isinstance(produced, list):
            out.extend(e for e in produced if e)
        elif produced:
            out.append(produced)
        return out
