"""A Responses client call closes its block before later deltas (#1491).

The reader announced a ``function_call`` / ``custom_tool_call`` with a
``ToolCallStartEvent`` but no content block, so a writer with content blocks
(Messages) had no index at which to stop the tool block: the converted stream
kept it open until the turn's finish.  The call now opens a ``tool_use`` block
at ``output_item.added`` and ends it at ``output_item.done`` — where the
item's arguments are final — so the converted Messages stream stops the block
before the next item's deltas arrive.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.converters.llm.open_responses import OpenResponsesConverter
from llm_rosetta.converters.llm.open_responses.stream_context import (
    OpenResponsesStreamContext,
)
from llm_rosetta.pipeline import ConversionPipeline


def _added(index: int, item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response.output_item.added", "output_index": index, "item": item}


def _item_done(index: int, item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response.output_item.done", "output_index": index, "item": item}


def _message_item(item_id: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": "in_progress",
        "content": [],
    }


def _call_item(item_id: str, call_id: str, *, arguments: str = "") -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "function_call",
        "call_id": call_id,
        "name": "read_file",
        "arguments": arguments,
        "status": "in_progress",
    }


def _text_part(done: bool = False, text: str = "") -> dict[str, Any]:
    return (
        {
            "type": "output_text",
            "text": text,
            "annotations": [],
            "logprobs": [],
        }
        if done
        else {"type": "output_text", "text": ""}
    )


def _message_run(item_id: str, index: int, text: str) -> list[dict[str, Any]]:
    """One message item: added, one text part, the text, part done, item done."""
    part = _text_part()
    return [
        _added(index, _message_item(item_id)),
        {
            "type": "response.content_part.added",
            "item_id": item_id,
            "output_index": index,
            "content_index": 0,
            "part": part,
        },
        {
            "type": "response.output_text.delta",
            "item_id": item_id,
            "output_index": index,
            "content_index": 0,
            "delta": text,
            "logprobs": [],
        },
        {
            "type": "response.content_part.done",
            "item_id": item_id,
            "output_index": index,
            "content_index": 0,
            "part": _text_part(done=True, text=text),
        },
        _item_done(
            index,
            {
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [_text_part(done=True, text=text)],
            },
        ),
    ]


def _call_run(
    item_id: str, call_id: str, index: int, arguments: str
) -> list[dict[str, Any]]:
    """One function_call item: added, two argument deltas, args done, item done."""
    half = len(arguments) // 2
    return [
        _added(index, _call_item(item_id, call_id)),
        {
            "type": "response.function_call_arguments.delta",
            "item_id": item_id,
            "output_index": index,
            "delta": arguments[:half],
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": item_id,
            "output_index": index,
            "delta": arguments[half:],
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": item_id,
            "output_index": index,
            "arguments": arguments,
        },
        _item_done(
            index,
            {
                **_call_item(item_id, call_id, arguments=arguments),
                "status": "completed",
            },
        ),
    ]


def _responses_stream_with_two_calls() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for run in (
        _message_run("msg_1", 0, "Checking. "),
        _call_run("fc_1", "call_a", 1, '{"path":"a"}'),
        _call_run("fc_2", "call_b", 2, '{"path":"b"}'),
        _message_run("msg_2", 3, "Done."),
    ):
        output.extend(run)
    stream = [
        {
            "type": "response.created",
            "response": {
                "id": "resp_1",
                "model": "gpt-x",
                "status": "in_progress",
                "output": [],
            },
        },
        *output,
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-x",
                "status": "completed",
                "output": [],
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 10,
                    "total_tokens": 15,
                },
            },
        },
    ]
    return stream, {}


def _messages_stream(stream: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert a Responses SSE stream into Messages SSE events, in order."""
    pipeline = ConversionPipeline("messages", "open_responses")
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
    for chunk in stream:
        out.extend(processor.process_chunk(chunk))
    out.extend(processor.process_chunk(None))
    return out


def _types(events: list[dict[str, Any]]) -> list[str]:
    return [e.get("type", "") for e in events]


def _index_of(events: list[dict[str, Any]], predicate: Any) -> int:
    for position, event in enumerate(events):
        if predicate(event):
            return position
    raise AssertionError(f"no event matched in {_types(events)}")


def _tool_blocks(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        e
        for e in events
        if e.get("type") == "content_block_start"
        and e.get("content_block", {}).get("type") == "tool_use"
    ]


class TestReaderOpensAndClosesTheCallBlock:
    def setup_method(self):
        self.converter = OpenResponsesConverter()

    @staticmethod
    def _read(event: dict[str, Any], ctx: OpenResponsesStreamContext) -> list[Any]:
        converter = OpenResponsesConverter()
        return list(converter.stream_response_from_provider(event, context=ctx))

    def test_a_function_call_opens_its_block(self):
        ctx = OpenResponsesStreamContext()
        events = self._read(_added(1, _call_item("fc_1", "call_a")), ctx)

        assert [e["type"] for e in events] == [
            "content_block_start",
            "tool_call_start",
        ]
        block = events[0]
        assert block["block_type"] == "tool_use"
        assert ctx.block_index_to_tool_call_id == {block["block_index"]: "call_a"}

    def test_a_function_call_closes_it_at_the_item_done(self):
        ctx = OpenResponsesStreamContext()
        self._read(_added(1, _call_item("fc_1", "call_a")), ctx)
        self._read(
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_1",
                "output_index": 1,
                "arguments": '{"path":"a"}',
            },
            ctx,
        )
        events = self._read(
            _item_done(
                1,
                {
                    **_call_item("fc_1", "call_a", arguments='{"path":"a"}'),
                    "status": "completed",
                },
            ),
            ctx,
        )

        assert [e["type"] for e in events] == ["content_block_end"]
        assert events[0]["block_index"] == 0

    def test_a_custom_tool_call_closes_it_at_the_item_done(self):
        ctx = OpenResponsesStreamContext()
        custom = {
            "id": "ctc_1",
            "type": "custom_tool_call",
            "call_id": "call_c",
            "name": "shell",
            "input": "",
        }
        self._read(_added(0, custom), ctx)
        events = self._read(
            _item_done(0, {**custom, "input": "ls", "status": "completed"}),
            ctx,
        )

        assert [e["type"] for e in events] == ["content_block_end"]
        assert events[0]["block_index"] == 0

    def test_no_block_is_opened_without_a_context(self):
        """A stateless read keeps the call's own start only."""
        events = list(
            self.converter.stream_response_from_provider(
                _added(1, _call_item("fc_1", "call_a"))
            )
        )
        assert [e["type"] for e in events] == ["tool_call_start"]

    def test_a_server_item_opens_no_block(self):
        """A provider-run item reports its result later; it opens no block."""
        ctx = OpenResponsesStreamContext()
        events = self._read(
            _added(
                0,
                {
                    "id": "ws_1",
                    "type": "web_search_call",
                    "call_id": "ws_1",
                    "status": "in_progress",
                },
            ),
            ctx,
        )
        assert "content_block_start" not in _types(events)
        assert ctx.block_index_to_tool_call_id == {}


class TestMessagesStreamClosesTheToolBlockEarly:
    def test_a_calls_stop_precedes_the_next_items_deltas(self):
        events = _messages_stream(_responses_stream_with_two_calls()[0])
        blocks = _tool_blocks(events)
        assert len(blocks) == 2
        block_a, block_b = blocks[0]["index"], blocks[1]["index"]

        stop_a = _index_of(
            events,
            lambda e: e["type"] == "content_block_stop" and e["index"] == block_a,
        )
        start_b = _index_of(
            events,
            lambda e: e["type"] == "content_block_start" and e["index"] == block_b,
        )
        first_delta_b = _index_of(
            events,
            lambda e: (
                e["type"] == "content_block_delta"
                and e.get("index") == block_b
                and e["delta"]["type"] == "input_json_delta"
            ),
        )
        assert stop_a < start_b < first_delta_b

    def test_every_block_is_stopped_exactly_once(self):
        events = _messages_stream(_responses_stream_with_two_calls()[0])

        stops = [e["index"] for e in events if e["type"] == "content_block_stop"]
        starts = [e["index"] for e in events if e["type"] == "content_block_start"]
        assert sorted(stops) == sorted(starts)
        assert len(stops) == len(set(stops))

    def test_the_last_text_still_closes_before_the_finish(self):
        events = _messages_stream(_responses_stream_with_two_calls()[0])

        last_stop = max(
            position
            for position, event in enumerate(events)
            if event["type"] == "content_block_stop"
        )
        message_delta = _types(events).index("message_delta")
        message_stop = _types(events).index("message_stop")
        assert last_stop < message_delta < message_stop


class TestResponsesStreamClosesTheCallEarly:
    """The same reader feeds the Responses writer; its done frames move earlier."""

    @staticmethod
    def _responses_out(stream: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pipeline = ConversionPipeline("open_responses", "open_responses")
        pipeline.convert_request(
            {
                "model": "demo",
                "input": [{"role": "user", "content": "go"}],
                "stream": True,
            }
        )
        processor = pipeline.create_stream_processor()
        out: list[dict[str, Any]] = []
        for chunk in stream:
            out.extend(processor.process_chunk(chunk))
        out.extend(processor.process_chunk(None))
        return out

    def test_call_a_is_done_before_call_b_is_announced(self):
        events = self._responses_out(_responses_stream_with_two_calls()[0])

        done_a = _index_of(
            events,
            lambda e: (
                e["type"] == "response.function_call_arguments.done"
                and e["item_id"] == "fc_1"
            ),
        )
        added_b = _index_of(
            events,
            lambda e: (
                e["type"] == "response.output_item.added"
                and e.get("item", {}).get("call_id") == "call_b"
            ),
        )
        assert done_a < added_b

    def test_each_call_is_done_once_and_the_turn_still_completes_last(self):
        events = self._responses_out(_responses_stream_with_two_calls()[0])

        assert _types(events).count("response.function_call_arguments.done") == 2
        assert _types(events).count("response.completed") == 1
        assert events[-1]["type"] == "response.completed"
