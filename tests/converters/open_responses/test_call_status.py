"""A call's ``status`` is what the turn did, not always ``completed`` (#1862).

Measured against the real API (2026-11-30): a finished ``function_call`` item
is ``"completed"``; when the output budget cuts the turn off mid-call the item
is ``"incomplete"`` and carries the partial arguments.  An input history
accepts ``in_progress`` / ``completed`` / ``incomplete`` (``failed`` is refused
with a 400 naming those three), and accepts ``caller`` and ``async`` on a call.
"""

from __future__ import annotations

from typing import Any, cast

from llm_rosetta.converters.llm.open_responses import OpenAIResponsesConverter
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.model import IRResponse
from llm_rosetta.ir.primitives import expand_response

_CALL = {
    "type": "tool_call",
    "tool_call_id": "c1",
    "tool_name": "q",
    "tool_input": {"n": 1},
}


def _ir(*content: Any, reason: str = "tool_calls") -> dict[str, Any]:
    return {
        "type": "response",
        "id": "r",
        "model": "m",
        "created": 1,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": list(content)},
                "finish_reason": {"reason": reason},
            }
        ],
    }


def _events(ir: dict[str, Any]) -> list[dict[str, Any]]:
    converter = OpenAIResponsesConverter()
    context = converter.create_stream_context()
    out: list[dict[str, Any]] = []
    for event in expand_response(cast(IRResponse, ir)):
        written = converter.stream_response_to_provider(event, context)
        out.extend(
            written if isinstance(written, list) else ([written] if written else [])
        )
    return out


def _done_items(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        e["item"]
        for e in events
        if e["type"] == "response.output_item.done" and "item" in e
    ]


def _output(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    (done,) = [
        e for e in events if e["type"] in ("response.completed", "response.incomplete")
    ]
    return done["response"]["output"]


class TestTheStatus:
    def test_a_finished_call_is_completed(self):
        items = _done_items(_events(_ir(_CALL)))
        assert [i["status"] for i in items if i["type"] == "function_call"] == [
            "completed"
        ]

    def test_a_cut_turn_leaves_the_call_it_was_writing_incomplete(self):
        second = {**_CALL, "tool_call_id": "c2", "tool_input": {"n": 2}}
        items = _done_items(_events(_ir(_CALL, second, reason="length")))
        statuses = [
            (i["call_id"], i["status"]) for i in items if i["type"] == "function_call"
        ]
        assert statuses == [("c1", "completed"), ("c2", "incomplete")]

    def test_the_completed_response_carries_the_same_status(self):
        items = _output(_events(_ir(_CALL, reason="length")))
        assert [i["status"] for i in items if i["type"] == "function_call"] == [
            "incomplete"
        ]

    def test_a_non_length_stop_keeps_the_last_call_completed(self):
        items = _output(_events(_ir(_CALL, reason="stop")))
        assert [i["status"] for i in items if i["type"] == "function_call"] == [
            "completed"
        ]


class TestCallerAndAsync:
    _ITEM = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "c1",
        "name": "q",
        "arguments": '{"n": 1}',
        "status": "completed",
    }

    def _round_trip(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        converter = OpenAIResponsesConverter()
        body = {
            "id": "r",
            "object": "response",
            "model": "m",
            "status": "completed",
            "output": [item],
        }
        ir = converter.response_from_provider(body, context=ConversionContext())
        return _output(_events(cast(Any, ir)))

    def test_both_are_written_back_when_the_turn_had_them(self):
        item = {**self._ITEM, "caller": {"type": "direct"}, "async": True}
        written = self._round_trip(item)
        assert written[0]["caller"] == {"type": "direct"}
        assert written[0]["async"] is True

    def test_neither_is_invented_when_the_turn_had_none(self):
        written = self._round_trip(self._ITEM)
        assert "caller" not in written[0] and "async" not in written[0]
