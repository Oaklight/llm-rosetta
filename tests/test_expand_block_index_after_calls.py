"""A tool call or result takes a block index in the expanded stream (#1862).

A dialect that numbers its content blocks (Anthropic) gives a call, and the
result a provider ran, a block each, so the text after them must count from the
next index; otherwise its block repeats the call's.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.ir.primitives import expand_response


def _response(*content: dict[str, Any]) -> Any:
    return {
        "id": "r",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": list(content)},
                "finish_reason": {"reason": "stop"},
            }
        ],
    }


_CALL = {
    "type": "tool_call",
    "tool_call_id": "c1",
    "tool_name": "ask",
    "tool_input": {},
    "tool_type": "mcp",
    "tool_group": "wiki",
}
_RESULT = {
    "type": "tool_result",
    "tool_call_id": "c1",
    "result": "ans",
    "tool_type": "mcp",
}


def _text_indices(events: list[Any]) -> list[int]:
    return [e["block_index"] for e in events if e["type"] == "content_block_start"]


class TestBlockIndexAfterCalls:
    def test_text_after_a_call_and_its_result_starts_after_both(self) -> None:
        events = expand_response(
            _response(_CALL, _RESULT, {"type": "text", "text": "done"})
        )
        assert _text_indices(events) == [2]

    def test_text_before_a_call_keeps_its_index(self) -> None:
        events = expand_response(
            _response(
                {"type": "text", "text": "a"}, _CALL, {"type": "text", "text": "b"}
            )
        )
        assert _text_indices(events) == [0, 2]

    def test_a_response_without_calls_is_numbered_as_before(self) -> None:
        events = expand_response(
            _response({"type": "text", "text": "a"}, {"type": "text", "text": "b"})
        )
        assert _text_indices(events) == [0, 1]
