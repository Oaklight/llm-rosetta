"""A finished Messages body replayed as the chunks of a stream (#1862).

The gateway answers a streaming client from a response it had to build whole
(the MCP loop).  The body is read into the IR, expanded to stream events and
written by the Messages stream writer, so every block gets an index of its own
and the MCP blocks keep their shape.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.api import get_converter_for_provider

_BODY: dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "content": [
        {
            "type": "mcp_tool_use",
            "id": "mcptoolu_1",
            "name": "ask",
            "server_name": "wiki",
            "input": {"q": 1},
        },
        {
            "type": "mcp_tool_result",
            "tool_use_id": "mcptoolu_1",
            "is_error": False,
            "content": [{"type": "text", "text": "ans"}],
        },
        {"type": "text", "text": "done"},
    ],
    "usage": {"input_tokens": 3, "output_tokens": 4},
}


def _chunks(body: dict[str, Any]) -> list[dict[str, Any]]:
    return get_converter_for_provider("messages").replay_response_stream(body)


class TestReplay:
    def test_the_stream_starts_and_ends_as_a_messages_stream(self) -> None:
        chunks = _chunks(_BODY)
        assert chunks[0]["type"] == "message_start"
        assert chunks[-1]["type"] == "message_stop"

    def test_the_mcp_blocks_keep_their_shape(self) -> None:
        starts = [
            c["content_block"]
            for c in _chunks(_BODY)
            if c["type"] == "content_block_start"
        ]
        assert [b["type"] for b in starts] == [
            "mcp_tool_use",
            "mcp_tool_result",
            "text",
        ]
        assert starts[0]["server_name"] == "wiki"
        assert starts[1]["tool_use_id"] == "mcptoolu_1"

    def test_every_block_has_an_index_of_its_own(self) -> None:
        indices = [
            c["index"] for c in _chunks(_BODY) if c["type"] == "content_block_start"
        ]
        assert indices == [0, 1, 2]

    def test_the_arguments_arrive_as_json_deltas_on_the_call_block(self) -> None:
        deltas = [
            c
            for c in _chunks(_BODY)
            if c["type"] == "content_block_delta"
            and c["delta"]["type"] == "input_json_delta"
        ]
        assert [d["index"] for d in deltas] == [0]
        assert deltas[0]["delta"]["partial_json"] == '{"q": 1}'

    def test_the_text_comes_after_the_pair_on_its_own_block(self) -> None:
        text = [
            c
            for c in _chunks(_BODY)
            if c["type"] == "content_block_delta" and c["delta"]["type"] == "text_delta"
        ]
        assert [(t["index"], t["delta"]["text"]) for t in text] == [(2, "done")]

    def test_the_stop_reason_and_usage_close_the_message(self) -> None:
        (delta,) = [c for c in _chunks(_BODY) if c["type"] == "message_delta"]
        assert delta["delta"]["stop_reason"] == "end_turn"
        assert delta["usage"]["output_tokens"] == 4
