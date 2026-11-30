"""The completed response lists the opaque items the stream replayed (#1862).

A native MCP stream announces an ``mcp_list_tools``, an ``mcp_approval_request``
and, once approved, an ``mcp_call`` as whole items.  The terminal
``response.completed`` must list them: a client that reads the completed
response (the Agents SDK) otherwise never sees the approval request.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.converters.llm.open_responses import OpenAIResponsesConverter

_LIST = {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "s", "tools": []}
_REQUEST = {
    "type": "mcp_approval_request",
    "id": "mcpr_1",
    "server_label": "s",
    "name": "search",
    "arguments": "{}",
}
_CALL = {
    "type": "mcp_call",
    "id": "mcp_1",
    "server_label": "s",
    "name": "search",
    "arguments": "{}",
    "output": "ok",
    "status": "completed",
}


def _frame(kind: str, index: int, item: dict[str, Any]) -> dict[str, Any]:
    return {"type": f"response.output_item.{kind}", "output_index": index, "item": item}


def _stream(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read *chunks* as a Responses upstream and write them back out."""
    converter = OpenAIResponsesConverter()
    reader, writer = (
        converter.create_stream_context(),
        converter.create_stream_context(),
    )
    out: list[dict[str, Any]] = []
    for chunk in chunks:
        for event in converter.stream_response_from_provider(chunk, reader):
            result = converter.stream_response_to_provider(event, writer)
            out.extend(result if isinstance(result, list) else [result])
    return out


def _completed(frames: list[dict[str, Any]]) -> dict[str, Any]:
    (done,) = [f for f in frames if f.get("type") == "response.completed"]
    return done["response"]


_START = [
    {
        "type": "response.created",
        "response": {"id": "resp_1", "model": "m", "created_at": 1},
    }
]
_END = [
    {
        "type": "response.completed",
        "response": {"id": "resp_1", "status": "completed", "output": []},
    }
]


class TestTerminalOutput:
    def test_the_listing_and_the_approval_request_are_listed(self) -> None:
        frames = _stream(
            _START
            + [_frame("added", 0, _LIST), _frame("done", 0, _LIST)]
            + [_frame("added", 1, _REQUEST), _frame("done", 1, _REQUEST)]
            + _END
        )
        output = _completed(frames)["output"]
        assert [i["type"] for i in output] == ["mcp_list_tools", "mcp_approval_request"]
        assert output[1]["id"] == "mcpr_1"

    def test_an_mcp_call_is_replayed_and_listed(self) -> None:
        frames = _stream(
            _START + [_frame("added", 0, _CALL), _frame("done", 0, _CALL)] + _END
        )
        assert [f["item"]["type"] for f in frames if "item" in f] == [
            "mcp_call",
            "mcp_call",
        ]
        assert [i["type"] for i in _completed(frames)["output"]] == ["mcp_call"]

    def test_the_later_frame_of_an_index_replaces_the_earlier(self) -> None:
        early = {**_CALL, "status": "in_progress", "output": None}
        frames = _stream(
            _START + [_frame("added", 0, early), _frame("done", 0, _CALL)] + _END
        )
        (item,) = _completed(frames)["output"]
        assert item["status"] == "completed"
        assert item["output"] == "ok"

    def test_a_listed_item_keeps_its_place_among_reasoning_and_text(self) -> None:
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": []}
        frames = _stream(
            _START
            + [_frame("added", 0, _LIST), _frame("done", 0, _LIST)]
            + [_frame("added", 1, reasoning)]
            + [_frame("added", 2, _REQUEST), _frame("done", 2, _REQUEST)]
            + [_frame("done", 1, reasoning)]
            + _END
        )
        kinds = [i["type"] for i in _completed(frames)["output"]]
        assert kinds[0] == "mcp_list_tools"
        assert kinds[-1] == "mcp_approval_request"
