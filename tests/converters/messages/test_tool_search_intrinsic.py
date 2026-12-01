"""Tool search as a Messages intrinsic kind (#394).

The kind is recognised for the call and result only.  The client's tool
declaration is still read as the ordinary function tool it has always been, so
the bridge's off path does not move.
"""

from __future__ import annotations

import json
from typing import cast

from llm_rosetta.api import get_converter_for_provider
from llm_rosetta.ir.model import ToolResultPart
from llm_rosetta.converters.llm.messages.tool_ops import (
    MessagesToolOps,
    canonical_server_tool_kind,
)

CALL = {
    "type": "server_tool_use",
    "id": "srvtoolu_x",
    "name": "tool_search_tool_regex",
    "input": {"pattern": "weather", "limit": 10},
}
RESULT = {
    "type": "tool_search_tool_result",
    "tool_use_id": "srvtoolu_x",
    "content": {
        "type": "tool_search_tool_search_result",
        "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
    },
}


def _request() -> dict:
    return {
        "model": "m",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [CALL, RESULT]},
        ],
    }


def test_both_runtime_names_fold_onto_one_kind():
    assert canonical_server_tool_kind("tool_search_tool_regex") == "tool_search"
    assert canonical_server_tool_kind("tool_search_tool_bm25") == "tool_search"
    # The result block's type, suffix already removed by the reader.
    assert canonical_server_tool_kind("tool_search_tool") == "tool_search"


def test_the_row_is_renderable_on_both_legs():
    assert MessagesToolOps.intrinsic_renderable("tool_search", {}, leg="response")
    assert MessagesToolOps.intrinsic_renderable("tool_search", {}, leg="history")


def test_the_call_and_result_round_trip_with_their_own_name():
    converter = get_converter_for_provider("messages")
    ir = converter.request_from_provider(_request())

    assistant = ir["messages"][1]["content"]
    call = next(part for part in assistant if part.get("type") == "tool_call")
    result = next(part for part in assistant if part.get("type") == "tool_result")
    assert call["tool_type"] == "intrinsic"
    assert call["intrinsic_kind"] == "tool_search"
    assert call["tool_name"] == "tool_search_tool_regex"
    assert result["intrinsic_kind"] == "tool_search"

    written = converter.messages_to_provider(ir["messages"])
    blocks = written[0][1]["content"]
    assert blocks[0] == CALL
    assert blocks[1] == RESULT


def test_a_bm25_call_keeps_its_name_too():
    converter = get_converter_for_provider("messages")
    body = _request()
    body["messages"][1]["content"][0] = {
        **CALL,
        "name": "tool_search_tool_bm25",
        "input": {"query": "weather", "limit": 10},
    }
    ir = converter.request_from_provider(body)
    written = converter.messages_to_provider(ir["messages"])
    assert written[0][1]["content"][0]["name"] == "tool_search_tool_bm25"


def test_the_declaration_is_still_an_ordinary_function():
    """The off path of the gateway's bridge: no intrinsic definition."""
    converter = get_converter_for_provider("messages")
    body = {
        "model": "m",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "x"}],
        "tools": [
            {
                "type": "tool_search_tool_regex_20251119",
                "name": "tool_search_tool_regex",
            }
        ],
    }
    ir = converter.request_from_provider(body)
    (tool,) = ir["tools"]
    assert tool["type"] == "function"
    assert tool["name"] == "tool_search_tool_regex"


def test_the_stream_replay_carries_the_blocks():
    converter = get_converter_for_provider("messages")
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [CALL, RESULT, {"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
    }
    events = list(converter.replay_response_stream(body))
    blocks = [
        event["content_block"]
        for event in events
        if event.get("type") == "content_block_start"
    ]
    assert [block["type"] for block in blocks] == [
        "server_tool_use",
        "tool_search_tool_result",
        "text",
    ]
    assert blocks[0]["name"] == "tool_search_tool_regex"
    assert blocks[1]["content"] == RESULT["content"]


def test_a_rebuilt_result_carries_the_object_not_json_text():
    """Without the native payload, the writer parses the stored JSON back."""
    part = {
        "type": "tool_result",
        "tool_call_id": "srvtoolu_x",
        "tool_type": "intrinsic",
        "intrinsic_kind": "tool_search",
        "result": json.dumps(RESULT["content"]),
    }
    block = MessagesToolOps.ir_intrinsic_result_to_p(
        cast(ToolResultPart, part), leg="response"
    )
    assert block is not None
    assert block["type"] == "tool_search_tool_result"
    assert block["content"] == RESULT["content"]
