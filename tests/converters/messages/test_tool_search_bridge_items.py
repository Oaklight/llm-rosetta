"""The Messages blocks a tool-search bridge writes (#394, measured 2026-12-01)."""

from __future__ import annotations

from llm_rosetta.converters.llm.messages.tool_search_items import (
    messages_tool_search_blocks,
)


def test_the_pair_matches_the_measured_regex_shape():
    call, result = messages_tool_search_blocks(
        query="weather",
        search_tool_name="tool_search_tool_regex",
        wire_type="tool_search_tool_regex_20251119",
        tool_names=["get_weather"],
        block_id="srvtoolu_test",
    )

    assert call == {
        "type": "server_tool_use",
        "id": "srvtoolu_test",
        "name": "tool_search_tool_regex",
        "input": {"pattern": "weather", "limit": 10},
    }
    assert result == {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_test",
        "content": {
            "type": "tool_search_tool_search_result",
            "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
        },
    }


def test_a_bm25_tool_takes_a_query_not_a_pattern():
    call, _result = messages_tool_search_blocks(
        query="current weather",
        search_tool_name="tool_search_tool_bm25",
        wire_type="tool_search_tool_bm25_20251119",
        tool_names=[],
        top_k=3,
        block_id="srvtoolu_test",
    )

    assert call["input"] == {"query": "current weather", "limit": 3}


def test_no_hits_is_an_empty_reference_list():
    _call, result = messages_tool_search_blocks(
        query="nothing",
        search_tool_name="tool_search_tool_regex",
        wire_type="tool_search_tool_regex_20251119",
        tool_names=[],
        block_id="srvtoolu_test",
    )

    assert result["content"]["tool_references"] == []


def test_the_call_and_result_share_their_id():
    call, result = messages_tool_search_blocks(
        query="weather",
        search_tool_name="tool_search_tool_regex",
        wire_type="tool_search_tool_regex_20251119",
        tool_names=["get_weather"],
    )

    assert call["id"] == result["tool_use_id"]
    assert call["id"].startswith("srvtoolu_")
