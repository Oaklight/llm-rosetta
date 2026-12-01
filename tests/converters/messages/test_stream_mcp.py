"""Streamed Anthropic MCP blocks through the IR and back (#1862).

A streamed MCP turn is a ``mcp_tool_listing`` block (whole, in one
``content_block_start``), a ``mcp_tool_use`` block whose input arrives as
``input_json_delta`` fragments, and a ``mcp_tool_result`` block (whole).  The
reader used to open no tool call for the use block (its fragments attached to
whatever call was last) and read the result as a built-in server tool's.  The
events are a real capture (``tests/fixtures/anthropic_mcp_live_stream.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_rosetta.conversion_warnings import DOWNGRADED, DROPPED, WarningSink
from llm_rosetta.converters.llm.messages import MessagesConverter
from llm_rosetta.ir.context import StreamContext

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "anthropic_mcp_live_stream.json"
    ).read_text(encoding="utf-8")
)
_EVENTS: list[dict[str, Any]] = _LIVE["events"]


def _flat(result: Any) -> list[dict[str, Any]]:
    if not result:
        return []
    items = result if isinstance(result, list) else [result]
    return [item for item in items if item]


def _read(events: list[dict[str, Any]]) -> tuple[list[Any], WarningSink]:
    converter = MessagesConverter()
    context = StreamContext()
    sink = WarningSink()
    context.warnings = sink
    ir: list[Any] = []
    for chunk in events:
        ir.extend(converter.stream_response_from_provider(chunk, context=context))
    return ir, sink


def _write(ir: list[Any]) -> tuple[list[dict[str, Any]], WarningSink]:
    converter = MessagesConverter()
    context = StreamContext()
    sink = WarningSink()
    context.warnings = sink
    out: list[dict[str, Any]] = []
    for event in ir:
        out.extend(_flat(converter.stream_response_to_provider(event, context=context)))
    return out, sink


def _accumulate(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What a client that appends on start and patches by index ends up with."""
    content: list[dict[str, Any]] = []
    partial: dict[int, str] = {}
    for event in events:
        kind = event.get("type")
        if kind == "content_block_start":
            assert event["index"] == len(content), "block indexes are contiguous"
            content.append(dict(event["content_block"]))
        elif kind == "content_block_delta":
            delta = event["delta"]
            block = content[event["index"]]
            if delta["type"] == "input_json_delta":
                partial[event["index"]] = (
                    partial.get(event["index"], "") + delta["partial_json"]
                )
            elif delta["type"] == "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
    for index, text in partial.items():
        content[index]["input"] = json.loads(text or "{}")
    return content


class TestTheReader:
    def test_the_use_block_opens_an_mcp_call_of_its_server(self):
        ir, _ = _read(_EVENTS)

        (start,) = [e for e in ir if e["type"] == "tool_call_start"]
        assert start["tool_type"] == "mcp"
        assert start["tool_group"] == "deepwiki"
        assert start["tool_name"] == "read_wiki_structure"
        assert start["tool_call_id"].startswith("mcptoolu_")

    def test_its_fragments_are_the_calls_arguments(self):
        ir, _ = _read(_EVENTS)

        fragments = [e["arguments_delta"] for e in ir if e["type"] == "tool_call_delta"]
        assert json.loads("".join(fragments)) == {"repoName": "facebook/react"}

    def test_the_result_block_is_an_mcp_result_not_a_server_tool_result(self):
        ir, _ = _read(_EVENTS)

        (result,) = [e for e in ir if e["type"] == "tool_result"]
        assert result["tool_type"] == "mcp"
        assert "intrinsic_kind" not in result
        assert result["is_error"] is False
        assert "React Repository Overview" in json.dumps(result["result"])

    def test_the_listing_is_swallowed_and_reported(self):
        ir, sink = _read(_EVENTS)

        assert "mcp_tool_listing" not in json.dumps(ir)
        assert [(w.code, w.subject) for w in sink] == [(DROPPED, "deepwiki")]

    def test_block_indexes_stay_contiguous_after_the_swallowed_block(self):
        ir, _ = _read(_EVENTS)

        starts = [e["block_index"] for e in ir if e["type"] == "content_block_start"]
        ends = [e["block_index"] for e in ir if e["type"] == "content_block_end"]
        assert starts == [0, 1, 2]
        assert ends == [0, 1, 2]


class TestMessagesToMessages:
    def test_a_streamed_turn_round_trips_as_the_client_would_assemble_it(self):
        ir, _ = _read(_EVENTS)

        written, _ = _write(ir)

        content = _accumulate(written)
        assert [b["type"] for b in content] == [
            "mcp_tool_use",
            "mcp_tool_result",
            "text",
        ]
        assert content[0]["server_name"] == "deepwiki"
        assert content[0]["input"] == {"repoName": "facebook/react"}
        assert content[1]["tool_use_id"] == content[0]["id"]
        assert content[1]["is_error"] is False
        assert content[2]["text"].startswith("The React repository")

    def test_the_turn_ends_with_end_turn(self):
        ir, _ = _read(_EVENTS)

        written, _ = _write(ir)

        (delta,) = [e for e in written if e["type"] == "message_delta"]
        assert delta["delta"]["stop_reason"] == "end_turn"

    def test_a_finish_that_says_tool_calls_still_ends_the_turn(self):
        """A Responses upstream finishes an MCP turn with ``tool_calls``."""
        ir, _ = _read(_EVENTS)
        for event in ir:
            if event["type"] == "finish":
                event["finish_reason"] = {"reason": "tool_calls"}

        written, _ = _write(ir)

        (delta,) = [e for e in written if e["type"] == "message_delta"]
        assert delta["delta"]["stop_reason"] == "end_turn"


class TestACallStillToRun:
    @staticmethod
    def _without_result() -> list[dict[str, Any]]:
        return [
            e
            for e in _EVENTS
            if not (
                e.get("content_block", {}).get("type") == "mcp_tool_result"
                or (e.get("type") == "content_block_stop" and e["index"] == 2)
            )
        ]

    def test_a_pending_call_is_written_as_a_bare_mcp_tool_use(self):
        ir, _ = _read(self._without_result())
        for event in ir:
            if event["type"] == "finish":
                event["finish_reason"] = {"reason": "tool_calls"}

        written, _ = _write(ir)

        starts = [
            e["content_block"]
            for e in written
            if e["type"] == "content_block_start"
            and e["content_block"]["type"].startswith("mcp_")
        ]
        assert [b["type"] for b in starts] == ["mcp_tool_use"]
        (delta,) = [e for e in written if e["type"] == "message_delta"]
        assert delta["delta"]["stop_reason"] == "tool_use"

    def test_a_call_that_names_no_server_is_a_plain_tool_use_with_a_report(self):
        ir, _ = _read(_EVENTS)
        for event in ir:
            if event["type"] == "tool_call_start":
                del event["tool_group"]

        written, sink = _write(ir)

        types = [
            e["content_block"]["type"]
            for e in written
            if e["type"] == "content_block_start"
        ]
        assert "tool_use" in types and "mcp_tool_use" not in types
        assert [w.code for w in sink if w.code == DOWNGRADED] == [DOWNGRADED]
