"""An MCP ``CallToolResult`` as the text a model reads, and back (#1862)."""

from __future__ import annotations

import json

import pytest

from llm_rosetta.conversion_warnings import DOWNGRADED, WarningSink, recording_to
from llm_rosetta.ir.tools.mcp_call_result import (
    call_tool_result_json,
    read_call_tool_result,
)


def _wrapped(**call_result) -> dict:
    return {"call_tool_result_json": json.dumps(call_result)}


class TestRead:
    def test_text_blocks_are_the_text_one_per_line(self):
        result = _wrapped(
            content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        )

        assert read_call_tool_result(result) == ("a\nb", False)

    def test_is_error_is_the_flag(self):
        result = _wrapped(isError=True, content=[{"type": "text", "text": "boom"}])

        assert read_call_tool_result(result) == ("boom", True)

    def test_another_block_is_kept_as_its_json(self):
        block = {"type": "image", "data": "x", "mimeType": "image/png"}

        text, _ = read_call_tool_result(_wrapped(content=[block]))

        assert json.loads(text) == block

    def test_a_string_is_itself(self):
        assert read_call_tool_result("found") == ("found", False)

    def test_an_object_without_the_key_is_dumped(self):
        assert read_call_tool_result({"result": "x"}) == ('{"result": "x"}', False)

    @pytest.mark.parametrize(
        "raw", ["not json", '"a string"', '{"content": "no list"}']
    )
    def test_a_json_that_is_not_a_call_tool_result_is_the_raw_text(self, raw):
        assert read_call_tool_result({"call_tool_result_json": raw}) == (raw, False)

    @pytest.mark.parametrize("value", [None, 3, []])
    def test_anything_else_is_empty(self, value):
        assert read_call_tool_result(value) == ("", False)


class TestWrite:
    def test_a_string_is_one_text_block(self):
        payload = json.loads(call_tool_result_json("found", False))

        assert payload == {"content": [{"type": "text", "text": "found"}]}

    def test_an_error_says_so(self):
        payload = json.loads(call_tool_result_json("boom", True))

        assert payload["isError"] is True

    def test_text_parts_are_text_blocks(self):
        parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]

        payload = json.loads(call_tool_result_json(parts, False))

        assert [b["text"] for b in payload["content"]] == ["a", "b"]

    def test_another_part_is_its_json_text_with_a_report(self):
        sink = WarningSink()

        with recording_to(sink):
            payload = json.loads(
                call_tool_result_json([{"type": "image", "image_url": "u"}], False)
            )

        assert payload["content"][0]["type"] == "text"
        assert [w.code for w in sink] == [DOWNGRADED]

    def test_what_is_written_reads_back(self):
        text = "line one\nline two"

        wrapped = {"call_tool_result_json": call_tool_result_json(text, True)}

        assert read_call_tool_result(wrapped) == (text, True)
