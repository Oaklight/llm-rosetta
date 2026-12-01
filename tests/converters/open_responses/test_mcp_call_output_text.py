"""An MCP result of text blocks is the ``mcp_call``'s text, not a JSON dump (#1862).

A Messages ``mcp_tool_result`` reads as IR text parts.  Written onto a
Responses ``mcp_call``, ``merge_call_result`` dumped the list, so ``output``
was ``'[{"type": "text", "text": "..."}]'`` instead of the text a model reads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.converters.llm.open_responses import mcp_items
from llm_rosetta.pipeline import ConversionPipeline

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2] / "fixtures" / "anthropic_mcp_live.json"
    ).read_text(encoding="utf-8")
)
_CONTENT = _LIVE["response_without_listing"]["content"]
_TEXT = _CONTENT[1]["content"][0]["text"]
_OPENAI = "openai--open_responses"


def _text(*lines: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": line} for line in lines]


class TestResultText:
    def test_a_string_is_itself(self):
        assert mcp_items.result_text("found") == "found"

    def test_text_blocks_are_their_text_one_per_line(self):
        assert mcp_items.result_text(_text("a", "b")) == "a\nb"

    def test_one_text_block_is_its_text(self):
        assert mcp_items.result_text(_text("only")) == "only"

    @pytest.mark.parametrize(
        "value",
        [
            [{"type": "text", "text": "a"}, {"type": "image", "image_url": "u"}],
            [],
            {"a": 1},
            None,
        ],
        ids=["a non-text block", "empty", "an object", "none"],
    )
    def test_anything_else_is_dumped(self, value):
        assert mcp_items.result_text(value) == json.dumps(value)


class TestMergeCallResult:
    def test_the_output_is_the_text(self):
        item: dict[str, Any] = {"type": "mcp_call"}

        mcp_items.merge_call_result(item, {"result": _text("a", "b")})

        assert item["output"] == "a\nb"
        assert item["status"] == "completed"

    def test_an_error_carries_the_text(self):
        item: dict[str, Any] = {"type": "mcp_call"}

        mcp_items.merge_call_result(item, {"result": _text("boom"), "is_error": True})

        assert item["error"] == {
            "type": "mcp_tool_execution_error",
            "content": "boom",
        }
        assert item["status"] == "failed"


class TestFromMessages:
    def test_a_live_mcp_result_reaches_a_responses_call_as_text(self):
        body = {
            "model": "claude-test",
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": "read it"},
                {"role": "assistant", "content": _CONTENT},
                {"role": "user", "content": "and?"},
            ],
        }
        pipe = ConversionPipeline("messages", _OPENAI, baseline=False)

        out = pipe.convert_request(body)

        (call,) = [i for i in out["input"] if i.get("type") == "mcp_call"]
        assert call["output"] == _TEXT
        assert not call["output"].startswith("[")

    def test_an_error_result_reaches_a_responses_call_as_text(self):
        content = json.loads(json.dumps(_CONTENT))
        content[1]["is_error"] = True
        body = {
            "model": "claude-test",
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": "read it"},
                {"role": "assistant", "content": content},
                {"role": "user", "content": "and?"},
            ],
        }
        pipe = ConversionPipeline("messages", _OPENAI, baseline=False)

        out = pipe.convert_request(body)

        (call,) = [i for i in out["input"] if i.get("type") == "mcp_call"]
        assert call["error"]["content"] == _TEXT
