"""The MCP listing and approval parts, and the Responses items that carry them (#1862).

``mcp_list_tools``, ``mcp_approval_request`` and ``mcp_approval_response`` are
IR parts.  A listing's tools carry ``annotations`` with the read-only hint in one
spelling, whichever source the listing came from.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from llm_rosetta.ir.tools import is_read_only, listed_tool, normalize_annotations
from llm_rosetta.pipeline import ConversionPipeline

_USER = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "hi"}],
}
LISTING = {
    "type": "mcp_list_tools",
    "id": "mcpl_1",
    "server_label": "wiki",
    "tools": [
        {
            "name": "ask",
            "description": "ask a question",
            "input_schema": {"type": "object"},
            "annotations": {"read_only": True},
        },
        {"name": "write", "input_schema": {"type": "object"}, "annotations": None},
    ],
}
REQUEST = {
    "type": "mcp_approval_request",
    "id": "mcpr_1",
    "server_label": "wiki",
    "name": "ask",
    "arguments": '{"q": "x"}',
}
RESPONSE = {
    "type": "mcp_approval_response",
    "approval_request_id": "mcpr_1",
    "approve": True,
    "reason": "ok",
}


def _history(*items: dict[str, Any]) -> dict[str, Any]:
    return {"model": "m", "input": [_USER, *items]}


def _ir(*items: dict[str, Any]) -> dict[str, Any]:
    pipe = ConversionPipeline("open_responses", "open_responses", baseline=False)
    return pipe.read_request(copy.deepcopy(_history(*items)))


def _parts(ir: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for m in ir["messages"] for p in m["content"] if p["type"] != "text"]


class TestAnnotations:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ({"readOnlyHint": True}, {"read_only": True}),
            ({"read_only": True}, {"read_only": True}),
            ({"readOnlyHint": False}, {"read_only": False}),
            ({"read_only": "yes"}, {}),
            (
                {"destructiveHint": True, "readOnlyHint": True},
                {"destructiveHint": True, "read_only": True},
            ),
            (None, {}),
            ("x", {}),
        ],
    )
    def test_both_spellings_become_one(
        self, raw: Any, expected: dict[str, Any]
    ) -> None:
        assert normalize_annotations(raw) == expected

    def test_a_carried_listing_and_a_fetched_one_read_the_same(self) -> None:
        carried = listed_tool(
            {
                "name": "ask",
                "input_schema": {"type": "object"},
                "annotations": {"read_only": True},
            }
        )
        fetched = listed_tool(
            {
                "name": "ask",
                "inputSchema": {"type": "object"},
                "annotations": {"readOnlyHint": True},
            }
        )
        assert carried == fetched
        assert carried is not None and is_read_only(carried)

    def test_a_tool_without_annotations_is_not_read_only(self) -> None:
        tool = listed_tool({"name": "w", "inputSchema": {}})
        assert tool is not None and not is_read_only(tool)

    def test_a_tool_without_a_name_is_not_a_tool(self) -> None:
        assert listed_tool({"inputSchema": {}}) is None


class TestReading:
    def test_a_listing_is_an_assistant_part_with_normalized_annotations(self) -> None:
        ir = _ir(LISTING)
        (part,) = _parts(ir)
        assert part["type"] == "mcp_listing" and part["server"] == "wiki"
        assert [t["name"] for t in part["tools"]] == ["ask", "write"]
        assert part["tools"][0]["annotations"] == {"read_only": True}
        assert "annotations" not in part["tools"][1]
        assert ir["messages"][-1]["role"] == "assistant"

    def test_an_approval_request_parses_its_arguments(self) -> None:
        (part,) = _parts(_ir(REQUEST))
        assert part == {
            "type": "approval_request",
            "approval_id": "mcpr_1",
            "tool_name": "ask",
            "tool_group": "wiki",
            "tool_input": {"q": "x"},
        }

    def test_an_unparsable_argument_text_follows_the_one_fallback_shape(self) -> None:
        (part,) = _parts(_ir(dict(REQUEST, arguments="{broken")))
        assert part["tool_input"] == {} and part["raw_arguments"] == "{broken"

    def test_an_approval_response_is_a_user_part(self) -> None:
        ir = _ir(RESPONSE)
        (part,) = _parts(ir)
        assert part == {
            "type": "approval_response",
            "approval_id": "mcpr_1",
            "approved": True,
            "reason": "ok",
        }
        assert ir["messages"][-1]["role"] == "user"

    def test_a_denial_is_read_as_not_approved(self) -> None:
        (part,) = _parts(_ir(dict(RESPONSE, approve=False, reason=None)))
        assert part["approved"] is False and "reason" not in part


class TestSameFormatRoundTrip:
    @pytest.mark.parametrize(
        "item", [LISTING, REQUEST, RESPONSE], ids=lambda i: i["type"]
    )
    def test_the_item_is_written_back(self, item: dict[str, Any]) -> None:
        """A target that takes MCP natively replays the item."""
        pipe = ConversionPipeline(
            "open_responses", "openai--open_responses", baseline=False
        )
        body = pipe.convert_request(copy.deepcopy(_history(item)))
        written = body["input"][-1]
        assert written["type"] == item["type"]
        assert written.get("id") == item.get("id")
        for key in ("server_label", "name", "approval_request_id", "approve", "reason"):
            if key in item and item[key] is not None:
                assert written[key] == item[key]
        if item is REQUEST:
            assert json.loads(written["arguments"]) == {"q": "x"}
        if item is LISTING:
            assert written["tools"][0]["annotations"] == {"read_only": True}
        assert pipe.warnings == []


class TestOtherFormats:
    """No writer but Responses writes them; a target without MCP gets none.

    A listing is context the target has no place for, so it is dropped with a
    warning.  An approval is consumed without one only when the call it gated
    ran (``test_mcp_call_items.py``); a loose one is reported.
    """

    @pytest.mark.parametrize(
        "target",
        [
            "open_responses",
            "chat_completions",
            "messages",
            "google_generate",
            "google_interactions",
        ],
    )
    def test_a_listing_is_dropped_with_a_warning_not_an_error(
        self, target: str
    ) -> None:
        pipe = ConversionPipeline("open_responses", target, baseline=False)
        body = pipe.convert_request(copy.deepcopy(_history(LISTING)))
        assert "mcp_list_tools" not in json.dumps(body)
        assert any(w.code == "dropped" for w in pipe.warnings)

    @pytest.mark.parametrize(
        "target",
        [
            "open_responses",
            "chat_completions",
            "messages",
            "google_generate",
            "google_interactions",
        ],
    )
    @pytest.mark.parametrize("item", [REQUEST, RESPONSE], ids=lambda i: i["type"])
    def test_a_loose_approval_item_is_dropped_with_a_warning_that_names_no_arguments(
        self, target: str, item: dict[str, Any]
    ) -> None:
        """Nothing in the history settled it, so the drop is reported."""
        pipe = ConversionPipeline("open_responses", target, baseline=False)
        history = [REQUEST, item] if item is RESPONSE else [item]
        body = pipe.convert_request(copy.deepcopy(_history(*history)))
        assert "mcp_approval" not in json.dumps(body)
        texts = [str(w) for w in pipe.warnings if "pproval" in str(w)]
        assert texts and all("wiki" in t and "ask" in t for t in texts)
        assert not any('"q"' in t or "x" == t for t in texts)
