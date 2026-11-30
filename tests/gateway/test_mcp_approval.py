"""The approval of the calls of an MCP server the gateway runs (#1862).

A gated call is held and the client is asked, in its own shape, about the call
the model actually made; the carried request item is what the gateway runs once
it is answered.  These tests cover the pieces: the id, the item, the reading of
the history, and what is refused.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_rosetta_gateway.proxy.mcp_approval import (
    DENIED,
    ApprovalError,
    approval_id,
    approval_request_item,
    call_id_for,
    check,
    denial_text,
    executed_item,
    scan,
    to_call,
)
from llm_rosetta_gateway.proxy.mcp_loop import McpCall, McpResult, McpServer

SERVERS = {"wiki": McpServer("https://m.example", {}, frozenset({"ask", "danger"}))}
GATED: dict[str, Any] = {"wiki": {"danger"}}


def _call(call_id: str = "c1", tool: str = "danger", **kw: Any) -> McpCall:
    return McpCall(
        call_id,
        kw.pop("server", "wiki"),
        tool,
        kw.pop("arguments", {"path": "/"}),
        **kw,
    )


def _request(call: McpCall | None = None) -> dict[str, Any]:
    return approval_request_item(call or _call())


def _answer(request: dict[str, Any], approve: bool = True, **kw: Any) -> dict[str, Any]:
    return {
        "type": "mcp_approval_response",
        "approval_request_id": request["id"],
        "approve": approve,
        **kw,
    }


class TestTheRequest:
    def test_it_is_built_from_the_real_call(self) -> None:
        item = _request(_call(arguments={"b": 2, "a": 1}))
        assert item["type"] == "mcp_approval_request"
        assert item["server_label"] == "wiki" and item["name"] == "danger"
        assert json.loads(item["arguments"]) == {"b": 2, "a": 1}
        assert item["id"].startswith("mcpr_")

    def test_arguments_that_did_not_parse_are_carried_as_they_came(self) -> None:
        item = _request(_call(arguments={}, raw_arguments="{broken"))
        assert item["arguments"] == "{broken"

    def test_the_id_is_the_same_for_the_same_call_and_new_for_a_later_one(self) -> None:
        assert approval_id(_call("c1")) == approval_id(_call("c1"))
        # An identical call made again has its own call id, so it asks again.
        assert approval_id(_call("c1")) != approval_id(_call("c2"))
        assert approval_id(_call("c1", arguments={"a": 1})) != approval_id(
            _call("c1", arguments={"a": 2})
        )

    def test_the_order_of_keys_does_not_change_the_id(self) -> None:
        assert approval_id(_call(arguments={"a": 1, "b": 2})) == approval_id(
            _call(arguments={"b": 2, "a": 1})
        )

    def test_the_call_that_runs_it_has_a_derived_id(self) -> None:
        request = _request()
        assert call_id_for(request["id"]) == "mcp_" + request["id"][5:]


class TestReadingTheHistory:
    def test_an_answered_request_is_pending_until_its_call_has_run(self) -> None:
        request = _request()
        items = [request, _answer(request)]
        assert scan(items).pending == [request["id"]]

    def test_one_approval_covers_one_call(self) -> None:
        request = _request()
        ran = {"type": "mcp_call", "id": "x", "approval_request_id": request["id"]}
        found = scan([request, _answer(request), ran])
        assert found.pending == [] and request["id"] in found.spent

    def test_an_identical_later_call_is_a_new_question(self) -> None:
        first, second = _request(_call("c1")), _request(_call("c2"))
        ran = {"type": "mcp_call", "id": "x", "approval_request_id": first["id"]}
        found = scan([first, _answer(first), ran, second, _answer(second)])
        assert found.pending == [second["id"]]


class TestWhatIsRefused:
    def _check(self, items: list[Any]) -> None:
        check(items, scan(items), SERVERS, GATED)

    def test_a_clean_history_passes(self) -> None:
        request = _request()
        self._check([request, _answer(request)])

    def test_a_response_with_no_request_in_the_history(self) -> None:
        with pytest.raises(ApprovalError, match="not in the history"):
            self._check(
                [
                    {
                        "type": "mcp_approval_response",
                        "approval_request_id": "mcpr_x",
                        "approve": True,
                    }
                ]
            )

    def test_a_carried_item_cannot_release_a_call_to_an_undeclared_tool(self) -> None:
        request = _request(_call(tool="delete_everything"))
        with pytest.raises(ApprovalError, match="does not declare"):
            self._check([request, _answer(request)])

    def test_nor_to_an_undeclared_server(self) -> None:
        request = _request(_call(server="elsewhere"))
        with pytest.raises(ApprovalError, match="does not declare"):
            self._check([request, _answer(request)])

    def test_nor_to_a_tool_that_needs_no_approval_here(self) -> None:
        request = _request(_call(tool="ask"))
        with pytest.raises(ApprovalError, match="needs no approval"):
            self._check([request, _answer(request)])

    def test_a_request_left_unanswered_at_the_end(self) -> None:
        request = _request()
        with pytest.raises(ApprovalError, match="not answered") as info:
            self._check([{"type": "message"}, request])
        assert "'danger'" in str(info.value) and "'wiki'" in str(info.value)
        assert (
            '"path"' not in str(info.value)
            and "/" not in str(info.value).split("'wiki'")[-1]
        )

    def test_a_request_left_unanswered_in_the_middle_is_not_an_error(self) -> None:
        request = _request()
        self._check([request, {"type": "message"}])

    def test_the_messages_never_hold_the_arguments(self) -> None:
        request = _request(_call(tool="nope", arguments={"secret": "hunter2"}))
        with pytest.raises(ApprovalError) as info:
            self._check([request, _answer(request)])
        assert "hunter2" not in str(info.value)


class TestRunningAnApproval:
    def test_the_call_is_rebuilt_from_the_carried_item(self) -> None:
        request = _request(_call(arguments={"path": "/tmp"}))
        call = to_call(request, request["id"])
        assert (call.server, call.tool, dict(call.arguments)) == (
            "wiki",
            "danger",
            {"path": "/tmp"},
        )
        assert call.call_id == call_id_for(request["id"]) and call.raw_arguments is None

    def test_arguments_that_are_not_an_object_are_kept_as_raw(self) -> None:
        request = dict(_request(), arguments="[1, 2]")
        call = to_call(request, request["id"])
        assert call.raw_arguments == "[1, 2]" and dict(call.arguments) == {}

    def test_an_executed_item_carries_its_approval_and_result(self) -> None:
        call = _call("mcp_1")
        ok = executed_item(call, "mcpr_1", McpResult("mcp_1", "fine", False))
        bad = executed_item(call, "mcpr_1", McpResult("mcp_1", "boom", True))
        assert ok["approval_request_id"] == "mcpr_1" and ok["output"] == "fine"
        assert ok["status"] == "completed" and "error" not in ok
        assert (
            bad["error"] == {"type": "mcp_tool_execution_error", "content": "boom"}
            and bad["status"] == "failed"
            and "output" not in bad
        )

    def test_a_denial_is_text_for_the_model(self) -> None:
        assert denial_text({}) == DENIED
        assert denial_text({"reason": "too risky"}) == f"{DENIED}: too risky"
        assert len(denial_text({"reason": "x" * 1000})) < 300
