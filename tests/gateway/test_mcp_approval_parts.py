"""The gateway asks and reads approvals as IR parts, not as Responses dicts (#1862).

``mcp_approval.py`` builds the question as an ``ApprovalRequestPart`` and reads
the client's history into ``ApprovalRequestPart`` / ``ApprovalResponsePart``;
the Responses spelling comes from the core item functions, so the gateway no
longer owns a second copy of that shape.
"""

from __future__ import annotations

from typing import Any

import pytest
from _mcp_world import _body, _chat, _run, _World, install

from llm_rosetta_gateway.proxy.mcp_approval import (
    approval_id,
    approval_request_item,
    approval_request_part,
    call_of,
    scan,
)
from llm_rosetta_gateway.proxy.mcp_loop import McpCall


def _call(**kw: Any) -> McpCall:
    return McpCall("c1", "wiki", "danger", kw.pop("arguments", {"path": "/"}), **kw)


class TestTheQuestionIsAPart:
    def test_it_names_the_tool_its_server_and_the_real_arguments(self) -> None:
        call = _call(arguments={"b": 2, "a": 1})
        part = approval_request_part(call)
        assert part == {
            "type": "approval_request",
            "approval_id": approval_id(call),
            "tool_name": "danger",
            "tool_input": {"b": 2, "a": 1},
            "tool_group": "wiki",
        }

    def test_arguments_that_were_not_an_object_ride_as_raw(self) -> None:
        part = approval_request_part(_call(arguments={}, raw_arguments="[1, 2]"))
        assert part["raw_arguments"] == "[1, 2]" and part["tool_input"] == {}

    def test_the_responses_item_is_that_part_written(self) -> None:
        call = _call()
        item = approval_request_item(call)
        assert item["id"] == approval_request_part(call)["approval_id"]
        assert (item["server_label"], item["name"]) == ("wiki", "danger")

    def test_the_call_is_rebuilt_from_the_part(self) -> None:
        call = _call(arguments={"path": "/tmp"})
        rebuilt = call_of(approval_request_part(call), "mcpr_x")
        assert (rebuilt.server, rebuilt.tool, dict(rebuilt.arguments)) == (
            "wiki",
            "danger",
            {"path": "/tmp"},
        )


class TestTheHistoryIsRead:
    def _history(self, approve: Any) -> list[dict[str, Any]]:
        request = approval_request_item(_call())
        return [
            request,
            {
                "type": "mcp_approval_response",
                "approval_request_id": request["id"],
                "approve": approve,
                "reason": "because",
            },
        ]

    def test_requests_and_answers_are_parts(self) -> None:
        items = self._history(True)
        found = scan(items)
        _, request = found.requests[items[0]["id"]]
        _, answer = found.responses[items[0]["id"]]
        assert request["type"] == "approval_request"
        assert request["tool_name"] == "danger" and request["tool_group"] == "wiki"
        assert answer["type"] == "approval_response"
        assert answer["approved"] is True and answer["reason"] == "because"

    @pytest.mark.parametrize("approve", ["true", "false", 1, None])
    def test_only_a_real_true_approves(self, approve: Any) -> None:
        items = self._history(approve)
        _, answer = scan(items).responses[items[0]["id"]]
        assert answer["approved"] is False


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        return install(monkeypatch, _World(script))

    return make


class TestAnAnswerThatIsNotATrueBoolean:
    def test_it_does_not_release_the_call(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("done")])
        _, data, _ = _run(w, _body(approval=None))
        request = data["output"][0]
        question = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "q"}],
        }
        answer = {
            "type": "mcp_approval_response",
            "approval_request_id": request["id"],
            "approve": "false",
        }
        _, data, _ = _run(
            w, {**_body(approval=None), "input": [question, request, answer]}
        )
        assert w.mcp_calls == []
        assert data["output"][0]["status"] == "failed"
