"""A gated MCP call is held, the client approves it, and the gateway runs it (#1862 E2).

Decision record: https://github.com/Oaklight/llm-rosetta/issues/1862#issuecomment-7271795156.
The tests drive the whole non-streaming path with a scripted Chat Completions
upstream, as ``test_mcp_exec_loop.py`` does.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from _mcp_world import _body, _chat, _run, _types, _World, install


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        return install(monkeypatch, _World(script))

    return make


QUESTION = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "what is a gateway?"}],
}


def _ask(world: _World, calls: list[tuple[str, str, dict]], **options: Any):
    """The first request: the model calls tools that need approval."""
    status, data, _ = _run(world, _body(approval=None), **options)
    assert status == 200
    return data["output"]


def _answer(
    requests: list[dict], *, approve: bool = True, reason: str | None = None
) -> dict[str, Any]:
    """The client's next request: the question, what it was asked, and its answers."""
    items: list[dict[str, Any]] = [QUESTION, *requests]
    for r in requests:
        response: dict[str, Any] = {
            "type": "mcp_approval_response",
            "approval_request_id": r["id"],
            "approve": approve,
        }
        if reason:
            response["reason"] = reason
        items.append(response)
    return {**_body(approval=None), "input": items}


class TestHoldAndRelease:
    def test_a_gated_call_is_not_run_until_it_is_approved(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})])])
        output = _ask(w, [])
        assert [i["type"] for i in output] == ["mcp_approval_request"]
        assert w.mcp_calls == []

    def test_the_approved_call_runs_with_the_arguments_the_request_carried(
        self, world
    ) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        request = _ask(w, [])[0]
        status, data, _ = _run(w, _answer([request]))
        assert status == 200
        assert _types(data) == ["mcp_call", "message"]
        call = data["output"][0]
        assert call["approval_request_id"] == request["id"]
        assert call["output"] == "result of ask" and call["status"] == "completed"
        assert w.mcp_calls == [("ask", {"q": "x"})]

    def test_the_model_is_given_the_result_after_the_approval(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("done")])
        request = _ask(w, [])[0]
        _run(w, _answer([request]))
        second = w.upstream_bodies[-1]
        assert [m["role"] for m in second["messages"]][-2:] == ["assistant", "tool"]
        assert "result of ask" in json.dumps(second["messages"][-1])

    def test_a_denied_call_is_not_run_and_the_model_reads_the_denial(
        self, world
    ) -> None:
        w = world([_chat(calls=[("c1", "ask", {})]), _chat("understood")])
        request = _ask(w, [])[0]
        _, data, _ = _run(w, _answer([request], approve=False, reason="not now"))
        assert w.mcp_calls == []
        call = data["output"][0]
        assert call["type"] == "mcp_call" and call["status"] == "failed"
        assert call["error"] == {
            "type": "mcp_tool_execution_error",
            "content": "denied by user: not now",
        }
        assert "denied by user" in json.dumps(w.upstream_bodies[-1]["messages"][-1])

    def test_a_settled_denial_leaves_no_warning_in_the_conversion(self) -> None:
        from llm_rosetta.api import ConversionPipeline

        request = {
            "type": "mcp_approval_request",
            "id": "mcpr_1",
            "server_label": "wiki",
            "name": "ask",
            "arguments": "{}",
        }
        history = [
            QUESTION,
            request,
            {
                "type": "mcp_approval_response",
                "approval_request_id": "mcpr_1",
                "approve": False,
            },
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "server_label": "wiki",
                "name": "ask",
                "arguments": "{}",
                "approval_request_id": "mcpr_1",
                "error": "denied by user",
                "status": "failed",
            },
        ]
        pipe = ConversionPipeline("open_responses", "chat_completions", baseline=False)
        ir = pipe.read_request({**_body(), "input": history})
        pipe.write_request(ir)
        assert not [w for w in pipe.warnings if "approval" in str(w)]

    def test_the_same_call_made_again_asks_again(self, world) -> None:
        w = world(
            [
                _chat(calls=[("c1", "ask", {"q": "x"})]),
                _chat(calls=[("c2", "ask", {"q": "x"})]),
            ]
        )
        first = _ask(w, [])[0]
        _, data, _ = _run(w, _answer([first]))
        # The model asked for the same call again: a new question, a new id.
        assert _types(data) == ["mcp_call", "mcp_approval_request"]
        assert data["output"][1]["id"] != first["id"]
        assert w.mcp_calls == [("ask", {"q": "x"})]  # ran once

    def test_parallel_gated_calls_each_get_their_own_request(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "a"}), ("c2", "ask", {"q": "b"})])])
        output = _ask(w, [])
        assert [i["type"] for i in output] == ["mcp_approval_request"] * 2
        assert output[0]["id"] != output[1]["id"]
        assert {json.loads(i["arguments"])["q"] for i in output} == {"a", "b"}
        assert w.mcp_calls == []


class TestWhatTheGatewayRefuses:
    def test_a_request_left_unanswered_at_the_end_is_a_400(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {})])])
        request = _ask(w, [])[0]
        status, data, _ = _run(
            w, {**_body(approval=None), "input": [QUESTION, request]}
        )
        assert status == 400
        assert "ask" in json.dumps(data) and "wiki" in json.dumps(data)

    def test_a_response_with_no_request_is_a_400(self, world) -> None:
        w = world([])
        body = {
            **_body(approval=None),
            "input": [
                QUESTION,
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": "mcpr_nope",
                    "approve": True,
                },
            ],
        }
        status, _, _ = _run(w, body)
        assert status == 400 and w.mcp_calls == []

    def test_an_approval_for_a_tool_the_request_does_not_declare_is_a_400(
        self, world
    ) -> None:
        w = world([_chat(calls=[("c1", "ask", {})])])
        request = dict(_ask(w, [])[0], name="elsewhere")
        status, data, _ = _run(w, _answer([request]))
        assert status == 400 and w.mcp_calls == []
        assert "elsewhere" in json.dumps(data)

    def test_an_approval_for_a_tool_that_needs_none_is_a_400(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {})])])
        request = _ask(w, [])[0]
        # The same history sent to a request whose server declares no approval.
        body = _answer([request])
        body["tools"][1]["require_approval"] = "never"
        status, _, _ = _run(w, body)
        assert status == 400 and w.mcp_calls == []

    def test_the_400_does_not_carry_the_arguments(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "secret-argument"})])])
        request = _ask(w, [])[0]
        status, data, _ = _run(
            w, {**_body(approval=None), "input": [QUESTION, request]}
        )
        assert status == 400 and "secret-argument" not in json.dumps(data)


class TestTheOptOut:
    def test_allow_permission_widening_runs_the_call_without_asking(
        self, world
    ) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("done")])
        status, data, _ = _run(w, _body(approval=None), allow_permission_widening=True)
        assert status == 200 and _types(data) == ["mcp_call", "message"]
        assert w.mcp_calls == [("ask", {"q": "x"})]


class TestTheTurnAfterAnApproval:
    """The approval between the reasoning and the call must not split the turn."""

    LISTING = {"wiki": [{"name": "ask", "input_schema": {"type": "object"}}]}

    @staticmethod
    def _history(with_approval: bool) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [
            QUESTION,
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "think"}],
                "encrypted_content": "ENC",
            },
        ]
        if with_approval:
            items += [
                {
                    "type": "mcp_approval_request",
                    "id": "mcpr_1",
                    "server_label": "wiki",
                    "name": "ask",
                    "arguments": '{"q": 1}',
                },
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": "mcpr_1",
                    "approve": True,
                },
            ]
        items.append(
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "server_label": "wiki",
                "name": "ask",
                "arguments": '{"q": 1}',
                "output": "RES",
                "status": "completed",
                **({"approval_request_id": "mcpr_1"} if with_approval else {}),
            }
        )
        return items

    @pytest.mark.parametrize(
        "target", ["chat_completions", "messages", "google_generate"]
    )
    def test_the_target_gets_the_same_turn_with_or_without_the_approval(
        self, target: str
    ) -> None:
        from llm_rosetta.api import ConversionPipeline

        def write(with_approval: bool) -> tuple[Any, Any]:
            pipe = ConversionPipeline(
                "open_responses", target, baseline=False, mcp_executor=True
            )
            ir = pipe.read_request(
                {**_body(approval=None), "input": self._history(with_approval)}
            )
            out = pipe.write_request(ir, mcp_listings=self.LISTING)
            body = out.get("messages") or out.get("contents")
            return body, [str(w) for w in pipe.warnings]

        with_approval, warnings = write(True)
        without, _ = write(False)
        assert with_approval == without
        assert not [w for w in warnings if "approval" in w]


class TestSeveralServers:
    def test_an_ungated_server_runs_and_a_gated_one_is_asked_in_the_same_turn(
        self, world, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from _mcp_world import URL, _Tool
        from llm_rosetta_gateway.proxy import mcp_resolve
        from llm_rosetta_gateway.transport.mcp_fetch import FetchedListing

        w = world(
            [
                _chat(calls=[("c1", "look", {"q": "a"}), ("c2", "ask", {"q": "b"})]),
            ]
        )

        async def fetch(url, *, headers, policy):
            tools = [_Tool("look")] if url.endswith("/docs") else [_Tool("ask")]
            return FetchedListing(tools=tools, ttl_s=0.0)

        monkeypatch.setattr(mcp_resolve, "fetch_tools", fetch)
        body = _body(approval=None)
        body["tools"].append(
            {
                "type": "mcp",
                "server_label": "docs",
                "server_url": URL + "/docs",
                "require_approval": "never",
            }
        )
        _, data, _ = _run(w, body)
        assert _types(data) == ["mcp_call", "mcp_approval_request"]
        assert data["output"][0]["server_label"] == "docs"
        assert data["output"][1]["server_label"] == "wiki"
        assert w.mcp_calls == [("look", {"q": "a"})]


class TestArgumentsThatAreNotJson:
    def test_the_request_carries_the_text_and_the_call_does_not_run(
        self, world
    ) -> None:
        w = world([_chat(), _chat("sorry")])
        payload = _chat(calls=[("c1", "ask", {})])
        payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
            "not json {"
        )
        w.script[0] = payload
        output = _ask(w, [])
        assert output[0]["type"] == "mcp_approval_request"
        assert output[0]["arguments"] == "not json {"
        _, data, _ = _run(w, _answer([output[0]]))
        assert w.mcp_calls == []
        assert data["output"][0]["status"] == "failed"


class TestWhatIsLogged:
    @pytest.mark.parametrize("approve", [True, False])
    def test_an_approval_the_gateway_settled_is_not_reported_as_dropped(
        self, world, caplog: pytest.LogCaptureFixture, approve: bool
    ) -> None:
        w = world([_chat(calls=[("c1", "ask", {})]), _chat("ok")])
        request = _ask(w, [])[0]
        caplog.clear()
        with caplog.at_level("WARNING"):
            _run(w, _answer([request], approve=approve))
        assert not [r for r in caplog.records if "pproval" in r.getMessage()]
