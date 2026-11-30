"""A client declares an MCP server the upstream cannot run (#1862).

The gateway runs the calls on the client's behalf: the upstream's call to a
server's tool comes back to the client as an executed ``mcp_call``.  The tests
drive the whole non-streaming path with a scripted Chat Completions upstream, a
fake MCP server listing, and a fake ``call_tool``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from _mcp_world import (
    URL,
    CalledTool,
    ExecPolicy,
    _body,
    _chat,
    _run,
    _types,
    _World,
    install,
)
from llm_rosetta_gateway.transport.mcp_fetch import FetchRefused


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        return install(monkeypatch, _World(script))

    return make


class TestTheLoop:
    def test_the_upstreams_call_is_run_and_comes_back_as_an_executed_mcp_call(
        self, world
    ) -> None:
        w = world(
            [
                _chat(calls=[("call_1", "ask", {"q": "x"})]),
                _chat("A gateway is a node."),
            ]
        )
        status, data, profile = _run(w, _body())
        assert status == 200 and data["status"] == "completed"
        assert _types(data) == ["mcp_call", "message"]
        call = data["output"][0]
        assert call["server_label"] == "wiki" and call["name"] == "ask"
        assert json.loads(call["arguments"]) == {"q": "x"}
        assert call["output"] == "result of ask" and call["status"] == "completed"
        assert w.mcp_calls == [("ask", {"q": "x"})]
        assert profile["mcp_steps"] == 2 and profile["mcp_calls"] == 1

    def test_the_model_is_given_the_result_in_the_second_step(self, world) -> None:
        w = world([_chat(calls=[("call_1", "ask", {"q": "x"})]), _chat("done")])
        _run(w, _body())
        first, second = w.upstream_bodies
        assert [t["function"]["name"] for t in first["tools"]][0] == "mine"
        assert any("ask" in t["function"]["name"] for t in first["tools"])
        roles = [m["role"] for m in second["messages"]]
        assert roles[-2:] == ["assistant", "tool"]
        assert "result of ask" in json.dumps(second["messages"][-1])

    def test_usage_is_the_sum_of_the_steps(self, world) -> None:
        w = world(
            [_chat(calls=[("c", "ask", {})], usage=(10, 5)), _chat("ok", usage=(30, 7))]
        )
        _, data, _ = _run(w, _body())
        assert (
            data["usage"]["input_tokens"] == 40 and data["usage"]["output_tokens"] == 12
        )

    def test_a_request_with_no_mcp_call_in_the_answer_is_one_step(self, world) -> None:
        w = world([_chat("no tools needed")])
        status, data, profile = _run(w, _body())
        assert _types(data) == ["message"] and len(w.upstream_bodies) == 1
        assert w.mcp_calls == []
        assert profile.get("mcp_steps") == 1

    def test_a_plain_function_call_is_never_run_by_the_gateway(self, world) -> None:
        w = world([_chat(calls=[("c", "mine", {"a": 1})])])
        _, data, profile = _run(w, _body())
        assert _types(data) == ["function_call"] and w.mcp_calls == []
        assert len(w.upstream_bodies) == 1
        assert profile["mcp_calls"] == 0  # nothing was even attempted


class TestAMixedTurn:
    def test_the_mcp_call_runs_and_the_clients_own_call_is_returned(
        self, world
    ) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"}), ("c2", "mine", {"a": 1})])])
        _, data, _ = _run(w, _body())
        assert _types(data) == ["mcp_call", "function_call"]
        assert data["output"][0]["output"] == "result of ask"
        assert data["output"][1]["name"] == "mine"
        assert len(w.upstream_bodies) == 1  # stopped: the client runs the rest
        assert w.mcp_calls == [("ask", {"q": "x"})]


class TestFailures:
    def test_an_mcp_failure_reaches_the_client_and_the_model_as_an_error(
        self, world
    ) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), _chat("sorry")])
        w.mcp_answer = lambda n, a: FetchRefused("secret detail " + URL, "timeout")
        _, data, _ = _run(w, _body())
        call = data["output"][0]
        assert call["status"] == "failed"
        # Flipped (#1862): the error is the OpenAI object, not a string.
        assert call["error"] == {
            "type": "http_error",
            "code": 504,
            "message": "MCP server 'wiki' call failed: timeout",
        }
        assert "secret detail" not in json.dumps(data)
        assert "call failed: timeout" in json.dumps(w.upstream_bodies[1])

    def test_a_tool_level_error_keeps_its_flag(self, world) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), _chat("ok")])
        w.mcp_answer = lambda n, a: CalledTool(
            [{"type": "text", "text": "no such page"}], None, True
        )
        _, data, _ = _run(w, _body())
        assert data["output"][0]["error"] == {
            "type": "mcp_tool_execution_error",
            "content": "no such page",
        }
        assert data["output"][0]["status"] == "failed"
        # The model reads the text, not the object.
        assert "no such page" in json.dumps(w.upstream_bodies[1]["messages"][-1])
        assert "mcp_tool_execution_error" not in json.dumps(w.upstream_bodies[1])

    def test_an_answer_over_the_size_limit_says_so_to_the_client_and_the_model(
        self, world
    ) -> None:
        from llm_rosetta_gateway.transport.mcp_fetch import TOO_LARGE

        w = world([_chat(calls=[("c", "ask", {})]), _chat("ok")])
        w.mcp_answer = lambda n, a: FetchRefused(
            "answered with more than 4 bytes", TOO_LARGE
        )
        _, data, _ = _run(w, _body())
        error = data["output"][0]["error"]
        assert error["type"] == "mcp_protocol_error" and error["code"] == -32603
        assert error["message"] == (
            "MCP server 'wiki' call failed: the server's answer exceeded the size limit"
        )
        assert "exceeded the size limit" in json.dumps(w.upstream_bodies[1])

    def test_a_call_may_be_answered_with_more_than_the_listing_fetch_allows(
        self, world
    ) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), _chat("ok")])
        _run(w, _body(), ExecPolicy(response_bytes=3 * 1024 * 1024))
        assert w.call_policies[0].max_response_size == 3 * 1024 * 1024
        w2 = world([_chat(calls=[("c", "ask", {})]), _chat("ok")])
        _run(w2, _body())
        assert w2.call_policies[0].max_response_size == ExecPolicy().response_bytes
        assert ExecPolicy().response_bytes > 1024 * 1024 > ExecPolicy().result_bytes

    def test_a_listing_that_is_too_large_is_a_fetch_failure_of_the_declaration(
        self, world, monkeypatch
    ) -> None:
        from llm_rosetta_gateway.proxy import mcp_resolve
        from llm_rosetta_gateway.transport.mcp_fetch import TOO_LARGE

        w = world([_chat("never")])

        async def fetch(url, *, headers, policy):
            raise FetchRefused("answered with more than 1 bytes", TOO_LARGE)

        monkeypatch.setattr(mcp_resolve, "fetch_tools", fetch)
        status, data, _ = _run(w, _body())
        assert status == 400
        assert "MCP server 'wiki' was refused: fetch failed" in json.dumps(data)

    def test_the_response_cap_is_an_exec_config_key(self) -> None:
        assert ExecPolicy.from_config({"response_bytes": 2048}).response_bytes == 2048

    def test_when_a_later_step_fails_what_ran_is_still_returned(self, world) -> None:
        w = world(
            [_chat(calls=[("c", "ask", {})]), (500, {"error": {"message": "boom"}})]
        )
        status, data, _ = _run(w, _body())
        assert status == 200
        assert data["status"] == "incomplete"
        assert data["incomplete_details"] == {"reason": "upstream_error"}
        assert data["output"][0]["type"] == "mcp_call" and data["output"][0]["output"]

    def test_a_retry_by_the_client_does_not_run_the_call_again(self, world) -> None:
        """The client sends back what it got; the call is in the history."""
        w = world(
            [
                _chat(calls=[("c", "ask", {"q": "x"})]),
                (500, {"error": {"message": "x"}}),
            ]
        )
        _, first, _ = _run(w, _body())
        assert len(w.mcp_calls) == 1
        w2 = world([_chat("the answer")])
        again = _body()
        again["input"] = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "q"}],
            },
            *first["output"],
        ]
        _, second, _ = _run(w2, again)
        assert w2.mcp_calls == []
        assert second["output"][-1]["type"] == "message"
        assert "result of ask" in json.dumps(w2.upstream_bodies[0]["messages"])


class TestBounds:
    def test_out_of_steps_the_model_is_asked_to_answer_without_tools(
        self, world
    ) -> None:
        w = world(
            [
                _chat(calls=[("c1", "ask", {"n": 1})]),
                _chat(calls=[("c2", "ask", {"n": 2})]),
                _chat("final answer"),
            ]
        )
        _, data, profile = _run(w, _body(), ExecPolicy(max_steps=2))
        assert data["status"] == "completed"
        assert _types(data) == ["mcp_call", "mcp_call", "message"]
        assert w.upstream_bodies[2]["tool_choice"] == "none"
        assert profile["mcp_steps"] == 3 and len(w.mcp_calls) == 2

    def test_a_model_that_ignores_that_ends_incomplete(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {})])] * 3)
        _, data, _ = _run(w, _body(), ExecPolicy(max_steps=2))
        assert data["status"] == "incomplete"
        assert data["incomplete_details"] == {"reason": "mcp_budget"}

    def test_out_of_time_the_response_is_incomplete_and_names_it(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {})]), _chat("never asked")])
        _, data, _ = _run(w, _body(), ExecPolicy(total_time_s=1e-9))
        assert data["status"] == "incomplete"
        assert data["incomplete_details"] == {"reason": "max_time"}
        assert len(w.upstream_bodies) == 1


class TestWhatIsNotExpanded:
    def test_a_server_that_needs_approval_is_held_and_the_client_is_asked(
        self, world
    ) -> None:
        # Flipped (#1862 E2): it was skipped and reported until interception.
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("never")])
        body = _body(approval=None)  # OpenAI's default: always
        status, data, _ = _run(w, body)
        assert status == 200 and _types(data) == ["mcp_approval_request"]
        request = data["output"][0]
        assert request["server_label"] == "wiki" and request["name"] == "ask"
        assert json.loads(request["arguments"]) == {"q": "x"}
        assert len(w.upstream_bodies) == 1
        assert w.mcp_calls == []
