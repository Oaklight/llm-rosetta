"""A client declares an MCP server the upstream cannot run (#1862).

The gateway runs the calls on the client's behalf: the upstream's call to a
server's tool comes back to the client as an executed ``mcp_call``.  The tests
drive the whole non-streaming path with a scripted Chat Completions upstream, a
fake MCP server listing, and a fake ``call_tool``.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway.proxy import ProviderMetadataStore, handle_non_streaming
from llm_rosetta_gateway.proxy import mcp_loop, mcp_resolve
from llm_rosetta_gateway.proxy.mcp_loop import ExecPolicy
from llm_rosetta_gateway.routing import SelectionContext
from llm_rosetta_gateway.transport._base import UpstreamResponse
from llm_rosetta_gateway.transport.mcp_fetch import (
    CalledTool,
    FetchedListing,
    FetchPolicy,
    FetchRefused,
)

URL = "https://mcp.example.com/mcp"


class _Tool:
    def __init__(self, name: str) -> None:
        self.name = name

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "inputSchema": {"type": "object"}}


def _chat(
    content: str | None = None,
    calls: list[tuple[str, str, dict]] | None = None,
    usage=(10, 5),
):
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for cid, name, args in calls
        ]
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage[0],
            "completion_tokens": usage[1],
            "total_tokens": sum(usage),
        },
    }


class _World:
    """The upstream script, the MCP server, and what each saw."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.upstream_bodies: list[dict[str, Any]] = []
        self.mcp_calls: list[tuple[str, dict]] = []
        self.mcp_answer: Any = lambda name, args: CalledTool(
            [{"type": "text", "text": f"result of {name}"}], None, False
        )
        self.listing = [_Tool("ask"), _Tool("danger")]

    async def send(self, provider_info, url, body, *, extra_headers=None):
        self.upstream_bodies.append(json.loads(json.dumps(body)))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        status, payload = step if isinstance(step, tuple) else (200, step)
        return UpstreamResponse(
            status_code=status, body=payload, raw_content=json.dumps(payload).encode()
        )

    async def fetch(self, url, *, headers, policy):
        return FetchedListing(tools=self.listing, ttl_s=0.0)

    async def call(self, url, name, arguments, **kw):
        self.mcp_calls.append((name, dict(arguments)))
        answer = self.mcp_answer(name, arguments)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        w = _World(script)
        monkeypatch.setattr(mcp_resolve, "fetch_tools", w.fetch)
        monkeypatch.setattr(mcp_loop, "call_tool", w.call)
        return w

    return make


def _body(approval: str | None = "never", **extra: Any) -> dict[str, Any]:
    tool: dict[str, Any] = {"type": "mcp", "server_label": "wiki", "server_url": URL}
    if approval is not None:
        tool["require_approval"] = approval
    return {
        "model": "m",
        "input": "what is a gateway?",
        "tools": [
            {"type": "function", "name": "mine", "parameters": {"type": "object"}},
            tool,
        ],
        **extra,
    }


class _Config:
    def __init__(self, exec_policy: ExecPolicy | None = None) -> None:
        self.mcp_fetch_policy = FetchPolicy()
        self.mcp_exec_policy = exec_policy or ExecPolicy()


def _run(w: _World, body: dict[str, Any], exec_policy: ExecPolicy | None = None):
    route = ResolvedRoute(
        source_provider="open_responses",
        target_provider="chat_completions",
        provider_name="up",
        upstream_model="m",
    )
    info = MagicMock()
    info.upstream_url.return_value = "https://api.example.com/v1/chat/completions"
    info.auth_headers.return_value = {"authorization": "Bearer sk-up"}
    info.proxy_url = None
    transport = MagicMock()
    transport.send = AsyncMock(side_effect=w.send)
    response, profile = asyncio.run(
        handle_non_streaming(
            route,
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", "open_responses"),
            config=_Config(exec_policy),
        )
    )
    data = json.loads(bytes(response.body).decode())
    return response.status_code, data, profile


def _types(data: dict[str, Any]) -> list[str]:
    return [i["type"] for i in data["output"]]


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
        assert call["error"] == "MCP server 'wiki' call failed: timeout"
        assert "secret detail" not in json.dumps(data)
        assert "call failed: timeout" in json.dumps(w.upstream_bodies[1])

    def test_a_tool_level_error_keeps_its_flag(self, world) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), _chat("ok")])
        w.mcp_answer = lambda n, a: CalledTool(
            [{"type": "text", "text": "no such page"}], None, True
        )
        _, data, _ = _run(w, _body())
        assert data["output"][0]["error"] == "no such page"
        assert data["output"][0]["status"] == "failed"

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
    def test_a_server_that_needs_approval_is_not_run_and_is_reported(
        self, world
    ) -> None:
        w = world([_chat("answer from memory")])
        body = _body(approval=None)  # OpenAI's default: always
        status, data, _ = _run(w, body)
        assert status == 200 and _types(data) == ["message"]
        assert len(w.upstream_bodies) == 1
        assert not any(
            "ask" in json.dumps(t) for t in w.upstream_bodies[0].get("tools", [])
        )
        assert w.mcp_calls == []

    def test_a_streaming_request_is_not_expanded(self, world) -> None:
        w = world([_chat("x")])
        body = _body(stream=True)
        route_body = json.loads(json.dumps(body))
        # The non-streaming handler is given a streaming flag only by a caller
        # that should not; the plan reads it from the request all the same.
        status, data, _ = _run(w, route_body)
        assert status == 200
        assert not any(
            "ask" in json.dumps(t) for t in w.upstream_bodies[0].get("tools", [])
        )
