"""A Gemini Interactions client that declares an MCP server is served (#1862).

The gateway executes the calls of the server's members when the upstream cannot
run MCP, and returns them as Google does: a ``mcp_server_tool_call`` step
followed by its ``mcp_server_tool_result`` step, named ``<server>:<tool>``.  The
format has no approval concept, so nothing is held or asked.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _mcp_world import _chat, _World, install

from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway.proxy import ProviderMetadataStore, handle_non_streaming
from llm_rosetta_gateway.proxy.mcp_adapters import InteractionsAdapter
from llm_rosetta_gateway.proxy.mcp_loop import (
    McpResult,
    adapter_for,
    serves_mcp,
)
from llm_rosetta_gateway.routing import SelectionContext
from llm_rosetta_gateway.transport.mcp_exec import ExecPolicy
from llm_rosetta_gateway.transport.mcp_fetch import FetchPolicy


class _Config:
    mcp_fetch_policy = FetchPolicy()
    mcp_exec_policy = ExecPolicy()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        return install(monkeypatch, _World(script))

    return make


def _body(**extra: Any) -> dict[str, Any]:
    return {
        "model": "m",
        "input": "what is a gateway?",
        "tools": [
            {"type": "mcp_server", "name": "wiki", "url": "https://mcp.example.com/mcp"}
        ],
        **extra,
    }


def _run(w: _World, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    route = ResolvedRoute(
        source_provider="google_interactions",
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
    response, _ = asyncio.run(
        handle_non_streaming(
            route,
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", "google_interactions"),
            config=_Config(),
        )
    )
    return response.status_code, json.loads(bytes(response.body).decode())


class TestTheLoop:
    def test_the_call_is_run_and_returned_as_google_returns_it(self, world) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        status, data = _run(w, _body())
        assert status == 200
        kinds = [s["type"] for s in data["steps"]]
        assert kinds == [
            "mcp_server_tool_call",
            "mcp_server_tool_result",
            "model_output",
        ]
        call, result, _ = data["steps"]
        assert call["name"] == "wiki:ask" and call["server_name"] == "wiki"
        assert call["arguments"] == {"q": "x"}
        assert result["call_id"] == call["id"]
        payload = json.loads(result["result"]["call_tool_result_json"])
        assert payload == {"content": [{"type": "text", "text": "result of ask"}]}
        assert data["status"] == "completed"

    def test_the_model_reads_the_result_in_the_next_step(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("done")])
        _run(w, _body())
        assert "result of ask" in json.dumps(w.upstream_bodies[-1]["messages"])

    def test_nothing_is_held_and_nobody_is_asked(self, world) -> None:
        w = world([_chat(calls=[("c1", "danger", {})]), _chat("ok")])
        _, data = _run(w, _body())
        assert "approval" not in json.dumps(data)
        assert [s["type"] for s in data["steps"]][:2] == [
            "mcp_server_tool_call",
            "mcp_server_tool_result",
        ]

    def test_a_request_without_a_declaration_is_not_expanded(self, world) -> None:
        w = world([_chat("plain answer")])
        body = {k: v for k, v in _body().items() if k != "tools"}
        status, data = _run(w, body)
        assert status == 200
        assert [s["type"] for s in data["steps"]] == ["model_output"]


class TestTheAdapter:
    def test_it_is_registered_for_the_interactions_format(self) -> None:
        assert adapter_for("google_interactions") is InteractionsAdapter
        assert not InteractionsAdapter.approvals

    def test_a_streaming_request_is_served_too(self) -> None:
        assert serves_mcp("google_interactions", {"stream": True})

    def test_it_declares_through_an_mcp_server_tool(self) -> None:
        assert InteractionsAdapter.declares_mcp({"tools": [{"type": "mcp_server"}]})
        assert not InteractionsAdapter.declares_mcp({"tools": [{"type": "function"}]})

    def test_a_call_with_its_result_is_not_pending(self) -> None:
        body = {
            "steps": [
                {
                    "type": "mcp_server_tool_call",
                    "id": "a",
                    "name": "w:t",
                    "server_name": "w",
                },
                {"type": "mcp_server_tool_result", "call_id": "a", "name": "w:t"},
                {
                    "type": "mcp_server_tool_call",
                    "id": "b",
                    "name": "w:u",
                    "server_name": "w",
                },
            ]
        }
        pending = InteractionsAdapter.pending(body)
        assert [(c.call_id, c.tool) for c in pending] == [("b", "u")]

    @pytest.mark.parametrize("name", ["w:tool", "w_tool", "tool"])
    def test_the_tool_name_loses_its_server_prefix(self, name: str) -> None:
        step = {
            "type": "mcp_server_tool_call",
            "id": "a",
            "name": name,
            "server_name": "w",
        }
        assert InteractionsAdapter.pending({"steps": [step]})[0].tool == "tool"

    def test_an_error_result_carries_is_error(self) -> None:
        step = {
            "type": "mcp_server_tool_call",
            "id": "a",
            "name": "w:t",
            "server_name": "w",
        }
        out = InteractionsAdapter.complete(
            {"steps": [step]}, {"a": McpResult("a", "boom", True)}
        )
        assert json.loads(out[1]["result"]["call_tool_result_json"])["isError"] is True

    def test_the_next_step_gets_the_earlier_steps_as_input(self) -> None:
        earlier = [{"type": "mcp_server_tool_call", "id": "a"}]
        body = InteractionsAdapter.next_body(
            _body(generation_config={"tool_choice": "any"}), earlier, {}
        )
        assert body["input"][0]["type"] == "user_input"
        assert body["input"][-1] == earlier[0]
        assert body["generation_config"]["tool_choice"] == "auto"

    def test_a_stopped_turn_says_incomplete(self) -> None:
        merged = InteractionsAdapter.merge(
            [], {"steps": []}, {}, status="incomplete", reason="mcp_budget"
        )
        assert merged["status"] == "incomplete"


def _stream(w: _World, body: dict[str, Any]) -> list[dict[str, Any]]:
    from llm_rosetta_gateway._vendor.httpserver import StreamingResponse
    from llm_rosetta_gateway.proxy import handle_streaming

    route = ResolvedRoute(
        source_provider="google_interactions",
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

    async def go() -> list[str]:
        response, _ = await handle_streaming(
            route,
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", "google_interactions"),
            config=_Config(),
        )
        assert isinstance(response, StreamingResponse)
        return [
            c if isinstance(c, str) else c.decode()
            async for c in response._generator  # noqa: SLF001
        ]

    events: list[dict[str, Any]] = []
    for chunk in asyncio.run(go()):
        for line in chunk.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


class TestAStreamingClient:
    def test_it_gets_the_pair_and_the_answer_as_an_interactions_stream(
        self, world
    ) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        events = _stream(w, _body(stream=True))
        assert events[0]["event_type"] == "interaction.created"
        assert events[-1]["event_type"] == "interaction.completed"
        steps = [
            (
                e["event_type"],
                e["index"],
                (e.get("step") or e.get("delta") or {}).get("type"),
            )
            for e in events
            if e["event_type"] in ("step.start", "step.delta", "step.stop")
        ]
        assert steps == [
            ("step.start", 0, "mcp_server_tool_call"),
            ("step.delta", 0, "mcp_server_tool_call"),
            ("step.stop", 0, None),
            ("step.start", 1, "mcp_server_tool_result"),
            ("step.delta", 1, "mcp_server_tool_result"),
            ("step.stop", 1, None),
            ("step.start", 2, "model_output"),
            ("step.delta", 2, "text"),
            ("step.stop", 2, None),
        ]
        delta = [
            e for e in events if e["event_type"] == "step.delta" and e["index"] == 1
        ]
        assert json.loads(delta[0]["delta"]["result"]["call_tool_result_json"]) == {
            "content": [{"type": "text", "text": "result of ask"}]
        }
        assert events[-1]["interaction"]["status"] == "completed"
