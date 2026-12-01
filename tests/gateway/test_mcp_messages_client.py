"""An Anthropic Messages client that declares an MCP server is served (#1862).

The gateway executes the calls of the server's members when the upstream cannot
run MCP, and returns them as the connector does: an ``mcp_tool_use`` block
followed by its ``mcp_tool_result`` block in the same assistant message.  The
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
from llm_rosetta_gateway.proxy.mcp_adapters import MessagesAdapter
from llm_rosetta_gateway.proxy.mcp_loop import McpResult, adapter_for, serves_mcp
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
        "max_tokens": 200,
        "messages": [{"role": "user", "content": "what is a gateway?"}],
        "mcp_servers": [
            {"type": "url", "url": "https://mcp.example.com/mcp", "name": "wiki"}
        ],
        "tools": [{"type": "mcp_toolset", "mcp_server_name": "wiki"}],
        **extra,
    }


def _run(w: _World, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    route = ResolvedRoute(
        source_provider="messages",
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
            selection=SelectionContext("m", "messages"),
            config=_Config(),
        )
    )
    return response.status_code, json.loads(bytes(response.body).decode())


class TestTheLoop:
    def test_the_call_is_run_and_returned_as_the_connector_returns_it(
        self, world
    ) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        status, data = _run(w, _body())
        assert status == 200
        kinds = [b["type"] for b in data["content"]]
        assert kinds == ["mcp_tool_use", "mcp_tool_result", "text"]
        use, result, _ = data["content"]
        assert use["name"] == "ask" and use["server_name"] == "wiki"
        assert use["input"] == {"q": "x"}
        assert result["tool_use_id"] == use["id"]
        assert result["is_error"] is False
        assert result["content"] == [{"type": "text", "text": "result of ask"}]
        assert data["stop_reason"] == "end_turn"

    def test_the_model_reads_the_result_in_the_next_step(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("done")])
        _run(w, _body())
        assert "result of ask" in json.dumps(w.upstream_bodies[-1]["messages"])

    def test_the_usage_of_every_step_adds_up(self, world) -> None:
        w = world(
            [
                _chat(calls=[("c1", "ask", {})], usage=(10, 5)),
                _chat("ok", usage=(20, 7)),
            ]
        )
        _, data = _run(w, _body())
        assert data["usage"]["input_tokens"] == 30
        assert data["usage"]["output_tokens"] == 12

    def test_nothing_is_held_and_nobody_is_asked(self, world) -> None:
        w = world([_chat(calls=[("c1", "danger", {})]), _chat("ok")])
        _, data = _run(w, _body())
        assert "mcp_approval_request" not in json.dumps(data)
        assert [b["type"] for b in data["content"]][:2] == [
            "mcp_tool_use",
            "mcp_tool_result",
        ]

    def test_a_request_without_a_declaration_is_not_expanded(self, world) -> None:
        w = world([_chat("plain answer")])
        body = {k: v for k, v in _body().items() if k not in ("mcp_servers", "tools")}
        status, data = _run(w, body)
        assert status == 200
        assert [b["type"] for b in data["content"]] == ["text"]


class TestTheAdapter:
    def test_it_is_registered_for_the_messages_format(self) -> None:
        assert adapter_for("messages") is MessagesAdapter
        assert not MessagesAdapter.approvals

    def test_it_declares_through_mcp_servers_or_a_toolset(self) -> None:
        assert MessagesAdapter.declares_mcp({"mcp_servers": [{"name": "w"}]})
        assert MessagesAdapter.declares_mcp(
            {"tools": [{"type": "mcp_toolset", "mcp_server_name": "w"}]}
        )
        assert not MessagesAdapter.declares_mcp({"tools": [{"name": "f"}]})

    def test_a_streaming_request_is_served_too(self) -> None:
        assert serves_mcp("messages", {})
        assert serves_mcp("messages", {"stream": True})

    def test_a_use_with_its_result_is_not_pending(self) -> None:
        body = {
            "content": [
                {"type": "mcp_tool_use", "id": "a", "name": "t", "server_name": "s"},
                {"type": "mcp_tool_result", "tool_use_id": "a", "content": []},
                {"type": "mcp_tool_use", "id": "b", "name": "u", "server_name": "s"},
            ]
        }
        assert [c.call_id for c in MessagesAdapter.pending(body)] == ["b"]

    def test_a_client_tool_use_is_a_client_call(self) -> None:
        assert MessagesAdapter.has_client_calls(
            {"content": [{"type": "tool_use", "id": "a", "name": "f", "input": {}}]}
        )
        assert not MessagesAdapter.has_client_calls(
            {"content": [{"type": "mcp_tool_use", "id": "a"}]}
        )

    def test_an_error_result_is_marked_as_one(self) -> None:
        body = {"content": [{"type": "mcp_tool_use", "id": "a", "name": "t"}]}
        out = MessagesAdapter.complete(body, {"a": McpResult("a", "boom", True)})
        assert out[1]["is_error"] is True
        assert out[1]["content"] == [{"type": "text", "text": "boom"}]

    def test_the_next_step_gets_the_earlier_blocks_as_an_assistant_message(
        self,
    ) -> None:
        earlier = [{"type": "mcp_tool_use", "id": "a"}]
        body = MessagesAdapter.next_body(
            _body(tool_choice={"type": "any"}), earlier, {}
        )
        assert body["messages"][-1] == {"role": "assistant", "content": earlier}
        assert body["tool_choice"] == {"type": "auto"}

    def test_a_stopped_turn_says_pause_turn(self) -> None:
        merged = MessagesAdapter.merge(
            [], {"content": []}, {}, status="incomplete", reason="mcp_budget"
        )
        assert merged["stop_reason"] == "pause_turn"


def _stream(w: _World, body: dict[str, Any]) -> list[dict[str, Any]]:
    from llm_rosetta_gateway._vendor.httpserver import StreamingResponse
    from llm_rosetta_gateway.proxy import handle_streaming

    route = ResolvedRoute(
        source_provider="messages",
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
            selection=SelectionContext("m", "messages"),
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
    def test_it_gets_the_pair_and_the_answer_as_a_messages_stream(self, world) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        events = _stream(w, _body(stream=True))
        assert events[0]["type"] == "message_start"
        assert events[-1]["type"] == "message_stop"
        starts = [
            e["content_block"]["type"]
            for e in events
            if e["type"] == "content_block_start"
        ]
        assert starts == ["mcp_tool_use", "mcp_tool_result", "text"]
        text = "".join(
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta"
        )
        assert text == "A gateway is a node."

    def test_the_stop_reason_is_end_turn_once_the_pair_is_done(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {})]), _chat("ok")])
        events = _stream(w, _body(stream=True))
        (delta,) = [e for e in events if e["type"] == "message_delta"]
        assert delta["delta"]["stop_reason"] == "end_turn"
