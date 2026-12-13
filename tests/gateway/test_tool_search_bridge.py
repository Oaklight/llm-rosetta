"""The opt-in tool-search bridge (#394).

Off is today's path, byte for byte: the declaration keeps the drop/report
path and no synthetic tool is ever declared.  On bridges a client that
declared tool search to an upstream that cannot render it: one synthetic
function tool, the search run by the gateway, the hit tools loaded next step,
and the client answered in its own dialect.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from _mcp_world import _chat

from llm_rosetta.contracts.routing import ResolvedRoute

from llm_rosetta_gateway.proxy import (
    ProviderMetadataStore,
    handle_non_streaming,
    handle_streaming,
)
from llm_rosetta_gateway._vendor.httpserver import StreamingResponse
from llm_rosetta_gateway.proxy.mcp_loop import ExecPolicy
from llm_rosetta_gateway.routing import SelectionContext
from llm_rosetta_gateway.transport._base import UpstreamResponse
from llm_rosetta_gateway.transport.mcp_fetch import FetchPolicy


class _World:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.upstream_bodies: list[dict[str, Any]] = []

    async def send(self, provider_info, url, body, *, extra_headers=None):
        self.upstream_bodies.append(json.loads(json.dumps(body)))
        step = self.script.pop(0)
        status, payload = step if isinstance(step, tuple) else (200, step)
        return UpstreamResponse(
            status_code=status, body=payload, raw_content=json.dumps(payload).encode()
        )


class _Config:
    def __init__(self, bridge: bool) -> None:
        self.mcp_fetch_policy = FetchPolicy()
        self.mcp_exec_policy = ExecPolicy()
        self.tool_search_bridge = bridge
        self.tool_search_top_k = 10
        self.tool_search_min_relative_score = 0.3


def _run(w: _World, body: dict[str, Any], bridge: bool, source="open_responses"):
    route = ResolvedRoute(
        source_provider=source,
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
    response, _profile = asyncio.run(
        handle_non_streaming(
            route,
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", source),
            config=_Config(bridge),
        )
    )
    return json.loads(bytes(response.body).decode())


def _responses_body(*, declare: bool = True) -> dict[str, Any]:
    tools: list[dict[str, Any]] = [
        {
            "type": "namespace",
            "name": "crm",
            "description": "CRM tools.",
            "tools": [
                {
                    "type": "function",
                    "name": "get_customer",
                    "description": "Look up a customer record by email address.",
                    "parameters": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}},
                    },
                    "defer_loading": True,
                },
                {
                    "type": "function",
                    "name": "list_orders",
                    "description": "List recent orders.",
                    "parameters": {"type": "object", "properties": {}},
                },
            ],
        },
        {
            "type": "function",
            "name": "plain",
            "description": "A plain tool.",
            "parameters": {"type": "object", "properties": {}},
        },
    ]
    if declare:
        tools.insert(0, {"type": "tool_search"})
    return {"model": "m", "input": "find the customer tool", "tools": tools}


def _tool_names(body: dict[str, Any]) -> list[str]:
    return [tool.get("function", {}).get("name") for tool in body.get("tools") or ()]


class TestTheSwitchOff:
    def test_the_upstream_body_is_todays(self) -> None:
        w = _World([_chat("no tools needed")])
        _run(w, _responses_body(), bridge=False)

        assert len(w.upstream_bodies) == 1
        # Today's path: the declaration is a passthrough function, and the
        # deferred tool is sent like any other.
        assert "tool_search" in _tool_names(w.upstream_bodies[0])
        assert "get_customer" in _tool_names(w.upstream_bodies[0])

    def test_a_request_that_never_declared_search_is_unchanged_with_the_switch_on(
        self,
    ) -> None:
        off = _World([_chat("no tools needed")])
        on = _World([_chat("no tools needed")])
        body = _responses_body(declare=False)
        _run(off, body, bridge=False)
        _run(on, body, bridge=True)

        assert on.upstream_bodies == off.upstream_bodies
        assert "tool_search" not in _tool_names(on.upstream_bodies[0])


class TestTheBridge:
    def test_the_gateway_leaves_a_client_executed_search_to_the_client(self) -> None:
        w = _World([_chat(calls=[("c1", "tool_search", {"query": "customer"})])])
        body = _responses_body()
        body["tools"][0].update(execution="client", parameters={"type": "object"})
        data = _run(w, body, bridge=True)

        assert len(w.upstream_bodies) == 1
        (call,) = data["output"]
        assert call["type"] == "tool_search_call"
        assert call["execution"] == "client"
        assert call["call_id"] == "c1"

    def test_the_first_step_withholds_the_deferred_tool_and_declares_one_search(
        self,
    ) -> None:
        w = _World(
            [
                _chat(calls=[("c1", "tool_search", {"query": "customer email"})]),
                _chat("done"),
            ]
        )
        _run(w, _responses_body(), bridge=True)

        first = _tool_names(w.upstream_bodies[0])
        assert "tool_search" in first
        assert "get_customer" not in first  # deferred
        assert "list_orders" in first and "plain" in first

    def test_the_hit_is_loaded_for_the_next_step(self) -> None:
        w = _World(
            [
                _chat(calls=[("c1", "tool_search", {"query": "customer email"})]),
                _chat("done"),
            ]
        )
        _run(w, _responses_body(), bridge=True)

        second = _tool_names(w.upstream_bodies[1])
        # The hit is the one member that appears only after the search.
        assert "get_customer" in second
        # The search result reaches the model as the function's result.
        assert "get_customer" in json.dumps(w.upstream_bodies[1])

    def test_the_client_gets_the_native_items_and_not_the_synthetic_call(self) -> None:
        w = _World(
            [
                _chat(calls=[("c1", "tool_search", {"query": "customer email"})]),
                _chat("done"),
            ]
        )
        data = _run(w, _responses_body(), bridge=True)

        types = [item["type"] for item in data["output"]]
        assert types == ["tool_search_call", "tool_search_output", "message"]
        output = data["output"][1]
        assert output["execution"] == "server"
        (namespace,) = output["tools"]
        assert [tool["name"] for tool in namespace["tools"]] == ["get_customer"]
        assert "tool_search" not in [item.get("name") for item in data["output"]]

    def test_no_hit_still_answers_the_client(self) -> None:
        w = _World(
            [
                _chat(calls=[("c1", "tool_search", {"query": "zzz"})]),
                _chat("nothing found"),
            ]
        )
        data = _run(w, _responses_body(), bridge=True)

        output = data["output"][1]
        assert output["type"] == "tool_search_output" and output["tools"] == []


class TestTheMessagesClient:
    def _body(self) -> dict[str, Any]:
        return {
            "model": "m",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "find the weather tool"}],
            "tools": [
                {
                    "type": "tool_search_tool_regex_20251119",
                    "name": "tool_search_tool_regex",
                },
                {
                    "name": "get_weather",
                    "description": "Get the current weather.",
                    "input_schema": {"type": "object", "properties": {}},
                    "defer_loading": True,
                },
            ],
        }

    def test_the_client_gets_server_tool_use_and_a_tool_reference(self) -> None:
        w = _World(
            [_chat(calls=[("c1", "tool_search", {"query": "weather"})]), _chat("done")]
        )
        data = _run(w, self._body(), bridge=True, source="messages")

        types = [block["type"] for block in data["content"]]
        assert types == ["server_tool_use", "tool_search_tool_result", "text"]
        result = data["content"][1]
        assert result["content"]["tool_references"] == [
            {"type": "tool_reference", "tool_name": "get_weather"}
        ]


class TestStreamingMessages:
    def test_a_streaming_messages_client_is_bridged_and_gets_its_blocks(self) -> None:
        w = _World(
            [_chat(calls=[("c1", "tool_search", {"query": "weather"})]), _chat("done")]
        )
        body = {
            "model": "m",
            "stream": True,
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "find the weather tool"}],
            "tools": [
                {
                    "type": "tool_search_tool_regex_20251119",
                    "name": "tool_search_tool_regex",
                },
                {
                    "name": "get_weather",
                    "description": "Get the current weather.",
                    "input_schema": {"type": "object", "properties": {}},
                    "defer_loading": True,
                },
            ],
        }
        events = _events(_stream(w, body, bridge=True, source="messages"))
        blocks = [
            event["content_block"]
            for event in events
            if event.get("type") == "content_block_start"
        ]
        types = [block["type"] for block in blocks]
        assert "server_tool_use" in types and "tool_search_tool_result" in types
        call = next(b for b in blocks if b["type"] == "server_tool_use")
        assert call["name"] == "tool_search_tool_regex"
        result = next(b for b in blocks if b["type"] == "tool_search_tool_result")
        assert result["content"]["tool_references"] == [
            {"type": "tool_reference", "tool_name": "get_weather"}
        ]


def _stream(w: _World, body: dict[str, Any], bridge: bool, source="open_responses"):
    route = ResolvedRoute(
        source_provider=source,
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

    async def go():
        response, _profile = await handle_streaming(
            route,
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", source),
            config=_Config(bridge),
        )
        chunks: list[str] = []
        if isinstance(response, StreamingResponse):
            async for chunk in response._generator:
                chunks.append(chunk if isinstance(chunk, str) else chunk.decode())
        return chunks

    return asyncio.run(go())


def _events(chunks: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chunk in chunks:
        for block in chunk.split("\n\n"):
            for line in block.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    out.append(json.loads(line[6:]))
    return out


class TestStreaming:
    def test_a_streaming_responses_client_sees_the_native_items(self) -> None:
        w = _World(
            [
                _chat(calls=[("c1", "tool_search", {"query": "customer email"})]),
                _chat("done"),
            ]
        )
        body = _responses_body() | {"stream": True}
        events = _events(_stream(w, body, bridge=True))

        done = [
            event["item"]
            for event in events
            if event.get("type") == "response.output_item.done"
        ]
        assert [item["type"] for item in done] == [
            "tool_search_call",
            "tool_search_output",
            "message",
        ]
        assert "tool_search" not in [item.get("name") for item in done]
