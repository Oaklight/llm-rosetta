"""Tool search and an expanded MCP server in one request (#394).

Both call kinds run in the one loop; the client's transcript keeps the
upstream's order, and the corpus is the post-``plan_mcp_groups`` tool list.
A hit on an MCP member is a discovery aid only: the plan already wrote that
member, so the next upstream request is unchanged.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _mcp_world import URL, _chat, _World, install

from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway.proxy import ProviderMetadataStore, handle_non_streaming
from llm_rosetta_gateway.proxy.mcp_loop import ExecPolicy
from llm_rosetta_gateway.routing import SelectionContext
from llm_rosetta_gateway.transport.mcp_fetch import FetchPolicy


class _Config:
    def __init__(self, bridge: bool) -> None:
        self.mcp_fetch_policy = FetchPolicy()
        self.mcp_exec_policy = ExecPolicy()
        self.tool_search_bridge = bridge
        self.tool_search_top_k = 10
        self.tool_search_min_relative_score = 0.3


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        return install(monkeypatch, _World(script))

    return make


def _run(w: _World, body: dict[str, Any], bridge: bool):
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
    response, _profile = asyncio.run(
        handle_non_streaming(
            route,
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", "open_responses"),
            config=_Config(bridge),
        )
    )
    return json.loads(bytes(response.body).decode())


def _body() -> dict[str, Any]:
    return {
        "model": "m",
        "input": "find and use a tool",
        "tools": [
            {"type": "tool_search"},
            {
                "type": "function",
                "name": "get_customer",
                "description": "Look up a customer record by email address.",
                "parameters": {"type": "object", "properties": {}},
                "defer_loading": True,
            },
            {
                "type": "mcp",
                "server_label": "wiki",
                "server_url": URL,
                "require_approval": "never",
            },
        ],
    }


def _names(body: dict[str, Any]) -> list[str]:
    return [tool["function"]["name"] for tool in body.get("tools") or ()]


def test_a_request_with_search_and_an_expanded_server_is_bridged(world) -> None:
    w = world([_chat("no tools needed")])
    _run(w, _body(), bridge=True)

    first = _names(w.upstream_bodies[0])
    # The gateway's own search tool plus the plan's expanded members.
    assert "tool_search" in first
    assert "ask" in first and "danger" in first
    # The deferred client tool waits for a search.
    assert "get_customer" not in first


def test_a_hit_on_an_mcp_member_does_not_change_the_next_upstream_body(world) -> None:
    w = world([_chat(calls=[("ts1", "tool_search", {"query": "ask"})]), _chat("done")])
    _run(w, _body(), bridge=True)

    assert len(w.upstream_bodies) == 2
    # The hit names a member the plan already wrote: enabling it again would
    # duplicate it, so the body is the one the first step sent.
    assert _names(w.upstream_bodies[1]) == _names(w.upstream_bodies[0])
    assert w.mcp_calls == []


def test_search_and_mcp_pairs_keep_the_upstream_order(world) -> None:
    w = world(
        [
            _chat(
                calls=[
                    ("ts1", "tool_search", {"query": "customer email"}),
                    ("m1", "ask", {"q": "gateway"}),
                ]
            ),
            _chat("done"),
        ]
    )
    data = _run(w, _body(), bridge=True)

    types = [item["type"] for item in data["output"]]
    assert types == [
        "tool_search_call",
        "tool_search_output",
        "mcp_call",
        "message",
    ]
    assert data["output"][2]["output"] == "result of ask"
    assert w.mcp_calls == [("ask", {"q": "gateway"})]
    # The client tool hit by the search is loaded for the next step.
    assert "get_customer" in _names(w.upstream_bodies[1])


def test_with_the_switch_off_both_declarations_are_served_as_today(world) -> None:
    w = world([_chat("no tools needed")])
    _run(w, _body(), bridge=False)

    first = _names(w.upstream_bodies[0])
    assert "tool_search" in first  # the client declaration, passthrough
    assert "get_customer" in first  # deferred is not honoured without the bridge
    assert "ask" in first and "danger" in first
    assert len(w.upstream_bodies) == 1


def test_messages_next_body_groups_roles_without_splitting_protocols() -> None:
    from llm_rosetta_gateway.proxy.mcp_adapters import MessagesAdapter
    from llm_rosetta_gateway.proxy.tool_search_bridge import ToolSearchBridge

    body = {
        "model": "m",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "x"}],
        "tools": [
            {
                "type": "tool_search_tool_regex_20251119",
                "name": "tool_search_tool_regex",
            }
        ],
    }
    bridge = ToolSearchBridge.for_request(
        source="messages",
        target="chat_completions",
        body=body,
        shim=None,
        enabled=True,
        top_k=10,
        min_relative_score=0.3,
    )
    assert bridge is not None
    earlier = [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_1",
            "name": "tool_search_tool_regex",
            "input": {},
        },
        {"type": "tool_search_tool_result", "tool_use_id": "srvtoolu_1", "content": {}},
        {
            "type": "mcp_tool_use",
            "id": "mcptu_1",
            "server_name": "wiki",
            "name": "ask",
            "input": {},
        },
        {
            "type": "mcp_tool_result",
            "tool_use_id": "mcptu_1",
            "is_error": False,
            "content": [],
        },
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": []},
        {"type": "text", "text": "done"},
    ]

    next_body = bridge.next_body(body, earlier, {}, MessagesAdapter.next_body)

    assistant = next_body["messages"][-2]
    user = next_body["messages"][-1]
    assert assistant["role"] == "assistant"
    assert [block["type"] for block in assistant["content"]] == [
        "server_tool_use",
        "tool_search_tool_result",
        "mcp_tool_use",
        "mcp_tool_result",
        "text",
    ]
    assert user == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": []}],
    }
