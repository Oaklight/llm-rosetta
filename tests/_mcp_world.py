"""Shared fixtures for the MCP loop tests: a scripted upstream, a fake MCP server."""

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
        self.call_policies: list[Any] = []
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
        self.call_policies.append(kw.get("policy"))
        answer = self.mcp_answer(name, arguments)
        if isinstance(answer, Exception):
            raise answer
        return answer


def install(monkeypatch: pytest.MonkeyPatch, w: _World) -> _World:
    monkeypatch.setattr(mcp_resolve, "fetch_tools", w.fetch)
    monkeypatch.setattr(mcp_loop, "call_tool", w.call)
    return w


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


def _run(
    w: _World,
    body: dict[str, Any],
    exec_policy: ExecPolicy | None = None,
    **route_options: Any,
):
    route = ResolvedRoute(
        source_provider="open_responses",
        target_provider="chat_completions",
        provider_name="up",
        upstream_model="m",
        **route_options,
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
