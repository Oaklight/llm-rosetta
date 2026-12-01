"""A generateContent client that declares an MCP server is served (#1862).

Google shows the calls it runs only to a client that set
``toolConfig.includeServerSideToolInvocations``: with the flag a ``toolCall``
part and its ``toolResponse`` part, without it text only (measured 2026-12-01).
The gateway writes the parts while its loop runs and keeps them in the final
answer only when the client asked.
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
from llm_rosetta_gateway.proxy.mcp_adapters import GenerateContentAdapter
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
        "contents": [{"role": "user", "parts": [{"text": "what is a gateway?"}]}],
        "tools": [
            {
                "mcpServers": [
                    {
                        "name": "wiki",
                        "streamableHttpTransport": {
                            "url": "https://mcp.example.com/mcp"
                        },
                    }
                ]
            }
        ],
        **extra,
    }


def _route() -> ResolvedRoute:
    return ResolvedRoute(
        source_provider="google_generate",
        target_provider="chat_completions",
        provider_name="up",
        upstream_model="m",
    )


def _run(w: _World, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    info = MagicMock()
    info.upstream_url.return_value = "https://api.example.com/v1/chat/completions"
    info.auth_headers.return_value = {"authorization": "Bearer sk-up"}
    info.proxy_url = None
    transport = MagicMock()
    transport.send = AsyncMock(side_effect=w.send)
    response, _ = asyncio.run(
        handle_non_streaming(
            _route(),
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", "google_generate"),
            config=_Config(),
        )
    )
    return response.status_code, json.loads(bytes(response.body).decode())


def _parts(data: dict[str, Any]) -> list[dict[str, Any]]:
    return data["candidates"][0]["content"]["parts"]


class TestTheLoop:
    def test_the_call_is_run_and_the_text_is_the_answer_without_the_flag(
        self, world
    ) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        status, data = _run(w, _body())
        assert status == 200
        parts = _parts(data)
        assert parts == [{"text": "A gateway is a node."}]

    def test_the_flag_keeps_the_call_and_its_result(self, world) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        _, data = _run(w, _body(toolConfig={"includeServerSideToolInvocations": True}))
        parts = _parts(data)
        call = parts[0]["toolCall"]
        assert call["toolName"] == "wiki:ask"
        assert call["args"] == {"q": "x"}
        response = parts[1]["toolResponse"]
        assert response["id"] == call["id"]
        payload = json.loads(response["response"]["call_tool_result_json"])
        assert payload == {"content": [{"type": "text", "text": "result of ask"}]}
        assert parts[-1] == {"text": "A gateway is a node."}

    def test_the_model_reads_the_result_in_the_next_step(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("done")])
        _run(w, _body())
        assert "result of ask" in json.dumps(w.upstream_bodies[-1]["messages"])

    def test_the_finish_reason_of_the_last_step_stays(self, world) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        _, data = _run(w, _body())
        assert data["candidates"][0].get("finishReason") == "STOP"

    def test_a_request_without_a_declaration_is_not_expanded(self, world) -> None:
        w = world([_chat("plain answer")])
        body = {k: v for k, v in _body().items() if k != "tools"}
        status, data = _run(w, body)
        assert status == 200
        assert _parts(data) == [{"text": "plain answer"}]


class TestTheAdapter:
    def test_it_is_registered_for_the_generate_format(self) -> None:
        assert adapter_for("google_generate") is GenerateContentAdapter
        assert not GenerateContentAdapter.approvals

    def test_a_streaming_request_is_served(self) -> None:
        assert serves_mcp("google_generate", {"stream": True})

    def test_it_declares_through_mcp_servers(self) -> None:
        assert GenerateContentAdapter.declares_mcp(_body())
        assert not GenerateContentAdapter.declares_mcp(
            {"tools": [{"functionDeclarations": []}]}
        )

    def test_a_call_with_its_result_is_not_pending(self) -> None:
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"toolCall": {"id": "a", "toolName": "w:t", "args": {}}},
                            {"toolResponse": {"id": "a", "response": {}}},
                            {"toolCall": {"id": "b", "toolName": "w:u", "args": {}}},
                        ]
                    }
                }
            ]
        }
        assert [
            (c.call_id, c.server, c.tool) for c in GenerateContentAdapter.pending(body)
        ] == [("b", "w", "u")]

    def test_an_error_result_carries_is_error(self) -> None:
        body = {
            "candidates": [
                {"content": {"parts": [{"toolCall": {"id": "a", "toolName": "w:t"}}]}}
            ]
        }
        out = GenerateContentAdapter.complete(body, {"a": McpResult("a", "boom", True)})
        assert json.loads(out[1]["toolResponse"]["response"]["call_tool_result_json"])[
            "isError"
        ]

    def test_the_next_step_carries_the_parts_as_a_model_turn(self) -> None:
        earlier = [{"toolCall": {"id": "a", "toolName": "w:t", "args": {}}}]
        body = GenerateContentAdapter.next_body(_body(), earlier, {})
        assert body["contents"][-1] == {"role": "model", "parts": earlier}

    def test_a_forcing_function_calling_mode_is_relaxed(self) -> None:
        body = GenerateContentAdapter.next_body(
            _body(
                toolConfig={
                    "functionCallingConfig": {"mode": "ANY"},
                    "includeServerSideToolInvocations": True,
                }
            ),
            [],
            {},
        )
        assert body["toolConfig"]["functionCallingConfig"] == {"mode": "AUTO"}


def _stream(w: _World, body: dict[str, Any]) -> list[dict[str, Any]]:
    from llm_rosetta_gateway._vendor.httpserver import StreamingResponse
    from llm_rosetta_gateway.proxy import handle_streaming

    info = MagicMock()
    info.upstream_url.return_value = "https://api.example.com/v1/chat/completions"
    info.auth_headers.return_value = {"authorization": "Bearer sk-up"}
    info.proxy_url = None
    transport = MagicMock()
    transport.send = AsyncMock(side_effect=w.send)

    async def go() -> list[str]:
        response, _ = await handle_streaming(
            _route(),
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", "google_generate"),
            config=_Config(),
        )
        assert isinstance(response, StreamingResponse)
        return [
            c if isinstance(c, str) else c.decode()
            async for c in response._generator  # noqa: SLF001
        ]

    chunks: list[dict[str, Any]] = []
    for chunk in asyncio.run(go()):
        for line in chunk.splitlines():
            if line.startswith("data: "):
                chunks.append(json.loads(line[6:]))
    return chunks


def _stream_parts(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chunk in chunks:
        for candidate in chunk.get("candidates") or ():
            out.extend((candidate.get("content") or {}).get("parts") or ())
    return out


class TestAStreamingClient:
    def test_without_the_flag_it_gets_the_text_only(self, world) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        parts = _stream_parts(_stream(w, _body(stream=True)))
        assert parts == [{"text": "A gateway is a node."}]

    def test_with_the_flag_the_call_and_result_are_in_the_stream(self, world) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        parts = _stream_parts(
            _stream(
                w,
                _body(
                    stream=True,
                    toolConfig={"includeServerSideToolInvocations": True},
                ),
            )
        )
        calls = [p["toolCall"] for p in parts if "toolCall" in p]
        results = [p["toolResponse"] for p in parts if "toolResponse" in p]
        assert [c["toolName"] for c in calls] == ["wiki:ask"]
        assert results and results[0]["id"] == calls[0]["id"]
        assert parts[-1] == {"text": "A gateway is a node."}
