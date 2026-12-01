"""A streaming client whose request needs the MCP loop (#1862).

The loop's steps are whole bodies; the answer is replayed as the events of a
stream, with comments to keep the connection warm in between.  The first step
runs before anything is sent, so an upstream refusal keeps its own status.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _mcp_world import _body, _chat, _World, install

from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway._vendor.httpserver import StreamingResponse
from llm_rosetta_gateway.proxy import ProviderMetadataStore, handle_streaming
from llm_rosetta_gateway.proxy import engine
from llm_rosetta_gateway.routing import SelectionContext


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        return install(monkeypatch, _World(script))

    return make


class _Config:
    from llm_rosetta_gateway.transport.mcp_exec import ExecPolicy
    from llm_rosetta_gateway.transport.mcp_fetch import FetchPolicy

    mcp_fetch_policy = FetchPolicy()
    mcp_exec_policy = ExecPolicy()


def _stream(w: _World, body: dict[str, Any]) -> tuple[Any, dict[str, Any], list[str]]:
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

    async def go() -> tuple[Any, dict[str, Any], list[str]]:
        response, profile = await handle_streaming(
            route,
            info,
            json.loads(json.dumps(body)),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            selection=SelectionContext("m", "open_responses"),
            config=_Config(),
        )
        chunks: list[str] = []
        if isinstance(response, StreamingResponse):
            async for chunk in response._generator:
                chunks.append(chunk if isinstance(chunk, str) else chunk.decode())
        return response, profile, chunks

    return asyncio.run(go())


def _events(chunks: list[str]) -> list[dict[str, Any]]:
    out = []
    for chunk in chunks:
        for block in chunk.split("\n\n"):
            for line in block.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    out.append(json.loads(line[6:]))
    return out


class TestAStreamingClient:
    def test_it_gets_the_answer_as_a_stream_with_the_executed_call_in_it(
        self, world
    ) -> None:
        w = world(
            [_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("A gateway is a node.")]
        )
        response, profile, chunks = _stream(w, _body(stream=True))
        assert isinstance(response, StreamingResponse)
        events = _events(chunks)
        types = [e["type"] for e in events]
        assert types[0] == "response.created" and types[-1] == "response.completed"
        assert "response.mcp_call.completed" in types
        assert "response.output_text.delta" in types
        done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
        assert [i["type"] for i in done] == ["mcp_call", "message"]
        assert done[0]["output"] == "result of ask"
        assert w.mcp_calls == [("ask", {"q": "x"})]

    def test_the_completed_event_carries_the_whole_body_and_summed_usage(
        self, world
    ) -> None:
        w = world(
            [_chat(calls=[("c", "ask", {})], usage=(10, 5)), _chat("ok", usage=(30, 7))]
        )
        _, _, chunks = _stream(w, _body(stream=True))
        final = _events(chunks)[-1]["response"]
        assert final["status"] == "completed"
        assert final["usage"]["input_tokens"] == 40
        assert [i["type"] for i in final["output"]] == ["mcp_call", "message"]

    def test_the_text_arrives_whole_and_in_order(self, world) -> None:
        w = world([_chat("just words")])
        _, _, chunks = _stream(w, _body(stream=True))
        text = [e for e in _events(chunks) if e["type"] == "response.output_text.delta"]
        assert [e["delta"] for e in text] == ["just words"]
        numbers = [e["sequence_number"] for e in _events(chunks)]
        assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)

    def test_an_upstream_refusal_on_the_first_step_keeps_its_status(
        self, world
    ) -> None:
        w = world([(429, {"error": {"message": "slow down"}})])
        response, _, chunks = _stream(w, _body(stream=True))
        assert not isinstance(response, StreamingResponse)
        assert response.status_code in (429, 502, 503)
        assert chunks == []

    def test_a_later_step_failing_ends_the_stream_with_an_incomplete_response(
        self, world
    ) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), (500, {"error": {"message": "x"}})])
        _, _, chunks = _stream(w, _body(stream=True))
        events = _events(chunks)
        assert events[-1]["type"] == "response.incomplete"
        assert events[-1]["response"]["incomplete_details"] == {
            "reason": "upstream_error"
        }
        assert events[-1]["response"]["output"][0]["type"] == "mcp_call"

    def test_a_request_that_needs_approval_is_looped_too(
        self, world, monkeypatch
    ) -> None:
        """Flipped (#1862 E2): it was not expanded, so the ordinary path ran."""
        w = world([_chat("from memory")])
        called: list[Any] = []

        async def fake(*args: Any, **kwargs: Any) -> Any:
            called.append(1)
            raise RuntimeError("the ordinary streaming path was taken")

        import llm_rosetta_gateway.proxy.streaming as streaming_module

        monkeypatch.setattr(streaming_module, "serve_mcp_stream", fake)
        with pytest.raises(Exception):
            _stream(w, _body(approval=None, stream=True))
        assert called == [1]

    def test_a_streaming_request_with_no_mcp_server_never_looks(
        self, world, monkeypatch
    ) -> None:
        w = world([_chat("x")])
        asked: list[Any] = []

        import llm_rosetta_gateway.proxy.streaming as streaming_module

        real = streaming_module.state_from_pipeline
        monkeypatch.setattr(
            streaming_module,
            "state_from_pipeline",
            lambda *a, **k: asked.append(1) or real(*a, **k),
        )
        body = {"model": "m", "input": "hi", "stream": True}
        with pytest.raises(Exception):
            _stream(w, body)  # the transport has no streaming: it is the ordinary path
        assert asked == []


class TestKeepalive:
    def test_comments_are_sent_while_the_loop_works(self, world, monkeypatch) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), _chat("done")])
        monkeypatch.setattr(engine, "MCP_KEEPALIVE_S", 0.01)
        slow = w.mcp_answer

        async def slow_call(url, name, arguments, **kw):
            await asyncio.sleep(0.08)
            return (
                await w.call.__wrapped__(url, name, arguments, **kw)
                if hasattr(w.call, "__wrapped__")
                else slow(name, arguments)
            )

        from llm_rosetta_gateway.proxy import mcp_loop

        monkeypatch.setattr(mcp_loop, "call_tool", slow_call)
        _, _, chunks = _stream(w, _body(stream=True))
        assert any(c.startswith(": keep-alive") for c in chunks)
        assert _events(chunks)[-1]["type"] == "response.completed"
        assert not any(c.startswith(": keep-alive") for c in chunks[-3:])

    def test_the_interval_is_under_the_servers_disconnect_check(self) -> None:
        from llm_rosetta_gateway._vendor import httpserver

        assert engine.MCP_KEEPALIVE_S < httpserver._STREAMING_DISCONNECT_CHECK_INTERVAL


class TestApprovalOverAStream:
    """The held call and its release work for a streaming client too (#1862 E2)."""

    def test_a_gated_call_is_asked_and_then_run_when_approved(self, world) -> None:
        w = world([_chat(calls=[("c1", "ask", {"q": "x"})]), _chat("done")])
        body = {**_body(approval=None), "stream": True}
        _, _, chunks = _stream(w, body)
        done = [
            e for e in _events(chunks) if e.get("type") == "response.output_item.done"
        ]
        request = [
            e["item"] for e in done if e["item"]["type"] == "mcp_approval_request"
        ]
        assert len(request) == 1 and w.mcp_calls == []
        again = {
            **body,
            "input": [
                {"type": "message", "role": "user", "content": "q"},
                request[0],
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": request[0]["id"],
                    "approve": True,
                },
            ],
        }
        _, _, chunks = _stream(w, again)
        assert w.mcp_calls == [("ask", {"q": "x"})]
        kinds = [
            e["item"]["type"]
            for e in _events(chunks)
            if e.get("type") == "response.output_item.done"
        ]
        assert kinds == ["mcp_call", "message"]


class TestAStreamingApproval:
    """An approval the gateway settled itself is not reported as dropped (#1862)."""

    @staticmethod
    def _answered(w: _World) -> dict[str, Any]:
        from _mcp_world import _run

        status, data, _ = _run(w, _body(approval=None))
        assert status == 200
        (request,) = data["output"]
        question = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "what is a gateway?"}],
        }
        return {
            **_body(approval=None),
            "stream": True,
            "input": [
                question,
                request,
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": request["id"],
                    "approve": True,
                },
            ],
        }

    def test_a_settled_approval_leaves_no_approval_warning(
        self, world, caplog: pytest.LogCaptureFixture
    ) -> None:
        w = world(
            [
                _chat(calls=[("c1", "ask", {"q": "x"})]),
                _chat("A gateway is a node."),
            ]
        )
        body = self._answered(w)
        with caplog.at_level("WARNING"):
            response, _, chunks = _stream(w, body)
        assert isinstance(response, StreamingResponse)
        assert "response.completed" in "".join(chunks)
        assert not [r for r in caplog.records if "pproval" in str(r.args)]
