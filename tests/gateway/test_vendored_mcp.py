"""Tests for vendored MCP Streamable HTTP server-initiated messages."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta_gateway._vendor import httpclient, mcp


def test_runtime_version_matches_the_lock() -> None:
    """The imported module and lock must describe the same mcp release."""
    lock_path = Path(mcp.__file__).with_name("zerodep.lock.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    assert mcp.__version__ == "0.5.1"
    assert lock["modules"]["mcp"]["version"] == mcp.__version__


class _AcceptedResponse(mcp.StreamingResponse):
    """A minimal in-memory 202 response for a JSON-RPC reply POST."""

    def __init__(self) -> None:
        self.status_code = 202
        self.headers = httpclient.CaseInsensitiveDict()
        self._closed = True

    async def aclose(self) -> None:
        """Close the fake response without touching a socket."""


class _FakePostServer:
    """Record POST bodies and optionally hold the response open."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.methods: list[str] = []
        self.urls: list[str] = []
        self.started = asyncio.Event()
        self.reply_finished = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False

    async def request(
        self, method: str, url: str, **kwargs: Any
    ) -> mcp.StreamingResponse:
        """Accept one in-memory POST, or wait until released."""
        self.methods.append(method)
        self.urls.append(url)
        self.messages.append(json.loads(kwargs["data"]))
        self.started.set()
        try:
            if self.block:
                await self.release.wait()
            return _AcceptedResponse()
        finally:
            self.reply_finished.set()


@pytest.fixture
async def harness(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[
    tuple[mcp.StreamableHTTPTransport, _FakePostServer, list[dict[str, Any]]]
]:
    """Build a real transport whose HTTP client is an in-memory fake."""
    received: list[dict[str, Any]] = []
    transport = mcp.StreamableHTTPTransport(
        "http://mcp.test/mcp", message_handler=received.append
    )
    server = _FakePostServer()
    monkeypatch.setattr(transport._client, "request", server.request)
    yield transport, server, received
    await transport.close()


async def _await_replies(transport: mcp.StreamableHTTPTransport) -> None:
    """Await reply tasks tracked by the latest dispatch."""
    tasks = tuple(getattr(transport, "_background", ()))
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)


async def test_server_ping_receives_an_empty_result_post(
    harness: tuple[mcp.StreamableHTTPTransport, _FakePostServer, list[dict[str, Any]]],
) -> None:
    """A server ping with an id gets a JSON-RPC empty-result reply."""
    transport, server, received = harness

    transport._dispatch_incoming({"jsonrpc": "2.0", "id": "ping-1", "method": "ping"})
    await _await_replies(transport)

    assert server.methods == ["POST"]
    assert server.urls == ["http://mcp.test/mcp"]
    assert server.messages == [{"jsonrpc": "2.0", "id": "ping-1", "result": {}}]
    assert received == []


async def test_unknown_server_request_receives_method_not_found(
    harness: tuple[mcp.StreamableHTTPTransport, _FakePostServer, list[dict[str, Any]]],
) -> None:
    """An unsupported server request gets the JSON-RPC method-not-found error."""
    transport, server, received = harness

    transport._dispatch_incoming(
        {"jsonrpc": "2.0", "id": 7, "method": "sampling/createMessage"}
    )
    await _await_replies(transport)

    assert server.messages == [
        {
            "jsonrpc": "2.0",
            "id": 7,
            "error": {"code": -32601, "message": "method not found"},
        }
    ]
    assert received == []


async def test_ordinary_notification_reaches_the_message_handler(
    harness: tuple[mcp.StreamableHTTPTransport, _FakePostServer, list[dict[str, Any]]],
) -> None:
    """A notification is delivered to the handler without a reply POST."""
    transport, server, received = harness
    notification = {
        "jsonrpc": "2.0",
        "method": "notifications/tools/list_changed",
    }

    transport._dispatch_incoming(notification)

    assert received == [notification]
    assert server.messages == []


async def test_close_cancels_a_tracked_pending_reply(
    harness: tuple[mcp.StreamableHTTPTransport, _FakePostServer, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close reaps a pending reply before closing the HTTP client."""
    transport, server, _ = harness

    async def aclose() -> None:
        assert server.reply_finished.is_set(), (
            "HTTP client closed before the reply task finished"
        )

    monkeypatch.setattr(transport._client, "aclose", aclose)
    server.block = True
    transport._dispatch_incoming({"jsonrpc": "2.0", "id": 9, "method": "ping"})
    (task,) = tuple(transport._background)
    await asyncio.wait_for(server.started.wait(), timeout=1)

    try:
        await asyncio.wait_for(transport.close(), timeout=1)
    finally:
        # Clean up a broken implementation after its ordering check has run.
        server.release.set()
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert server.reply_finished.is_set()
    assert transport._background == set()
