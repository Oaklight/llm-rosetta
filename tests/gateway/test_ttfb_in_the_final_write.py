"""The time to headers reaches the row without its own commit for a stream.

``profile.ttfb_ms`` is the client-visible time to headers.  It was written by
an extra ``UPDATE`` after every response.  For a stream the final write that
already follows the body now carries it, so a stream costs two commits (the
insert and the final write), not three.  A non-streaming response has no later
write, so it keeps the one ``UPDATE``.  Both paths must still end with the
value in the row, and a stream's value is the one the headers hook measured.

This drives the whole stack on a socket, because the stream's write reads the
value from the request context across the server's write phase.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any


from llm_rosetta_gateway.app import GatewayExtensions, create_app
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.transport._base import UpstreamResponse

_CHUNK: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
}
_OK_BODY: dict[str, Any] = {
    "id": "resp-1",
    "object": "chat.completion",
    "choices": [{"message": {"role": "assistant", "content": "hi"}, "index": 0}],
}


class _ChunkStream:
    status_code = 200
    is_error = False

    def __init__(self, *chunks: Any) -> None:
        self._chunks = list(chunks)

    async def read_error(self) -> str:  # pragma: no cover
        return ""

    async def close(self) -> None:
        """Nothing to close."""

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        if not self._chunks:
            raise StopAsyncIteration
        await asyncio.sleep(0.05)
        return self._chunks.pop(0)


class _Transport:
    async def send_streaming(self, provider_info: Any, url: str, body: Any, **kw: Any):
        provider_info.auth_headers()
        return _ChunkStream(_CHUNK)

    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        raw = json.dumps(_OK_BODY).encode()
        return UpstreamResponse(status_code=200, body=_OK_BODY, raw_content=raw)

    async def close(self) -> None:
        """Nothing to close."""


@asynccontextmanager
async def _served(tmp_path: Any):
    config = GatewayConfig(
        {
            "providers": {
                "a": {
                    "type": "chat_completions",
                    "api_key": "sk-a",
                    "base_url": "https://a.test",
                }
            },
            "models": {"m": {"providers": ["a"]}},
            "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
        }
    )
    app: Any = await create_app(
        config, extensions=GatewayExtensions(transport=_Transport())
    )
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        yield app, listener.sockets[0].getsockname()[1]
    finally:
        listener.close()
        await listener.wait_closed()


async def _post(port: int, body: dict[str, Any]) -> bytes:
    raw = json.dumps(body).encode()
    request = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n"
    ).encode() + raw
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    return data


async def _row_with_ttfb(app: Any) -> dict[str, Any]:
    """The one row, once its time to headers has been written."""
    for _ in range(100):
        entries, _total = await app.persistence.query_log_entries(limit=10)
        if entries and "ttfb_ms" in (entries[0].get("profile") or {}):
            (row,) = entries
            return row
        await asyncio.sleep(0.05)
    raise AssertionError("ttfb_ms never reached the row")


def _count_commits(app: Any) -> list[int]:
    counter = [0]
    conn = app.persistence._conn
    real = conn.commit

    async def counting() -> None:
        counter[0] += 1
        await real()

    conn.commit = counting
    return counter


_CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


async def test_a_stream_writes_it_with_its_final_state_in_two_commits(tmp_path):
    async with _served(tmp_path) as (app, port):
        commits = _count_commits(app)
        data = await _post(port, {**_CHAT, "stream": True})
        assert b"200" in data.split(b"\r\n", 1)[0]
        row = await _row_with_ttfb(app)
        await asyncio.sleep(0.2)  # a late second write would show here

        assert commits[0] == 2  # the insert and the final write
        profile = row["profile"]
        assert profile["stream_complete"] is True
        # Headers precede the first chunk, and the first chunk precedes the end.
        assert 0 < profile["ttfb_ms"]
        assert profile["stream_ttfb_ms"] > 0
        assert profile["stream_duration_ms"] >= profile["stream_ttfb_ms"]
        assert row["ttft_ms"] == profile["stream_ttfb_ms"]


async def test_a_non_streaming_response_keeps_its_one_update(tmp_path):
    async with _served(tmp_path) as (app, port):
        commits = _count_commits(app)
        data = await _post(port, _CHAT)
        assert b"200" in data.split(b"\r\n", 1)[0]
        row = await _row_with_ttfb(app)

        assert commits[0] == 2  # the insert and the headers-time update
        assert row["profile"]["ttfb_ms"] > 0
        assert row.get("ttft_ms") is None
