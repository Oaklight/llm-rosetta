"""A declared session reaches the validation cursor on the Messages -> Chat path.

#1274 S1 reads the id the client declared and S2 keys the verified prefix on it.
Each has unit tests; this one drives a real app, so a break in the wiring between
the header, ``prepare_request`` and the pipeline (the id never arriving, or
arriving as the project fingerprint) fails here and not in production.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from llm_rosetta.converters.base.helpers import cache
from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.routing.conversation import declared_session
from llm_rosetta_gateway.transport._base import UpstreamResponse

_PAYLOAD = {
    "id": "r",
    "object": "chat.completion",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
}
_SESSION = "7d1f0b8c-0000-4000-8000-00000000abcd"


class _Http:
    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        raw = json.dumps(_PAYLOAD).encode()
        return UpstreamResponse(status_code=200, body=_PAYLOAD, raw_content=raw)

    async def send_streaming(self, *args: Any, **kw: Any) -> Any:
        raise AssertionError("not streamed")

    async def close(self) -> None:
        """Nothing to close."""


def _history(n: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for i in range(n):
        messages.append({"role": "user", "content": f"question {i}"})
        messages.append({"role": "assistant", "content": f"answer {i}"})
    messages.append({"role": "user", "content": "next"})
    return messages


async def _post(port: int, body: dict[str, Any], headers: dict[str, str]) -> int:
    raw = json.dumps(body).encode()
    extra = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    request = (
        "POST /v1/messages HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\n{extra}Content-Length: {len(raw)}\r\n\r\n"
    ).encode() + raw
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    return int(data.split(b"\r\n")[0].decode().split()[1])


@pytest.fixture()
async def served(tmp_path):
    config = GatewayConfig(
        {
            "providers": {
                "p": {
                    "type": "chat_completions",
                    "api_key": "k",
                    "base_url": "http://p.local",
                }
            },
            "models": {"m": "p"},
            "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
        }
    )
    app = await create_app(config)
    wired: Any = app
    wired.transport = _Http()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    cache._epoch_cache.clear()
    try:
        yield listener.sockets[0].getsockname()[1]
    finally:
        listener.close()
        await listener.wait_closed()
        cache._epoch_cache.clear()


def _message_keys() -> list[Any]:
    return [key for key in cache._epoch_cache if key[1] == "messages"]


async def test_a_declared_header_keys_the_cursor_and_the_next_turn_hits_it(served):
    expected = declared_session({"x-claude-code-session-id": _SESSION}, None)
    assert expected is not None
    headers = {"x-claude-code-session-id": _SESSION}

    first = {"model": "m", "max_tokens": 10, "messages": _history(3)}
    assert await _post(served, first, headers) == 200
    assert [key[0] for key in _message_keys()] == [expected]

    stored = cache._epoch_cache[_message_keys()[0]]
    # The next turn: the whole history again, plus the reply and a new question.
    appended = [
        *first["messages"],
        {"role": "assistant", "content": "a reply"},
        {"role": "user", "content": "another question"},
    ]
    second = {"model": "m", "max_tokens": 10, "messages": appended}
    assert await _post(served, second, headers) == 200

    # The second turn extended the chain recorded by the first.
    grown = cache._epoch_cache[_message_keys()[0]]
    assert len(grown) > len(stored)
    assert grown[: len(stored)] == stored


async def test_two_sessions_keep_two_chains(served):
    body = {"model": "m", "max_tokens": 10, "messages": _history(3)}
    for sid in (
        "aaaaaaaa-0000-4000-8000-000000000001",
        "bbbbbbbb-0000-4000-8000-000000000002",
    ):
        assert await _post(served, body, {"x-claude-code-session-id": sid}) == 200

    assert len({key[0] for key in _message_keys()}) == 2


async def test_a_request_declaring_nothing_shares_the_none_chain(served):
    body = {"model": "m", "max_tokens": 10, "messages": _history(3)}

    assert await _post(served, body, {}) == 200

    # No carrier: the opening-derived id must never key state (#1274 S1).
    assert [key[0] for key in _message_keys()] == [None]
