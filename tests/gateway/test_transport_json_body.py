"""The HTTP transport puts the same bytes on the wire as the client's ``json=`` would.

The vendored client dumps ``json=`` with ``ensure_ascii=False``, which is the
slower C encoder path.  The transport dumps an ASCII-only body with
``ensure_ascii=True`` instead and keeps that result only when it holds no
``\\u`` escape.  Each case below compares with the dump the client makes.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_rosetta_gateway.transport.http.transport import (
    HttpTransport,
    encode_json_body,
)


def _client_dump(body: Any) -> bytes:
    return json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")


_BODIES = {
    "ascii": {"model": "m", "messages": [{"role": "user", "content": "hi there"}]},
    "cjk": {"messages": [{"role": "user", "content": "你好，世界"}]},
    "emoji": {"messages": [{"role": "user", "content": "ok \U0001f600"}]},
    "latin": {"messages": [{"role": "user", "content": "café"}]},
    "newline and tab": {"messages": [{"role": "user", "content": "a\nb\tc"}]},
    "control char": {"messages": [{"role": "user", "content": "a\x01b"}]},
    "literal backslash-u": {
        "messages": [{"role": "user", "content": "path C:\\users"}]
    },
    "escaped quote": {"messages": [{"role": "user", "content": 'say "hi"'}]},
    "non-ascii key": {"ключ": 1},
    "nested": {"a": [{"b": [1, 2.5, None, True, {"c": "d"}]}], "e": {}},
    "empty": {},
}


@pytest.mark.parametrize("name", list(_BODIES))
def test_the_payload_is_the_bytes_the_client_would_send(name):
    body = _BODIES[name]

    assert encode_json_body(body) == _client_dump(body)


@pytest.mark.parametrize(
    "body",
    [{"x": float("nan")}, {"x": float("inf")}, {"x": object()}, {"x": {1, 2}}],
    ids=["nan", "inf", "object", "set"],
)
def test_a_body_that_does_not_serialize_is_left_to_the_client(body):
    # The client raises its own error for these; the transport must not mask it.
    assert encode_json_body(body) is None


class _Client:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def post(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        raise RuntimeError("stop after the call is recorded")


class _Provider:
    proxy_url = None
    timeout = None
    extra_headers: dict[str, str] = {}
    session_header = None

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer k"}

    def session_headers(self) -> dict[str, str]:
        return {}

    def request_headers(self) -> dict[str, str]:
        return {}


def _transport() -> tuple[Any, _Client]:
    transport: Any = HttpTransport()
    client = _Client()
    transport._pool = type("Pool", (), {"get": lambda self, proxy: client})()
    return transport, client


def _provider() -> Any:
    return _Provider()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", ["ascii", "cjk"])
async def test_the_transport_sends_the_encoded_payload(name, stream):
    transport, client = _transport()
    send = transport.send_streaming if stream else transport.send

    with pytest.raises(RuntimeError):
        await send(_provider(), "http://x.test/v1/chat", _BODIES[name])

    (call,) = client.calls
    assert call["data"] == _client_dump(_BODIES[name])
    assert "json" not in call
    assert call["headers"]["Content-Type"] == "application/json"
    assert call.get("stream", False) is stream


async def test_a_body_that_does_not_serialize_still_goes_to_the_client_as_json():
    transport, client = _transport()
    body = {"x": float("nan")}

    with pytest.raises(RuntimeError):
        await transport.send(_provider(), "http://x.test/v1/chat", body)

    (call,) = client.calls
    assert call["json"] is body
    assert "data" not in call
