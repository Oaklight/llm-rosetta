"""The panel's stream test goes through the admin API, not the browser (#1927).

The gateway rotates the internal proxy token on a timer, so a copy the page
holds goes stale and the browser's own call to ``/v1`` starts answering 401.
The relay reads the token at request time and streams the upstream bytes back
to the admin session; these tests pin the token, the passthrough and the
cleanup.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from _admin_app import fake_app

from llm_rosetta_gateway.admin.routes import testing as testing_routes
from llm_rosetta_gateway.admin.routes.testing import relay_test_stream
from llm_rosetta_gateway._vendor.httpserver import Response, StreamingResponse


class _Upstream:
    """A stand-in for the vendored client's streaming response."""

    def __init__(
        self,
        chunks: list[bytes],
        status_code: int = 200,
        content_type: str = "text/event-stream",
    ) -> None:
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self._chunks = chunks
        self.closed = False

    async def aiter_bytes(self) -> Any:
        for chunk in self._chunks:
            yield chunk

    async def aread(self) -> bytes:
        return b"".join(self._chunks)

    async def aclose(self) -> None:
        self.closed = True


class _Client:
    """A stand-in for the vendored async HTTP client."""

    def __init__(self, upstream: _Upstream) -> None:
        self.upstream = upstream
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.options: dict[str, Any] = {}
        self.closed = False

    async def post(self, url: str, **kwargs: Any) -> _Upstream:
        self.calls.append((url, kwargs))
        return self.upstream

    async def aclose(self) -> None:
        self.closed = True


class _Catalogue:
    def __init__(self, client: _Client) -> None:
        self.client = client

    def http_client(self, **options: Any) -> _Client:
        self.client.options = options
        return self.client


def _request(app: SimpleNamespace, body: Any) -> SimpleNamespace:
    return SimpleNamespace(
        app=app, path_params={}, method="POST", headers={}, json=lambda: body
    )


def _app(token: str = "rsk-internal-current") -> SimpleNamespace:
    return fake_app(internal_token=token, _bind_host="0.0.0.0", _bind_port=18999)


def _wire(monkeypatch: Any, upstream: _Upstream) -> _Client:
    client = _Client(upstream)
    monkeypatch.setattr(testing_routes, "catalogue", lambda: _Catalogue(client))
    return client


@pytest.mark.asyncio
async def test_the_relay_uses_the_current_token_and_streams_the_chunks(
    monkeypatch,
) -> None:
    upstream = _Upstream([b"data: a\n\n", b"data: [DONE]\n\n"])
    client = _wire(monkeypatch, upstream)

    response = await relay_test_stream(
        _request(_app(), {"payload": {"model": "m", "stream": True}})
    )

    assert isinstance(response, StreamingResponse)
    assert response.content_type == "text/event-stream"
    assert response.headers.get("Cache-Control") == "no-cache"
    chunks = [chunk async for chunk in response._generator]
    assert chunks == [b"data: a\n\n", b"data: [DONE]\n\n"]

    url, kwargs = client.calls[0]
    assert url == "http://127.0.0.1:18999/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer rsk-internal-current"
    assert kwargs["stream"] is True
    assert kwargs["json"] == {"model": "m", "stream": True}
    assert upstream.closed and client.closed


@pytest.mark.asyncio
async def test_a_refusal_is_one_body_with_its_status(monkeypatch) -> None:
    body = b'{"error": {"message": "Invalid or missing API key"}}'
    upstream = _Upstream([body], status_code=401, content_type="application/json")
    client = _wire(monkeypatch, upstream)

    response = await relay_test_stream(
        _request(_app(), {"payload": {"model": "m", "stream": True}, "provider": "p"})
    )

    assert isinstance(response, Response)
    assert not isinstance(response, StreamingResponse)
    assert response.status_code == 401
    assert response.body == body
    assert response.headers["Content-Type"] == "application/json"
    assert client.calls[0][1]["headers"]["X-Rosetta-Provider-Pin"] == "p"
    assert upstream.closed and client.closed


@pytest.mark.asyncio
async def test_no_internal_token_is_a_500_and_no_call(monkeypatch) -> None:
    upstream = _Upstream([])
    client = _wire(monkeypatch, upstream)

    response = await relay_test_stream(
        _request(_app(token=""), {"payload": {"model": "m", "stream": True}})
    )

    assert response.status_code == 500
    assert client.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"endpoint": "/v1/chat/completions"},
        {"payload": {"model": "m", "stream": True}, "endpoint": "v1/chat/completions"},
        {"payload": "not an object"},
        [],
    ],
)
@pytest.mark.asyncio
async def test_a_bad_body_is_refused_before_any_call(monkeypatch, body) -> None:
    upstream = _Upstream([])
    client = _wire(monkeypatch, upstream)

    response = await relay_test_stream(_request(_app(), body))

    assert response.status_code == 400
    assert client.calls == []
