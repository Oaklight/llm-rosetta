"""Every proxy route's self-built refusal comes from one builder (#2029).

A route names the failure — status, message, code and the client's dialect —
and :func:`error_response_for_source` spells the envelope.  These tests pin the
status and body for the representative refusals each route builds itself (a
dispatch miss, a missing model, an unknown model, an unready provider), and
prove two routes answer the same condition with the same dialect envelope.

Upstream-relayed bodies are not covered: they are the upstream's own bytes and
stay that way (``relay_response``).  The ``x-request-id`` an early rejection
carries is pinned over a socket in ``test_rejected_requests.py``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.app.routes_batch import _resolution_error
from llm_rosetta_gateway.app.routes_llm import handle_google_generate
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.pipelines.embeddings import handle_embeddings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _request(body: Any, *, headers: dict[str, str] | None = None) -> MagicMock:
    """A request a typed or chat handler can read without an app."""
    request = MagicMock()
    request.json.return_value = body
    request.headers = headers or {}
    request.app = MagicMock()
    request.app.metrics = None
    request.app.request_log = None
    request.app.transport = MagicMock()
    return request


def _config() -> GatewayConfig:
    """A config with no provider and no model: every lookup is a refusal."""
    return GatewayConfig(
        {"providers": {}, "models": {}, "server": {"open_on_no_keys": True}}
    )


def _body(response: Any) -> dict[str, Any]:
    return json.loads(response.body)


class _Served:
    """A running gateway and a raw HTTP client for it."""

    def __init__(self, port: int) -> None:
        self.port = port

    async def post(
        self, path: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        raw = json.dumps(body).encode()
        request = (
            f"POST {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n"
        ).encode() + raw
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write(request)
        await writer.drain()
        writer.write_eof()
        data = await reader.read()
        writer.close()
        head, _, payload = data.partition(b"\r\n\r\n")
        status_line, *header_lines = head.decode().split("\r\n")
        headers = {
            key.strip().lower(): value.strip()
            for key, _, value in (line.partition(":") for line in header_lines)
        }
        return int(status_line.split()[1]), headers, json.loads(payload or b"{}")


@asynccontextmanager
async def _serve() -> AsyncIterator[_Served]:
    app = await create_app(_config())
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        yield _Served(listener.sockets[0].getsockname()[1])
    finally:
        listener.close()
        await listener.wait_closed()


# ---------------------------------------------------------------------------
# One route, one refusal: the envelope the client's dialect names
# ---------------------------------------------------------------------------


def test_google_unknown_method_is_a_google_404() -> None:
    """A dispatch miss is the Google envelope, not a raw literal.

    No ``x-request-id`` is asserted here: the handler sets none, and the
    server's response hook stamps the id it records the row under.  That the
    header and the row agree is proven over a socket in
    ``test_rejected_requests.py``.
    """
    response = asyncio.run(handle_google_generate(_request({}), "m:rewrite"))

    assert response.status_code == 404
    assert _body(response) == {
        "error": {
            "code": 404,
            "message": "Unknown Google GenAI method",
            "status": "INVALID_ARGUMENT",
        }
    }


def test_typed_missing_model_is_the_pre_parse_openai_envelope() -> None:
    """An unreadable dialect keeps the OpenAI shape it has always carried."""
    response = asyncio.run(handle_embeddings(_request({}), _config()))

    assert response.status_code == 400
    assert _body(response) == {
        "error": {
            "message": "Missing 'model' in request body",
            "type": "invalid_request_error",
            "code": None,
        }
    }
    assert response.headers["x-request-id"]


def test_typed_unknown_model_names_the_detected_dialect() -> None:
    """A Google-shaped body gets the Google envelope once the body is read."""
    response = asyncio.run(
        handle_embeddings(
            _request({"model": "nope", "requests": [{"content": {}}]}), _config()
        )
    )

    assert response.status_code == 404
    assert _body(response) == {
        "error": {
            "code": 404,
            "message": "Unknown model: 'nope'. Configured: (none)",
            # Google names a missing resource NOT_FOUND, the word the chat
            # route's unknown-model refusal already uses.
            "status": "NOT_FOUND",
        }
    }
    assert response.headers["x-request-id"]


def test_typed_unknown_model_speaks_openai_like_the_chat_route() -> None:
    """An OpenAI body gets the same words the chat route uses for a model miss.

    The typed flow answered ``type: model_not_found`` with no ``code``; the
    chat route says ``invalid_request_error`` with ``code: model_not_found``.
    One shared table now spells both.
    """
    response = asyncio.run(
        handle_embeddings(_request({"model": "nope", "input": "hi"}), _config())
    )

    assert response.status_code == 404
    assert _body(response) == {
        "error": {
            "message": "Unknown model: 'nope'. Configured: (none)",
            "type": "invalid_request_error",
            "code": "model_not_found",
        }
    }


def test_typed_provider_not_ready_is_the_detected_dialect(monkeypatch) -> None:
    """A post-parse refusal the client can retry still speaks its dialect.

    The body is read before the provider is resolved, so "nothing can serve
    this" is answered in the Google envelope the body implied, not the
    pre-parse OpenAI shape.
    """
    from llm_rosetta_gateway.transport.provider_readiness import ProviderNotReady

    def _not_ready(
        self: GatewayConfig, model: str, *, excluded: frozenset = frozenset()
    ):
        raise ProviderNotReady(model)

    monkeypatch.setattr(GatewayConfig, "resolve_embedding", _not_ready)
    response = asyncio.run(
        handle_embeddings(
            _request({"model": "m", "requests": [{"content": {}}]}), _config()
        )
    )

    assert response.status_code == 503
    body = _body(response)
    assert "status" in body["error"] and "type" not in body["error"]
    assert response.headers["Retry-After"] == "5"


def test_batch_resolution_failure_is_the_surface_envelope() -> None:
    """The batch relay's own refusal is built by the same helper."""
    response = _resolution_error("unknown_provider", "openai", "rid-1")

    assert response.status_code == 400
    assert _body(response) == {
        "error": {
            "message": (
                "?provider= names a provider that is not configured for this "
                "format, or that declares no native batch surface"
            ),
            "type": "invalid_request_error",
            "code": None,
        }
    }
    assert response.headers["x-request-id"] == "rid-1"


# ---------------------------------------------------------------------------
# Two routes, one condition: the same dialect envelope
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "status"),
    [
        pytest.param(
            {"messages": [{"role": "user", "content": "hi"}]}, 400, id="missing-model"
        ),
        pytest.param(
            {"model": "nope", "messages": [{"role": "user", "content": "hi"}]},
            404,
            id="unknown-model",
        ),
    ],
)
async def test_messages_chat_and_count_tokens_answer_alike(
    body: dict[str, Any], status: int
) -> None:
    """The chat route and its count-tokens sibling share the Messages refusal."""
    async with _serve() as served:
        chat_status, chat_headers, chat_body = await served.post("/v1/messages", body)
        count_status, count_headers, count_body = await served.post(
            "/v1/messages/count_tokens", body
        )

    assert chat_status == count_status == status
    assert chat_body == count_body
    assert chat_body["type"] == "error"
    assert chat_headers["x-request-id"]
    assert count_headers["x-request-id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "status"),
    [
        pytest.param({"input": "hi"}, 400, id="missing-model"),
        pytest.param({"model": "nope", "input": "hi"}, 404, id="unknown-model"),
    ],
)
async def test_responses_chat_and_compact_answer_alike(
    body: dict[str, Any], status: int
) -> None:
    """The Responses route and its compact sibling share the OpenAI refusal."""
    async with _serve() as served:
        chat_status, chat_headers, chat_body = await served.post("/v1/responses", body)
        compact_status, compact_headers, compact_body = await served.post(
            "/v1/responses/compact", body
        )

    assert chat_status == compact_status == status
    assert chat_body == compact_body
    assert "error" in chat_body
    assert chat_headers["x-request-id"]
    assert compact_headers["x-request-id"]
