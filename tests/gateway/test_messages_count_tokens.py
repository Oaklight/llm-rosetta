"""``POST /v1/messages/count_tokens`` — delegated to the upstream (#1404).

The route forwards the client's body unchanged (bar the model name) to the
target's own ``/count_tokens`` endpoint and relays the answer verbatim.  A
target that does not speak Messages answers 501: there is no counting endpoint
to call and no IR form to convert a count into.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig


class _Recorder:
    """A stand-in Anthropic upstream: records the request, answers a count."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.response_body: dict[str, Any] = {"input_tokens": 7}
        self.status = 200

    def handler(self) -> type[BaseHTTPRequestHandler]:
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length else b""
                recorder.requests.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                        "body": json.loads(raw or b"{}"),
                    }
                )
                payload = json.dumps(recorder.response_body).encode()
                self.send_response(recorder.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        return Handler


@pytest.fixture()
def upstream() -> Iterator[tuple[_Recorder, str]]:
    recorder = _Recorder()
    server = ThreadingHTTPServer(("127.0.0.1", 0), recorder.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield recorder, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class Served:
    def __init__(self, port: int) -> None:
        self.port = port

    async def post(
        self, path: str, body: dict[str, Any] | str
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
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
async def _serve(raw_config: dict[str, Any]) -> AsyncIterator[Served]:
    app = await create_app(GatewayConfig(raw_config))
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        yield Served(listener.sockets[0].getsockname()[1])
    finally:
        listener.close()
        await listener.wait_closed()


def _config(provider_url: str, provider_type: str = "messages") -> dict[str, Any]:
    return {
        "providers": {
            "Up": {
                "type": provider_type,
                "base_url": provider_url,
                "api_key": "k",
            }
        },
        "models": {"claude-alias": {"provider": "Up", "upstream_model": "claude-real"}},
        "server": {"open_on_no_keys": True},
    }


@pytest.fixture()
async def served(upstream: tuple[_Recorder, str]) -> AsyncIterator[Served]:
    _, url = upstream
    async with _serve(_config(url)) as app:
        yield app


_COUNT_BODY: dict[str, Any] = {
    "model": "claude-alias",
    "messages": [{"role": "user", "content": "Hello"}],
    "system": "You are helpful.",
    "tools": [{"name": "t", "input_schema": {"type": "object"}}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["/v1/messages/count_tokens", "/messages/count_tokens"]
)
async def test_body_is_forwarded_unchanged_and_answer_relayed(
    served: Served, upstream: tuple[_Recorder, str], path: str
) -> None:
    recorder, _ = upstream

    status, headers, body = await served.post(path, _COUNT_BODY)

    assert status == 200
    assert body == {"input_tokens": 7}
    assert headers["x-rosetta-conversion"] == "passthrough"
    assert "x-rosetta-token-count" not in headers

    assert len(recorder.requests) == 1
    forwarded = recorder.requests[0]
    assert forwarded["path"] == "/v1/messages/count_tokens"
    # Only the model name changes: the client alias becomes the upstream id,
    # and every other field — messages, system, tools — crosses untouched.
    assert forwarded["body"] == dict(_COUNT_BODY, model="claude-real")


@pytest.mark.asyncio
async def test_the_row_names_the_lane_that_served(
    upstream: tuple[_Recorder, str], tmp_path
) -> None:
    """The alias is what the row records as the lane (#1430).

    The route notes it with the provider, before the breaker; nothing after the
    call records it again.
    """
    from llm_rosetta_gateway.observability import PersistenceManager, RequestLog
    from llm_rosetta_gateway.ops import OpsContext

    _, url = upstream
    pm = await PersistenceManager.create(str(tmp_path))
    app = await create_app(GatewayConfig(_config(url)))
    request_log = RequestLog(persistence=pm)
    wired: Any = app
    wired.ops_ctx = OpsContext(request_log=request_log, persistence=pm)
    wired.request_log = request_log
    wired.persistence = pm
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        served = Served(listener.sockets[0].getsockname()[1])
        status, _, _ = await served.post("/v1/messages/count_tokens", _COUNT_BODY)
        assert status == 200
        rows, _total = await pm.query_log_entries(limit=5)
    finally:
        listener.close()
        await listener.wait_closed()
        await pm.close()

    assert (rows[0]["target_provider_name"], rows[0]["upstream_model"]) == (
        "Up",
        "claude-real",
    )


@pytest.mark.asyncio
async def test_upstream_error_is_relayed_verbatim(
    served: Served, upstream: tuple[_Recorder, str]
) -> None:
    recorder, _ = upstream
    recorder.status = 400
    recorder.response_body = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "max_tokens: nope"},
    }

    status, _, body = await served.post(
        "/v1/messages/count_tokens", dict(_COUNT_BODY, max_tokens=100)
    )

    assert status == 400
    assert body["error"]["message"] == "max_tokens: nope"


@pytest.mark.asyncio
async def test_unparseable_body_is_a_400_in_the_messages_envelope(
    served: Served,
) -> None:
    status, _, body = await served.post("/v1/messages/count_tokens", "{not json")

    assert status == 400
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"


@pytest.mark.asyncio
async def test_missing_model_is_a_400(served: Served) -> None:
    status, _, body = await served.post(
        "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}]}
    )

    assert status == 400
    assert body["error"]["type"] == "invalid_request_error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["/v1/messages/count_tokens", "/messages/count_tokens"]
)
@pytest.mark.parametrize("target", ["open_responses", "chat_completions"])
async def test_non_messages_target_is_a_501(
    upstream: tuple[_Recorder, str], path: str, target: str
) -> None:
    recorder, url = upstream
    raw = _config(url, provider_type=target)

    async with _serve(raw) as app:
        status, _, body = await app.post(path, _COUNT_BODY)

    assert status == 501
    assert body["type"] == "error"
    assert "messages upstream" in body["error"]["message"]
    # The refusal happens before any upstream call is made.
    assert recorder.requests == []


@pytest.mark.asyncio
async def test_the_501_row_names_the_lane_too(
    upstream: tuple[_Recorder, str], tmp_path
) -> None:
    """The refusal is answered before the shared flow ever runs.

    Its own note is the only place that path records the lane, so the row for
    a wrong-format target would otherwise name the provider and nothing else.
    """
    from llm_rosetta_gateway.observability import PersistenceManager, RequestLog
    from llm_rosetta_gateway.ops import OpsContext

    recorder, url = upstream
    pm = await PersistenceManager.create(str(tmp_path))
    app = await create_app(GatewayConfig(_config(url, provider_type="open_responses")))
    request_log = RequestLog(persistence=pm)
    wired: Any = app
    wired.ops_ctx = OpsContext(request_log=request_log, persistence=pm)
    wired.request_log = request_log
    wired.persistence = pm
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        served = Served(listener.sockets[0].getsockname()[1])
        status, _, _body = await served.post("/v1/messages/count_tokens", _COUNT_BODY)
        assert status == 501
        rows, _total = await pm.query_log_entries(limit=5)
    finally:
        listener.close()
        await listener.wait_closed()
        await pm.close()

    assert recorder.requests == []
    assert (rows[0]["status_code"], rows[0]["upstream_model"]) == (501, "claude-real")


@pytest.mark.asyncio
async def test_route_is_registered() -> None:
    app = await create_app(
        GatewayConfig({"providers": {}, "server": {"open_on_no_keys": True}})
    )

    patterns = {route.pattern.pattern for route in app._routes}
    assert "^/v1/messages/count_tokens$" in patterns

    count_route = next(
        route
        for route in app._routes
        if route.pattern.fullmatch("/v1/messages/count_tokens")
    )
    assert "POST" in count_route.methods


@pytest.mark.asyncio
async def test_a_dead_host_is_counted_against_its_lane() -> None:
    """A refusal nobody records keeps the lane reading available.

    The route answers 502 itself — no failover on this path — but a host that
    does not answer costs every request the whole timeout, so the count has to
    reach the same ladder the chat proxy feeds.
    """
    from llm_rosetta_gateway.quota.state import QUOTA_STATE

    QUOTA_STATE.clear()
    # A port nothing listens on: the transport fails at connect, fast.
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    closed_port = probe.getsockname()[1]
    probe.close()

    async with _serve(_config(f"http://127.0.0.1:{closed_port}")) as app:
        status, _, _ = await app.post("/v1/messages/count_tokens", _COUNT_BODY)

    assert status == 502
    # The lane key is the one ``attempted_lane`` builds: the candidate names
    # an upstream alias, so the *requested* model keys the lane, as in chat.
    assert QUOTA_STATE.rate_limits.upstream_sunk("Up", "claude-alias")
    QUOTA_STATE.clear()


@pytest.mark.asyncio
async def test_a_served_count_clears_its_lane(served: Served) -> None:
    """The other half of the lane record: an answer clears it.

    A lane sunk by an earlier refusal must not stay sunk once the upstream
    answers, or one transient failure would outlive the host's recovery.
    """
    from types import SimpleNamespace

    from llm_rosetta_gateway.quota.service import note_lane_refusal
    from llm_rosetta_gateway.quota.state import QUOTA_STATE

    QUOTA_STATE.clear()
    note_lane_refusal(
        SimpleNamespace(config_name="Up", name="Up"), 502, None, lane="claude-alias"
    )
    assert QUOTA_STATE.rate_limits.upstream_sunk("Up", "claude-alias")

    status, _, _ = await served.post("/v1/messages/count_tokens", _COUNT_BODY)

    assert status == 200
    assert not QUOTA_STATE.rate_limits.upstream_sunk("Up", "claude-alias")
    QUOTA_STATE.clear()


def _acp_config() -> dict[str, Any]:
    """One ACP lane under an alias, for the local-estimate path."""
    return {
        "providers": {
            "Agy": {
                "type": "acp",
                "base_url": "http://agy.local",
                "transport": "acp",
            }
        },
        "models": {"gemini-alias": {"provider": "Agy", "upstream_model": "gemini-pro"}},
        "server": {"open_on_no_keys": True},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["/v1/messages/count_tokens", "/messages/count_tokens"]
)
async def test_an_acp_lane_answers_a_local_estimate(path: str) -> None:
    """ACP has no counting endpoint; the conversation is still countable.

    The answer must be a normal Messages count body, and the header must say
    the number is an estimate — a client that needs an exact count can tell
    the difference.
    """
    body = dict(_COUNT_BODY, model="gemini-alias")

    async with _serve(_acp_config()) as app:
        status, headers, answer = await app.post(path, body)

    assert status == 200
    assert set(answer) == {"input_tokens"}
    assert answer["input_tokens"] > 0
    assert headers["x-rosetta-token-count"] == "estimate"


@pytest.mark.asyncio
async def test_an_acp_estimate_does_not_count_an_image_payload() -> None:
    """A base64 image is a handful of tokens, not one per character."""
    body = {
        "model": "gemini-alias",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "A" * 200_000,
                        },
                    },
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ],
    }

    async with _serve(_acp_config()) as app:
        status, _, answer = await app.post("/v1/messages/count_tokens", body)

    assert status == 200
    assert 0 < answer["input_tokens"] < 1_000


@pytest.mark.asyncio
async def test_the_acp_estimate_row_names_the_lane(tmp_path) -> None:
    """The estimate is answered before ``begin_typed``; its own note is the
    only place the row learns the lane."""
    from llm_rosetta_gateway.observability import PersistenceManager, RequestLog
    from llm_rosetta_gateway.ops import OpsContext

    pm = await PersistenceManager.create(str(tmp_path))
    app = await create_app(GatewayConfig(_acp_config()))
    request_log = RequestLog(persistence=pm)
    wired: Any = app
    wired.ops_ctx = OpsContext(request_log=request_log, persistence=pm)
    wired.request_log = request_log
    wired.persistence = pm
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        served = Served(listener.sockets[0].getsockname()[1])
        status, _, _ = await served.post(
            "/v1/messages/count_tokens", dict(_COUNT_BODY, model="gemini-alias")
        )
        assert status == 200
        rows, _total = await pm.query_log_entries(limit=5)
    finally:
        listener.close()
        await listener.wait_closed()
        await pm.close()

    assert (rows[0]["target_provider_name"], rows[0]["upstream_model"]) == (
        "Agy",
        "gemini-pro",
    )


class _RecordingLane:
    """A process lane that records what the route asks it to do."""

    def __init__(self) -> None:
        self.sent: list[tuple[Any, ...]] = []

    async def send(self, *args: Any, **kwargs: Any) -> Any:
        self.sent.append((args, kwargs))
        raise AssertionError("a count must not run a model turn")


def test_a_messages_process_lane_estimates_instead_of_running_a_turn() -> None:
    """A process lane whose target IS Messages must still not be forwarded.

    ``send`` on a CLI lane runs a whole turn, so forwarding there would relay a
    completion as the count.  The HTTP sibling exists only on an HTTP lane.
    """
    from types import SimpleNamespace

    from llm_rosetta_gateway._vendor.httpserver import Response
    from llm_rosetta_gateway.app import routes_count_tokens

    lane = _RecordingLane()
    app = SimpleNamespace(transport=object(), transports={"acme:pigeon": lane})
    request = SimpleNamespace(app=app)
    provider_info = SimpleNamespace(name="Pigeon", transport_key="acme:pigeon")
    route = SimpleNamespace(
        target_provider="messages",
        provider_name="Pigeon",
        upstream_model="pigeon-model",
    )

    answer = routes_count_tokens._counting_lane(
        request,
        provider_info,
        route,
        "rid",
        ctx=None,
        model="pigeon-model",
        body=dict(_COUNT_BODY),
    )

    assert lane.sent == []
    assert isinstance(answer, Response)
    assert answer.headers["x-rosetta-token-count"] == "estimate"
    assert set(json.loads(answer.body)) == {"input_tokens"}


def test_a_count_carried_in_body_is_serialized() -> None:
    """A capability that fills ``body`` must not answer ``{}``."""
    from llm_rosetta.contracts.transport import UpstreamResponse
    from llm_rosetta_gateway.app import routes_count_tokens

    served = routes_count_tokens._relay(
        UpstreamResponse(200, {"input_tokens": 42}, b""), "rid"
    )

    assert json.loads(served.body) == {"input_tokens": 42}
