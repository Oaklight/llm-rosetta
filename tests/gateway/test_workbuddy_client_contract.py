"""The WorkBuddy custom-model contract against the Chat Completions route (#2240).

Tencent WorkBuddy's desktop client can connect a custom model that speaks the
OpenAI-compatible Chat Completions API.  Its documented integration surface is
narrow and sits entirely on the gateway's inbound Chat Completions route:

* URL normalization: with **Custom Protocol** off it appends
  ``/chat/completions`` to the address (so ``http://host:8765/v1`` becomes
  ``http://host:8765/v1/chat/completions``); with it on the address is used
  verbatim.  The gateway serves only ``/v1/chat/completions`` -- no
  ``/chat/completions`` alias and no trailing-slash tolerance.
* ``Authorization: Bearer <gateway key>`` credentials and ``GET /v1/models``.
* Streaming SSE and non-streaming JSON replies, tool calling, image input,
  and the low-effort reasoning parameter (``reasoning_effort: "low"``).
* OpenAI-shaped error envelopes before the request reaches an upstream
  (401/404/400) and after an upstream or mid-stream failure.

These tests start an isolated mock upstream and the real gateway app on
loopback.  No network, real provider, credential or WorkBuddy client is used;
the WorkBuddy desktop client is Windows/macOS only, so these tests pin the
protocol contract the docs promise rather than the client UI.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.keystore import KeyStore

UPSTREAM_KEY = "upstream-test-key"
PNG_DATA_URL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
    "AAAADUlEQVR42mP8z8BQDwAFgwJ/lK3Q6wAAAABJRU5ErkJggg=="
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


# ---------------------------------------------------------------------------
# Mock upstream
# ---------------------------------------------------------------------------


def _user_text(body: dict[str, Any]) -> str:
    """Concatenate user-message text (a string or content blocks)."""
    parts: list[str] = []
    for message in body.get("messages") or []:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
    return " ".join(parts)


def _chat_chunk(model: str, delta: dict[str, Any], finish: str | None = None) -> str:
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 1763000000,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def _usage_chunk(model: str) -> str:
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 1763000000,
        "model": model,
        "choices": [],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }
    return f"data: {json.dumps(payload)}\n\n"


def _anthropic_event(name: str, payload: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


def _anthropic_stream(model: str) -> list[str]:
    return [
        _anthropic_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_mock",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 9, "output_tokens": 0},
                },
            },
        ),
        _anthropic_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        _anthropic_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hi from anthropic"},
            },
        ),
        _anthropic_event(
            "content_block_stop", {"type": "content_block_stop", "index": 0}
        ),
        _anthropic_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 3},
            },
        ),
        _anthropic_event("message_stop", {"type": "message_stop"}),
    ]


def _text_payload(model: str, content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1763000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }


def _tool_payload(model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1763000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_wb_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city":"Paris"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def _chat_stream_events(body: dict[str, Any], model: str, text: str) -> list[str]:
    if "mid-error" in text:
        return [
            _chat_chunk(model, {"role": "assistant", "content": "partial"}),
            'data: {"error":{"message":"mock stream exploded",'
            '"type":"server_error","code":"stream_error"}}\n\n',
        ]
    if "use tool" in text and body.get("tools"):
        return [
            _chat_chunk(
                model,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_wb_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": ""},
                        }
                    ],
                },
            ),
            _chat_chunk(
                model,
                {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '{"city":"Paris"}'}}
                    ]
                },
            ),
            _chat_chunk(model, {}, "tool_calls"),
            _usage_chunk(model),
            "data: [DONE]\n\n",
        ]
    if "reasoning" in text:
        return [
            _chat_chunk(
                model, {"role": "assistant", "reasoning_content": "thinking low"}
            ),
            _chat_chunk(model, {"content": "answer"}),
            _chat_chunk(model, {}, "stop"),
            _usage_chunk(model),
            "data: [DONE]\n\n",
        ]
    return [
        _chat_chunk(model, {"role": "assistant", "content": "Hello"}),
        _chat_chunk(model, {"content": " WorkBuddy"}),
        _chat_chunk(model, {}, "stop"),
        _usage_chunk(model),
        "data: [DONE]\n\n",
    ]


class _UpstreamServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying the mock that serves the answers."""

    upstream: _MockUpstream


class _MockHandler(BaseHTTPRequestHandler):
    """Scripted Chat Completions and Messages upstream on loopback."""

    protocol_version = "HTTP/1.1"
    server: _UpstreamServer

    def log_message(self, format: str, *args: Any) -> None:
        return None

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def _sse(self, events: list[str]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        for event in events:
            data = event.encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        body = json.loads(raw or b"{}")
        self.server.upstream.requests.append(
            {
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body,
            }
        )
        if self.path == "/v1/messages":
            self._anthropic(body)
        else:
            self._chat(body)

    def _anthropic(self, body: dict[str, Any]) -> None:
        model = body.get("model", "mock-anthropic")
        if body.get("stream"):
            self._sse(_anthropic_stream(model))
            return
        self._json(
            200,
            {
                "id": "msg_mock",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "Hi from anthropic"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 3},
            },
        )

    def _chat(self, body: dict[str, Any]) -> None:
        model = body.get("model", "mock-model")
        text = _user_text(body)
        if "fail-500" in text:
            self._json(
                500,
                {
                    "error": {
                        "message": "mock upstream internal failure",
                        "type": "server_error",
                        "code": "internal_error",
                    }
                },
            )
            return
        if body.get("stream"):
            self._sse(_chat_stream_events(body, model, text))
            return
        if "use tool" in text and body.get("tools"):
            has_result = any(
                message.get("role") == "tool" for message in body.get("messages") or []
            )
            self._json(
                200, _text_payload(model, "22") if has_result else _tool_payload(model)
            )
            return
        self._json(200, _text_payload(model, "Hello from mock upstream"))


class _MockUpstream:
    """Loopback Chat Completions and Messages upstream with scripted replies."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._server = _UpstreamServer(("127.0.0.1", 0), _MockHandler)
        self._server.upstream = self
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def last_body(self) -> dict[str, Any]:
        return self.requests[-1]["body"]

    def last_headers(self) -> dict[str, str]:
        return self.requests[-1]["headers"]


# ---------------------------------------------------------------------------
# Loopback client helpers
# ---------------------------------------------------------------------------


async def _read_payload(reader: asyncio.StreamReader, headers: dict[str, str]) -> bytes:
    if headers.get("transfer-encoding", "").lower() == "chunked":
        chunks: list[bytes] = []
        while True:
            line = await reader.readline()
            if not line:
                break
            size = int(line.strip().split(b";")[0], 16)
            if size == 0:
                break
            chunks.append(await reader.readexactly(size))
            await reader.readexactly(2)
        return b"".join(chunks)
    length = int(headers.get("content-length", "0"))
    return await reader.readexactly(length) if length else await reader.read()


async def _request(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Send one HTTP/1.1 request and decode a chunked or fixed-length reply."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    if raw_body is not None:
        raw = raw_body
    else:
        raw = b"" if body is None else json.dumps(body).encode()
    hdrs = {
        "Host": "127.0.0.1",
        "Connection": "close",
        "Content-Length": str(len(raw)),
    }
    if raw:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    head = (
        f"{method} {path} HTTP/1.1\r\n"
        + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())
        + "\r\n"
    )
    writer.write(head.encode() + raw)
    await writer.drain()
    status_line = await reader.readline()
    status = int(status_line.decode().split(" ")[1])
    resp_headers: dict[str, str] = {}
    while True:
        line = await reader.readline()
        if line in (b"\r\n", b"\n", b""):
            break
        key, _, value = line.decode().partition(":")
        resp_headers[key.strip().lower()] = value.strip()
    payload = await _read_payload(reader, resp_headers)
    writer.close()
    return status, resp_headers, payload


def _sse_payload(payload: bytes) -> dict[str, Any]:
    """Parse an OpenAI-style ``data: ...`` stream into events and terminator."""
    events: list[Any] = []
    errors: list[Any] = []
    done = False
    data_lines: list[str] = []
    for line in payload.decode("utf-8", "replace").splitlines() + [""]:
        if line == "":
            if data_lines:
                data = "\n".join(data_lines)
                if data.strip() == "[DONE]":
                    done = True
                else:
                    parsed = json.loads(data)
                    events.append(parsed)
                    if isinstance(parsed, dict) and "error" in parsed:
                        errors.append(parsed["error"])
                data_lines = []
            continue
        if line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    return {"events": events, "errors": errors, "done": done}


def _stream_text(events: list[Any]) -> str:
    return "".join(
        str((choice.get("delta") or {}).get("content") or "")
        for event in events
        if isinstance(event, dict)
        for choice in event.get("choices") or []
    )


def _workbuddy_endpoint(address: str, custom_protocol: bool) -> str:
    """The documented WorkBuddy address normalization (Custom Protocol flag)."""
    if custom_protocol:
        return address
    trimmed = address.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return trimmed + "/chat/completions"


def _path_of(url: str) -> str:
    after_scheme = url.split("://", 1)[-1]
    slash = after_scheme.find("/")
    return after_scheme[slash:] if slash >= 0 else "/"


# ---------------------------------------------------------------------------
# Served gateway fixture
# ---------------------------------------------------------------------------


@dataclass
class Served:
    port: int
    key: str
    upstream: _MockUpstream

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"}

    async def post(
        self,
        body: dict[str, Any],
        headers: dict[str, str] | None = None,
        path: str = "/v1/chat/completions",
    ) -> tuple[int, dict[str, str], bytes]:
        return await _request(
            self.port, "POST", path, body, self.auth if headers is None else headers
        )


@pytest.fixture()
def upstream() -> Iterator[_MockUpstream]:
    server = _MockUpstream()
    server.start()
    try:
        yield server
    finally:
        server.stop()


async def _serve(tmp_path: Any, upstream: _MockUpstream) -> AsyncIterator[Served]:
    keys_db = tmp_path / "keys.db"
    store = await KeyStore.create(keys_db)
    _, raw_key = await store.create_key("workbuddy-validation")
    await store.close()
    config = GatewayConfig(
        {
            "providers": {
                "mock-chat": {
                    "type": "chat_completions",
                    "base_url": upstream.base + "/v1",
                    "api_key": UPSTREAM_KEY,
                },
                "mock-anthropic": {
                    "type": "messages",
                    "base_url": upstream.base,
                    "api_key": UPSTREAM_KEY,
                },
            },
            "models": {
                "wb-same": {"providers": [{"name": "mock-chat", "model": "wb-same"}]},
                "wb-cross": {
                    "providers": [{"name": "mock-anthropic", "model": "wb-cross"}]
                },
            },
            "server": {
                "data_dir": str(tmp_path / "data"),
                "api_keys_db": str(keys_db),
            },
        }
    )
    app = await create_app(config)
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    port = listener.sockets[0].getsockname()[1]
    try:
        yield Served(port, raw_key, upstream)
    finally:
        listener.close()
        await listener.wait_closed()


@pytest.fixture()
async def gateway(tmp_path: Any, upstream: _MockUpstream) -> AsyncIterator[Served]:
    async for served in _serve(tmp_path, upstream):
        yield served


_SIMPLE = {"model": "wb-same", "messages": [{"role": "user", "content": "Hello"}]}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_workbuddy_address_normalization_and_route_strictness(
    gateway: Served,
) -> None:
    cases = [
        ("/v1", False, 200),
        ("/v1/chat/completions", False, 200),
        ("/v1/chat/completions", True, 200),
        ("", False, 404),
        ("/v1", True, 404),
    ]
    for suffix, custom_protocol, expected in cases:
        endpoint = _workbuddy_endpoint(gateway.base_url + suffix, custom_protocol)
        status, _, payload = await gateway.post(_SIMPLE, path=_path_of(endpoint))
        assert status == expected, (suffix, custom_protocol, payload)
        if expected == 404:
            assert "Not Found" in payload.decode()

    for path in ("/v1//chat/completions", "/v1/chat/completions/", "/chat/completions"):
        status, _, _ = await gateway.post(_SIMPLE, path=path)
        assert status == 404, path


async def test_bearer_auth_models_listing_and_upstream_credentials(
    gateway: Served,
) -> None:
    status, _, payload = await _request(
        gateway.port, "GET", "/v1/models", headers=gateway.auth
    )
    assert status == 200
    listing = json.loads(payload)
    assert listing["object"] == "list"
    assert {entry["id"] for entry in listing["data"]} == {"wb-same", "wb-cross"}

    for headers in ({}, {"Authorization": "Bearer wrong"}, {"x-api-key": gateway.key}):
        status, _, payload = await _request(
            gateway.port, "GET", "/v1/models", headers=headers
        )
        assert status == 401
        assert json.loads(payload)["error"]["type"] == "invalid_request_error"
        status, _, payload = await gateway.post(_SIMPLE, headers=headers)
        assert status == 401
        assert json.loads(payload)["error"]["code"] == "invalid_api_key"

    assert (await gateway.post(_SIMPLE))[0] == 200
    assert gateway.upstream.last_headers()["authorization"] == f"Bearer {UPSTREAM_KEY}"
    cross = {"model": "wb-cross", "messages": [{"role": "user", "content": "hi"}]}
    assert (await gateway.post(cross))[0] == 200
    assert gateway.upstream.last_headers()["x-api-key"] == UPSTREAM_KEY
    assert gateway.upstream.last_body()["model"] == "wb-cross"


async def test_non_streaming_and_streaming_same_format(gateway: Served) -> None:
    status, headers, payload = await gateway.post(_SIMPLE)
    assert status == 200
    assert "application/json" in headers["content-type"]
    reply = json.loads(payload)
    assert reply["object"] == "chat.completion"
    assert reply["choices"][0]["message"]["content"] == "Hello from mock upstream"

    for extra in ({"stream_options": {"include_usage": True}}, {}):
        status, headers, payload = await gateway.post(
            {**_SIMPLE, "stream": True, **extra}
        )
        assert status == 200
        assert "text/event-stream" in headers["content-type"]
        stream = _sse_payload(payload)
        assert stream["done"] and not stream["errors"]
        assert _stream_text(stream["events"]) == "Hello WorkBuddy"
        # The gateway always forces usage upstream and returns the final
        # usage chunk, even when the client did not ask for it.
        assert gateway.upstream.last_body()["stream_options"] == {"include_usage": True}
        assert any(
            isinstance(event, dict) and event.get("usage") for event in stream["events"]
        )


async def test_streaming_cross_format_and_low_effort_reasoning(
    gateway: Served,
) -> None:
    cross = {
        "model": "wb-cross",
        "messages": [{"role": "user", "content": "Hello cross"}],
        "stream": True,
    }
    status, headers, payload = await gateway.post(cross)
    assert status == 200
    assert "text/event-stream" in headers["content-type"]
    stream = _sse_payload(payload)
    assert stream["done"] and not stream["errors"]
    assert _stream_text(stream["events"]) == "Hi from anthropic"
    assert gateway.upstream.requests[-1]["path"] == "/v1/messages"

    body = {
        "model": "wb-same",
        "messages": [{"role": "user", "content": "show reasoning"}],
        "reasoning_effort": "low",
        "stream": True,
    }
    status, _, payload = await gateway.post(body)
    assert status == 200
    stream = _sse_payload(payload)
    assert stream["done"]
    assert _stream_text(stream["events"]) == "answer"
    reasoning = "".join(
        str((choice.get("delta") or {}).get("reasoning_content") or "")
        for event in stream["events"]
        if isinstance(event, dict)
        for choice in event.get("choices") or []
    )
    assert reasoning == "thinking low"
    assert gateway.upstream.last_body()["reasoning_effort"] == "low"

    cross_effort = {
        "model": "wb-cross",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low",
    }
    assert (await gateway.post(cross_effort))[0] == 200
    upstream_body = gateway.upstream.last_body()
    assert upstream_body["output_config"] == {"effort": "low"}
    assert upstream_body["thinking"] == {"type": "adaptive"}


async def test_tool_calling_non_streaming_streaming_and_followup(
    gateway: Served,
) -> None:
    body = {
        "model": "wb-same",
        "messages": [{"role": "user", "content": "use tool to get weather"}],
        "tools": TOOLS,
    }
    status, _, payload = await gateway.post(body)
    assert status == 200
    reply = json.loads(payload)
    assert reply["choices"][0]["finish_reason"] == "tool_calls"
    call = reply["choices"][0]["message"]["tool_calls"][0]
    assert call["id"] == "call_wb_1"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert len(gateway.upstream.last_body()["tools"]) == 1

    follow = {
        "model": "wb-same",
        "messages": [
            {"role": "user", "content": "use tool to get weather"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": '{"temp_c": 22}'},
        ],
        "tools": TOOLS,
    }
    status, _, payload = await gateway.post(follow)
    assert status == 200
    assert json.loads(payload)["choices"][0]["message"]["content"] == "22"
    sent = gateway.upstream.last_body()["messages"][-1]
    assert sent["role"] == "tool" and sent["tool_call_id"] == "call_wb_1"

    status, _, payload = await gateway.post({**body, "stream": True})
    assert status == 200
    stream = _sse_payload(payload)
    assert stream["done"] and not stream["errors"]
    assembled: dict[int, dict[str, str]] = {}
    finish: str | None = None
    for event in stream["events"]:
        for choice in event.get("choices") or []:
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            for delta in (choice.get("delta") or {}).get("tool_calls") or []:
                current = assembled.setdefault(
                    delta.get("index", 0), {"id": "", "name": "", "arguments": ""}
                )
                current["id"] += delta.get("id") or ""
                function = delta.get("function") or {}
                current["name"] += function.get("name") or ""
                current["arguments"] += function.get("arguments") or ""
    assert finish == "tool_calls"
    assert assembled[0]["id"] == "call_wb_1"
    assert assembled[0]["name"] == "get_weather"
    assert json.loads(assembled[0]["arguments"]) == {"city": "Paris"}


async def test_image_input_and_full_request_convert_cross_format(
    gateway: Served,
) -> None:
    body = {
        "model": "wb-cross",
        "messages": [
            {"role": "system", "content": "You are an office assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this screenshot."},
                    {"type": "image_url", "image_url": {"url": PNG_DATA_URL}},
                ],
            },
        ],
        "tools": TOOLS,
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "max_tokens": 1024,
        "temperature": 0.7,
        "top_p": 0.95,
        "reasoning_effort": "low",
        "stream": True,
    }
    status, _, payload = await gateway.post(body)
    assert status == 200
    assert _sse_payload(payload)["done"]
    upstream_body = gateway.upstream.last_body()
    system = upstream_body["system"]
    assert system[0]["type"] == "text"
    assert system[0]["text"] == "You are an office assistant."
    assert upstream_body["max_tokens"] == 1024
    assert upstream_body["temperature"] == 0.7
    assert upstream_body["top_p"] == 0.95
    assert upstream_body["output_config"] == {"effort": "low"}
    assert upstream_body["thinking"] == {"type": "adaptive"}
    assert upstream_body["tools"][0]["name"] == "get_weather"
    assert "input_schema" in upstream_body["tools"][0]
    content = upstream_body["messages"][0]["content"]
    image = [block for block in content if block.get("type") == "image"]
    assert len(image) == 1
    assert image[0]["source"]["type"] == "base64"
    assert image[0]["source"]["media_type"] == "image/png"


async def test_error_envelopes_before_and_after_the_upstream(
    gateway: Served,
) -> None:
    status, _, payload = await gateway.post(
        {"model": "missing", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert status == 404
    assert json.loads(payload)["error"]["code"] == "model_not_found"

    status, _, payload = await _request(
        gateway.port,
        "POST",
        "/v1/chat/completions",
        headers=gateway.auth,
        raw_body=b"{not-json",
    )
    assert status == 400
    assert json.loads(payload)["error"]["type"] == "invalid_request_error"

    failed = {
        "model": "wb-same",
        "messages": [{"role": "user", "content": "fail-500"}],
    }
    status, headers, payload = await gateway.post(failed)
    assert status == 500 and "application/json" in headers["content-type"]
    assert json.loads(payload)["error"]["code"] == "internal_error"

    status, headers, payload = await gateway.post({**failed, "stream": True})
    assert status == 500 and "application/json" in headers["content-type"]
    assert json.loads(payload)["error"]["message"] == ("mock upstream internal failure")

    mid_error = {
        "model": "wb-same",
        "messages": [{"role": "user", "content": "mid-error"}],
        "stream": True,
    }
    status, headers, payload = await gateway.post(mid_error)
    assert status == 200 and "text/event-stream" in headers["content-type"]
    stream = _sse_payload(payload)
    assert _stream_text(stream["events"]) == "partial"
    assert stream["errors"] == [
        {
            "message": "Upstream stream ended before completion: mock stream exploded",
            "type": "stream_error",
            "code": "stream_error",
        }
    ]
    assert stream["done"] is True
