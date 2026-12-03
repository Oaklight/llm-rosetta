"""Shared harness for the same-dialect batch relay tests (#1509 B3).

A recording fake upstream that speaks all three vendor batch dialects at once,
the config builders for each surface, and an in-process client that speaks
raw HTTP to the app's own connection handler.  Kept out of the two test
modules so the wire-level tests and the SDK-driven tests share one upstream
rather than growing two that can drift apart.

The answering table is split by vendor: one flat function per surface, each
returning whether it took the request, keeps every branch list short and the
precedence between overlapping paths ("/v1/files/<id>" against
"/v1/files/<id>/content") explicit in the order they are tried.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig

JSONL = b'{"custom_id": "a", "response": {"status_code": 200}}\n'


class Recorded:
    """One request the fake upstream saw.

    ``body`` is the request's bytes when the upstream retains them.  A
    ``retain_body=False`` upstream reads them in bounded chunks instead and
    records only the length and digest, so an upload's memory acceptance
    test measures the gateway rather than this fake.
    """

    def __init__(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        body: bytes,
        *,
        length: int | None = None,
        sha256: str | None = None,
    ):
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body
        self.body_length = len(body) if length is None else length
        self.body_sha256 = sha256 or hashlib.sha256(body).hexdigest()

    @property
    def parsed_path(self) -> str:
        return urlparse(self.path).path

    @property
    def query(self) -> str:
        return urlparse(self.path).query


class _Net:
    """The fake handler's send helpers, handed to the answering functions."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def json(self, status: int, payload: dict[str, Any]) -> None:
        self._handler.send_json(status, payload)

    def raw(self, status: int, body: bytes, content_type: str) -> None:
        self._handler.send_raw(status, body, content_type)


def _answer_openai(net: _Net, method: str, path: str) -> bool:
    if method == "POST" and path == "/v1/files":
        net.json(200, {"id": "file-1", "object": "file", "purpose": "batch"})
    elif method == "GET" and path == "/v1/files":
        net.json(200, {"object": "list", "data": []})
    elif (
        method == "GET" and path.startswith("/v1/files/") and path.endswith("/content")
    ):
        net.raw(200, JSONL, "application/jsonl")
    elif method == "GET" and path == "/v1/files/file-1":
        net.json(200, {"id": "file-1", "object": "file", "purpose": "batch"})
    elif method == "DELETE" and path == "/v1/files/file-1":
        net.json(200, {"id": "file-1", "deleted": True})
    elif method == "POST" and path == "/v1/batches":
        net.json(200, _BATCH_VALIDATING)
    elif method == "GET" and path == "/v1/batches":
        net.json(200, {"object": "list", "data": [_BATCH_COMPLETED]})
    elif method == "GET" and path == "/v1/batches/batch-1":
        net.json(200, {**_BATCH_COMPLETED, "output_file_id": "file-out"})
    elif method == "POST" and path == "/v1/batches/batch-1/cancel":
        net.json(200, {"id": "batch-1", "object": "batch", "status": "cancelling"})
    else:
        return False
    return True


def _answer_anthropic(net: _Net, method: str, path: str) -> bool:
    if method == "POST" and path == "/v1/messages/batches":
        net.json(200, {**_MSGBATCH, "processing_status": "in_progress"})
    elif method == "GET" and path == "/v1/messages/batches":
        net.json(
            200,
            {"data": [{**_MSGBATCH, "processing_status": "ended"}], "has_more": False},
        )
    elif method == "GET" and path == "/v1/messages/batches/msgbatch_1":
        net.json(
            200,
            {
                **_MSGBATCH,
                "processing_status": "ended",
                "results_url": "/v1/messages/batches/msgbatch_1/results",
            },
        )
    elif method == "POST" and path == "/v1/messages/batches/msgbatch_1/cancel":
        net.json(200, {**_MSGBATCH, "processing_status": "canceling"})
    elif method == "GET" and path == "/v1/messages/batches/msgbatch_1/results":
        net.raw(200, JSONL, "application/x-jsonl")
    else:
        return False
    return True


def _answer_gemini(net: _Net, method: str, path: str) -> bool:
    if method == "POST" and path.startswith("/v1beta/models/"):
        net.json(
            200, {"name": "batches/op-1", "metadata": {"state": "JOB_STATE_PENDING"}}
        )
    elif method == "GET" and path == "/v1beta/batches/op-1":
        net.json(
            200,
            {
                "name": "batches/op-1",
                "metadata": {"state": "JOB_STATE_SUCCEEDED"},
                "done": True,
            },
        )
    elif method == "POST" and path == "/v1beta/batches/op-1:cancel":
        net.json(
            200,
            {"name": "batches/op-1", "metadata": {"state": "JOB_STATE_CANCELLED"}},
        )
    elif method == "GET" and path == "/v1beta/batches":
        net.json(
            200,
            {
                "operations": [
                    {
                        "name": "batches/op-1",
                        "metadata": {"state": "JOB_STATE_SUCCEEDED"},
                        "done": True,
                    }
                ]
            },
        )
    else:
        return False
    return True


_BATCH_VALIDATING = {
    "id": "batch-1",
    "object": "batch",
    "endpoint": "/v1/chat/completions",
    "input_file_id": "file-1",
    "status": "validating",
}
_BATCH_COMPLETED = {"id": "batch-1", "object": "batch", "status": "completed"}
_MSGBATCH = {"id": "msgbatch_1", "type": "message_batch"}


class FakeUpstream:
    """A recording upstream that speaks all three batch dialects at once.

    *override* (``(fake, net, method, path) -> bool``) is tried before the
    built-in table, so a test can answer one route in its own dialect's shape
    (a real result body, say) without changing what the other tests see.
    """

    def __init__(self, override: Any = None, *, retain_body: bool = True) -> None:
        self.requests: list[Recorded] = []
        self._override = override
        self.retain_body = retain_body

    def answer(self, net: _Net, method: str, path: str) -> None:
        if self._override is not None and self._override(self, net, method, path):
            return
        for surface in (_answer_openai, _answer_anthropic, _answer_gemini):
            if surface(net, method, path):
                return
        net.json(404, {"error": {"message": f"no fake route for {path}"}})

    def handler(self) -> type[BaseHTTPRequestHandler]:
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def send_raw(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_json(self, status: int, payload: dict[str, Any]) -> None:
                self.send_raw(status, json.dumps(payload).encode(), "application/json")

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", 0))
                if not upstream.retain_body:
                    digest = self._drain_body(length)
                    upstream.requests.append(
                        Recorded(
                            method,
                            self.path,
                            dict(self.headers.items()),
                            b"",
                            length=length,
                            sha256=digest,
                        )
                    )
                else:
                    body = self.rfile.read(length) if length else b""
                    upstream.requests.append(
                        Recorded(method, self.path, dict(self.headers.items()), body)
                    )
                upstream.answer(_Net(self), method, urlparse(self.path).path)

            def _drain_body(self, length: int) -> str:
                """Consume a request body in bounded chunks, keeping a digest."""
                hasher = hashlib.sha256()
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    hasher.update(chunk)
                    remaining -= len(chunk)
                return hasher.hexdigest()

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

        return Handler


@contextmanager
def start_batch_upstream(
    override: Any = None, *, retain_body: bool = True
) -> Iterator[tuple[FakeUpstream, str]]:
    """Start the fake upstream on a free loopback port, for one test."""
    fake = FakeUpstream(override=override, retain_body=retain_body)
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield fake, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def dechunk(data: bytes) -> bytes:
    """Decode one ``Transfer-Encoding: chunked`` body."""
    out = bytearray()
    position = 0
    while True:
        end = data.find(b"\r\n", position)
        if end < 0:
            break
        size = int(data[position:end].split(b";")[0].strip(), 16)
        if size == 0:
            break
        start = end + 2
        out += data[start : start + size]
        position = start + size + 2
    return bytes(out)


class Served:
    """The gateway app, reachable over a real loopback socket."""

    def __init__(self, port: int) -> None:
        self.port = port

    async def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        lines = [f"{method} {path} HTTP/1.1", "Host: t", "Connection: close"]
        for key, value in (headers or {}).items():
            lines.append(f"{key}: {value}")
        if content_type is not None:
            lines.append(f"Content-Type: {content_type}")
        lines.append(f"Content-Length: {len(body or b'')}")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write(head + (body or b""))
        await writer.drain()
        writer.write_eof()
        data = await reader.read()
        writer.close()
        raw_head, _, payload = data.partition(b"\r\n\r\n")
        status_line, *header_lines = raw_head.decode().split("\r\n")
        response_headers = {
            key.strip().lower(): value.strip()
            for key, _, value in (line.partition(":") for line in header_lines)
        }
        if response_headers.get("transfer-encoding", "").lower() == "chunked":
            payload = dechunk(payload)
        return int(status_line.split()[1]), response_headers, payload

    async def json_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[int, dict[str, str], Any]:
        body = None if payload is None else json.dumps(payload).encode()
        status, headers, raw = await self.request(
            method, path, body=body, content_type="application/json", **kwargs
        )
        return status, headers, json.loads(raw or b"null")


@asynccontextmanager
async def serve(raw_config: dict[str, Any]) -> AsyncIterator[Served]:
    """Build the gateway from *raw_config* and serve it in-process."""
    app = await create_app(GatewayConfig(raw_config))
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        yield Served(listener.sockets[0].getsockname()[1])
    finally:
        listener.close()
        await listener.wait_closed()


def openai_provider(
    url: str, name: str = "OA", fmt: str = "openai--chat_completions"
) -> dict[str, Any]:
    return {"type": fmt, "base_url": f"{url}/v1", "api_key": f"{name}-key"}


def anthropic_provider(url: str, name: str = "AN") -> dict[str, Any]:
    return {"type": "anthropic--messages", "base_url": url, "api_key": f"{name}-key"}


def google_provider(url: str, name: str = "G") -> dict[str, Any]:
    return {
        "type": "google--google_generate",
        "base_url": url,
        "api_key": f"{name}-key",
    }


def raw_config(
    *providers: tuple[str, dict[str, Any]], models: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A gateway document with *providers* open to unauthenticated clients."""
    return {
        "providers": dict(providers),
        "models": models or {},
        "server": {"open_on_no_keys": True},
    }


def gateway_config(
    *providers: tuple[str, dict[str, Any]], models: dict[str, Any] | None = None
) -> GatewayConfig:
    return GatewayConfig(raw_config(*providers, models=models))
