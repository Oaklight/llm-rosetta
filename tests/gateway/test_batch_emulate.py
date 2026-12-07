"""Emulated batch end to end (#1509 B5).

A provider whose shim declares ``batch: {dialect: emulated}`` has no bulk
endpoint, so the gateway runs the client's items itself through the ordinary
chat pipeline.  The fake upstream here is a *chat* server: every item arrives
as one ``/v1/chat/completions`` call, which is the whole point of emulation.

What is asserted is the client's view — the ids, the state words, and one
result line per item — plus the two rules the job table carries: a restart
resumes without re-running a terminal item, and a terminal item is never run
twice.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import pytest

from llm_rosetta.api import register_shim, unregister_shim
from llm_rosetta.contracts.shim import BatchDeclaration, ProviderShim

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.app.batch_cross_routes import file_store, result_file_id
from llm_rosetta_gateway.batch.items import BatchEmulatedItemStore
from llm_rosetta_gateway.config import GatewayConfig

from .batch_harness import Served

SHIM_NAME = "emulated--chat_completions"
GOOGLE_SHIM = "emulated--google_generate"


def _chat_body(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1796000000,
        "model": "gpt-x",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


class ChatUpstream:
    """A chat-only fake: answers ``/v1/chat/completions``, records every call.

    *plan* is a list of answers consumed per call, in order; a call beyond the
    plan is answered ``200`` with the prompt echoed.  An answer is either an
    int status (an error body) or a text to put in the completion.
    """

    def __init__(self, plan: list[Any] | None = None, delay: float = 0.0) -> None:
        self.plan = list(plan or [])
        self.requests: list[dict[str, Any]] = []
        self.delay = delay
        self._lock = threading.Lock()

    def answer(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.requests.append(payload)
            entry = self.plan.pop(0) if self.plan else None
        if isinstance(entry, int):
            return entry, {"error": {"message": f"status {entry}", "code": entry}}
        text = entry if isinstance(entry, str) else "ok"
        return 200, _chat_body(text)

    def handler(self) -> type[BaseHTTPRequestHandler]:
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length else b""
                path = urlparse(self.path).path
                if path.endswith(":generateContent"):
                    upstream.requests.append({"gemini": path})
                    if upstream.delay:
                        time.sleep(upstream.delay)
                    self._send(
                        200,
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "role": "model",
                                        "parts": [{"text": "ok"}],
                                    },
                                    "finishReason": "STOP",
                                }
                            ],
                            "usageMetadata": {
                                "promptTokenCount": 1,
                                "candidatesTokenCount": 1,
                                "totalTokenCount": 2,
                            },
                        },
                    )
                    return
                if path.rstrip("/") != "/v1/chat/completions":
                    self._send(404, {"error": {"message": f"no route {path}"}})
                    return
                try:
                    payload = json.loads(raw or b"{}")
                except ValueError:
                    payload = {}
                status, body = upstream.answer(payload)
                self._send(status, body)

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler


@contextmanager
def start_chat_upstream(
    plan: list[Any] | None = None, delay: float = 0.0
) -> Iterator[tuple[ChatUpstream, str]]:
    fake = ChatUpstream(plan=plan, delay=delay)
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield fake, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture()
def emulated_shim() -> Iterator[str]:
    """A chat shim that opts into emulation, registered for one test."""
    for name, fmt in (
        (SHIM_NAME, "chat_completions"),
        (GOOGLE_SHIM, "google_generate"),
    ):
        register_shim(
            ProviderShim(
                name=name,
                model_type="llm",
                format=fmt,
                batch=BatchDeclaration(dialect="emulated"),
            )
        )
    try:
        yield SHIM_NAME
    finally:
        for name in (SHIM_NAME, GOOGLE_SHIM):
            unregister_shim(name)


def config_for(
    url: str,
    tmp_path: Any,
    models: dict[str, Any] | None = None,
    batch: dict[str, Any] | None = None,
    **limits: Any,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "providers": {
            "EM": {
                "type": "chat_completions",
                "shim": SHIM_NAME,
                "base_url": f"{url}/v1",
                "api_key": "k",
            }
        },
        "models": models or {"gpt-x": {"provider": "EM"}},
        "server": {"open_on_no_keys": True, "data_dir": str(tmp_path)},
    }
    if limits:
        config["emulated_batch"] = limits
    if batch is not None:
        config["batch"] = batch
    return config


@asynccontextmanager
async def serve(config: dict[str, Any]) -> AsyncIterator[tuple[Served, Any]]:
    """Build the app, start its job lanes, and serve it in-process."""
    app = await create_app(GatewayConfig(config))
    jobs = getattr(app, "jobs")
    await jobs.start()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        yield Served(listener.sockets[0].getsockname()[1]), app
    finally:
        await jobs.stop()
        listener.close()
        await listener.wait_closed()


async def upload(served: Served, lines: bytes) -> str:
    from llm_rosetta_gateway.batch.multipart import encode_multipart

    body, content_type = encode_multipart(
        {"purpose": "batch"},
        file_field="file",
        filename="input.jsonl",
        file_bytes=lines,
        boundary="BOUNDARY",
    )
    status, _, raw = await served.request(
        "POST", "/v1/files", body=body, content_type=content_type
    )
    assert status == 200
    return json.loads(raw)["id"]


def jsonl(*texts: str) -> bytes:
    lines = [
        json.dumps(
            {
                "custom_id": chr(ord("a") + index),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gpt-x",
                    "messages": [{"role": "user", "content": text}],
                },
            }
        )
        for index, text in enumerate(texts)
    ]
    return ("\n".join(lines) + "\n").encode()


async def create_batch(served: Served, file_id: str) -> dict[str, Any]:
    status, _, created = await served.json_request(
        "POST",
        "/v1/batches",
        {
            "input_file_id": file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
    )
    assert status == 200, created
    return created


async def wait_terminal(
    served: Served, client_id: str, *, timeout: float = 15.0
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        status, _, body = await served.json_request("GET", f"/v1/batches/{client_id}")
        assert status == 200
        if body["status"] in (
            "completed",
            "failed",
            "expired",
            "cancelled",
            "partially_completed",
        ):
            return body
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"batch did not finish: {body}")
        await asyncio.sleep(0.05)


class TestEmulatedBatch:
    async def test_create_poll_and_results(self, emulated_shim, tmp_path) -> None:
        with start_chat_upstream(plan=["one", "two"]) as (fake, url):
            async with serve(config_for(url, tmp_path)) as (served, _app):
                file_id = await upload(served, jsonl("first", "second"))
                created = await create_batch(served, file_id)
                assert created["id"].startswith("bcl_")
                # The billing fact travels with the body.
                assert created["metadata"]["mode"] == "emulated"

                finished = await wait_terminal(served, created["id"])
                assert finished["status"] == "completed"
                assert finished["request_counts"] == {
                    "total": 2,
                    "completed": 2,
                    "failed": 0,
                }

                status, _, output = await served.request(
                    "GET", f"/v1/files/{finished['output_file_id']}/content"
                )
                assert status == 200
                lines = [json.loads(line) for line in output.splitlines()]
                assert [line["custom_id"] for line in lines] == ["a", "b"]
                assert (
                    lines[0]["response"]["body"]["choices"][0]["message"]["content"]
                    == "one"
                )
                status, _, errors = await served.request(
                    "GET", f"/v1/files/{finished['error_file_id']}/content"
                )
                assert status == 200
                assert errors.strip() == b""
                # Two items, two ordinary chat calls: no Files/Batches API.
                assert len(fake.requests) == 2
                assert fake.requests[0]["messages"][0]["content"] == "first"

    async def test_a_throttled_item_is_retried_and_one_line_survives(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream(plan=[429, "ok", 400]) as (fake, url):
            async with serve(config_for(url, tmp_path)) as (served, _app):
                file_id = await upload(served, jsonl("first", "second"))
                created = await create_batch(served, file_id)
                finished = await wait_terminal(served, created["id"])
                assert finished["request_counts"]["completed"] == 1
                assert finished["request_counts"]["failed"] == 1
                # 429 was retried (two calls for item a); 400 was not.
                assert len(fake.requests) == 3
                status, _, output = await served.request(
                    "GET", f"/v1/files/{finished['output_file_id']}/content"
                )
                assert [json.loads(_)["custom_id"] for _ in output.splitlines()] == [
                    "a"
                ]
                status, _, errors = await served.request(
                    "GET", f"/v1/files/{finished['error_file_id']}/content"
                )
                [line] = [json.loads(_) for _ in errors.splitlines()]
                assert line["custom_id"] == "b"
                assert line["error"]["code"] == "400"

    async def test_a_duplicate_create_runs_the_items_once(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream(plan=["one"]) as (fake, url):
            async with serve(config_for(url, tmp_path)) as (served, _app):
                file_id = await upload(served, jsonl("first"))
                first = await create_batch(served, file_id)
                again = await create_batch(served, file_id)
                assert again["id"] == first["id"]
                await wait_terminal(served, first["id"])
                assert len(fake.requests) == 1

    async def test_a_restart_resumes_from_the_item_rows(
        self, emulated_shim, tmp_path
    ) -> None:
        """Items are written before the job; a fresh app's lanes finish them."""
        with start_chat_upstream(plan=["one", "two"]) as (fake, url):
            config = config_for(url, tmp_path)
            async with serve(config) as (served, app):
                file_id = await upload(served, jsonl("first", "second"))
                created = await create_batch(served, file_id)
                # Stop the lanes before the first item lands, the way a crash
                # does; the rows stay.
                jobs = getattr(app, "jobs")
                await jobs.stop()
            async with serve(config) as (served, _app):
                finished = await wait_terminal(served, created["id"])
                assert finished["status"] == "completed"
                assert finished["request_counts"]["completed"] == 2
                assert len(fake.requests) == 2

    async def test_a_running_item_is_resumed_and_a_terminal_one_is_not(
        self, emulated_shim, tmp_path
    ) -> None:
        """The one at-least-once window is the unrecorded answer; terminal stops."""
        import sqlite3

        with start_chat_upstream(plan=["one", "two"]) as (fake, url):
            config = config_for(url, tmp_path)
            async with serve(config) as (served, app):
                file_id = await upload(served, jsonl("first", "second"))
                created = await create_batch(served, file_id)
                jobs = getattr(app, "jobs")
                await jobs.stop()
            with sqlite3.connect(tmp_path / "gateway.db") as conn:
                conn.execute(
                    "UPDATE batch_emulated_items SET state = 'succeeded', "
                    "response = ? WHERE client_batch_id = ? AND item_index = 0",
                    (json.dumps(_chat_body("kept")), created["id"]),
                )
                conn.execute(
                    "UPDATE batch_emulated_items SET state = 'running' "
                    "WHERE client_batch_id = ? AND item_index = 1",
                    (created["id"],),
                )
            async with serve(config) as (served, _app):
                finished = await wait_terminal(served, created["id"])
                assert finished["status"] == "completed"
                # Only the item that was mid-flight ran again.
                assert len(fake.requests) == 1
                status, _, output = await served.request(
                    "GET", f"/v1/files/{finished['output_file_id']}/content"
                )
                lines_out = [json.loads(line) for line in output.splitlines()]
                assert [line["custom_id"] for line in lines_out] == ["a", "b"]
                # The terminal item keeps the answer recorded before the
                # restart; the mid-flight one ran again.
                assert (
                    lines_out[0]["response"]["body"]["choices"][0]["message"]["content"]
                    == "kept"
                )

    async def test_cancel_marks_the_remaining_items_canceled(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream(plan=["one", "two"]) as (fake, url):
            config = config_for(url, tmp_path)
            async with serve(config) as (served, app):
                file_id = await upload(served, jsonl("first", "second"))
                created = await create_batch(served, file_id)
                # Cancel before the lanes pick the job up: it is dropped
                # outright and no item runs.
                jobs = getattr(app, "jobs")
                await jobs.stop()
                status, _, cancelled = await served.json_request(
                    "POST", f"/v1/batches/{created['id']}/cancel"
                )
                assert status == 200
                assert cancelled["status"] == "cancelled"
                assert fake.requests == []
                status, _, results = await served.request(
                    "GET", f"/v1/files/{cancelled['error_file_id']}/content"
                )
                codes = [json.loads(_)["error"]["code"] for _ in results.splitlines()]
                assert codes == ["batch_cancelled", "batch_cancelled"]

    async def test_the_caps_refuse_before_anything_runs(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream() as (fake, url):
            config = config_for(url, tmp_path, max_items=1)
            async with serve(config) as (served, _app):
                file_id = await upload(served, jsonl("first", "second"))
                status, _, refused = await served.json_request(
                    "POST",
                    "/v1/batches",
                    {
                        "input_file_id": file_id,
                        "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    },
                )
                assert status == 400
                assert "at most 1" in json.dumps(refused)
                assert fake.requests == []

    async def test_an_undeclared_provider_still_answers_unsupported(
        self, tmp_path
    ) -> None:
        with start_chat_upstream() as (_fake, url):
            config = {
                "providers": {
                    "DS": {
                        "type": "deepseek--chat_completions",
                        "base_url": f"{url}/v1",
                        "api_key": "k",
                        # No batch declaration at all: this lane has none.
                    }
                },
                "models": {"gpt-x": {"provider": "DS"}},
                "server": {"open_on_no_keys": True, "data_dir": str(tmp_path)},
            }
            async with serve(config) as (served, _app):
                # No gateway upload: a lane with no batch surface gets no
                # local file either — the relay names it unsupported.
                status, _, refused = await served.json_request(
                    "POST",
                    "/v1/batches",
                    {
                        "input_file_id": "file-upstream",
                        "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    },
                )
                assert status == 400
                assert "batch surface" in json.dumps(refused)


class TestEmulatedResultStorage:
    """The result files are written once, within a ceiling, and expire (#2000)."""

    async def test_a_terminal_poll_writes_the_results_once(
        self, emulated_shim, tmp_path, monkeypatch
    ) -> None:
        reads = 0
        original = BatchEmulatedItemStore.iter_results

        async def counting(self: Any, batch_id: str) -> AsyncIterator[Any]:
            nonlocal reads
            reads += 1
            async for item in original(self, batch_id):
                yield item

        monkeypatch.setattr(BatchEmulatedItemStore, "iter_results", counting)
        with start_chat_upstream(plan=["one"]) as (_fake, url):
            async with serve(config_for(url, tmp_path)) as (served, _app):
                file_id = await upload(served, jsonl("first"))
                created = await create_batch(served, file_id)
                finished = await wait_terminal(served, created["id"])
                assert reads == 1
                output_id = finished["output_file_id"]
                _, _, first = await served.request(
                    "GET", f"/v1/files/{output_id}/content"
                )
                again = await wait_terminal(served, created["id"])
                assert again["output_file_id"] == output_id
                _, _, second = await served.request(
                    "GET", f"/v1/files/{output_id}/content"
                )
                assert first == second
                # A later terminal poll reuses the files; item rows are not reread.
                assert reads == 1

    async def test_a_result_above_the_ceiling_is_refused(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream(plan=["one"]) as (_fake, url):
            async with serve(
                config_for(url, tmp_path, batch={"results": {"max_bytes": 10}})
            ) as (served, app):
                file_id = await upload(served, jsonl("first"))
                created = await create_batch(served, file_id)
                deadline = asyncio.get_running_loop().time() + 15.0
                while True:
                    status, _, body = await served.json_request(
                        "GET", f"/v1/batches/{created['id']}"
                    )
                    if status == 413:
                        break
                    if asyncio.get_running_loop().time() > deadline:
                        raise AssertionError(f"no refusal; last body: {body}")
                    await asyncio.sleep(0.05)
                assert "10-byte" in body["error"]["message"]
                # The refusal leaves nothing a later download could serve.
                assert (
                    file_store(app).get(result_file_id(created["id"], "output")) is None
                )
                assert (
                    file_store(app).get(result_file_id(created["id"], "error")) is None
                )

    async def test_a_result_file_carries_the_retention_expiry(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream(plan=["one"]) as (_fake, url):
            async with serve(
                config_for(url, tmp_path, batch={"results": {"ttl_days": 2}})
            ) as (served, app):
                file_id = await upload(served, jsonl("first"))
                created = await create_batch(served, file_id)
                finished = await wait_terminal(served, created["id"])
                record = file_store(app).get(finished["output_file_id"])
                assert record is not None
                assert record.expires_at is not None
                assert record.expires_at > int(time.time()) + 86400


class TestEmulatedBatchEdges:
    async def test_the_window_ending_gives_every_item_its_expired_line(
        self, emulated_shim, tmp_path
    ) -> None:
        """The window is checked before each item; nothing runs past it."""
        with start_chat_upstream(plan=["one", "two"]) as (fake, url):
            config = config_for(url, tmp_path, window_seconds=1)
            async with serve(config) as (served, app):
                file_id = await upload(served, jsonl("first", "second"))
                created = await create_batch(served, file_id)
                # Hold the lanes past the window, the way a busy deployment
                # would: when they pick the job up, nothing may run.
                await getattr(app, "jobs").stop()
            await asyncio.sleep(1.1)
            async with serve(config) as (served, _app):
                finished = await wait_terminal(served, created["id"], timeout=20)
                assert finished["status"] == "expired"
                assert finished["request_counts"]["completed"] == 0
                assert finished["request_counts"]["failed"] == 2
                status, _, errors = await served.request(
                    "GET", f"/v1/files/{finished['error_file_id']}/content"
                )
                lines = [json.loads(_) for _ in errors.splitlines()]
                assert [line["custom_id"] for line in lines] == ["a", "b"]
                assert {line["error"]["code"] for line in lines} == {"batch_expired"}
                assert fake.requests == []

    async def test_a_batch_naming_two_providers_is_refused(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream() as (_fake, url):
            config = config_for(url, tmp_path)
            config["providers"]["AN"] = {
                "type": "anthropic--messages",
                "base_url": url,
                "api_key": "k",
            }
            config["models"]["claude-y"] = {"provider": "AN"}
            mixed = (
                json.dumps(
                    {
                        "custom_id": "a",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {"model": "gpt-x", "messages": []},
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "custom_id": "b",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {"model": "claude-y", "messages": []},
                    }
                )
                + "\n"
            ).encode()
            async with serve(config) as (served, _app):
                file_id = await upload(served, mixed)
                status, _, refused = await served.json_request(
                    "POST",
                    "/v1/batches",
                    {
                        "input_file_id": file_id,
                        "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    },
                )
                assert status == 400
                assert "different providers" in json.dumps(refused)

    async def test_the_gemini_client_surface_is_emulated_too(
        self, emulated_shim, tmp_path
    ) -> None:
        with start_chat_upstream() as (fake, url):
            config: dict[str, Any] = {
                "providers": {
                    "G": {
                        "type": "google_generate",
                        "shim": GOOGLE_SHIM,
                        "base_url": f"{url}/v1beta",
                        "api_key": "k",
                    }
                },
                "models": {"gemini-x": {"provider": "G"}},
                "server": {"open_on_no_keys": True, "data_dir": str(tmp_path)},
            }
            payload = {
                "batch": {
                    "input_config": {
                        "requests": {
                            "requests": [
                                {"contents": [{"parts": [{"text": "one"}]}]},
                            ]
                        }
                    }
                }
            }
            async with serve(config) as (served, _app):
                status, _, created = await served.json_request(
                    "POST", "/v1beta/models/gemini-x:batchGenerateContent", payload
                )
                assert status == 200
                assert created["mode"] == "emulated"
                client_id = created["name"].split("/", 1)[1]

                deadline = asyncio.get_running_loop().time() + 15
                while True:
                    status, _, polled = await served.json_request(
                        "GET", f"/v1beta/batches/{client_id}"
                    )
                    assert status == 200
                    if polled["state"] == "JOB_STATE_SUCCEEDED":
                        break
                    if asyncio.get_running_loop().time() > deadline:
                        raise AssertionError(polled)
                    await asyncio.sleep(0.05)
                assert "inlinedResponses" in polled["dest"]
                assert polled["dest"]["inlinedResponses"][0]["response"]
                assert len(fake.requests) == 1
