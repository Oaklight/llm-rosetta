"""The three official SDKs against the gateway, with a fake upstream (#1509 B3).

These are the acceptance checks B3 was written for: a client SDK builds its
own request (multipart upload, inline request list, model-scoped create), the
gateway relays it byte for byte to an upstream speaking the same dialect, and
the SDK parses the relayed answer under its own types.  A fake upstream keeps
the whole run local and deterministic.

The SDKs are optional dependencies of the repository (the ``conformance``
extra), so each is skipped, by name, where it is not installed.  The calls are
synchronous and the gateway runs on this test's own event loop, so every SDK
call is made in a worker thread (``asyncio.to_thread``) — calling it inline
would deadlock the loop that has to answer it.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from .batch_harness import (
    anthropic_provider,
    google_provider,
    openai_provider,
    raw_config,
    serve,
)

REQUEST_LINE = (
    b'{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions",'
    b' "body": {"model": "m", "messages": [{"role": "user", "content": "hi"}]}}\n'
)


@pytest.mark.asyncio
async def test_the_openai_sdk_round_trips_a_batch(batch_upstream):
    openai = pytest.importorskip("openai")
    fake, url = batch_upstream
    async with serve(raw_config(("OA", openai_provider(url)))) as served:
        client = openai.OpenAI(
            api_key="client-key",
            base_url=f"http://127.0.0.1:{served.port}/v1",
        )

        def _run() -> dict:
            try:
                uploaded = client.files.create(
                    file=("in.jsonl", REQUEST_LINE, "application/jsonl"),
                    purpose="batch",
                )
                created = client.batches.create(
                    input_file_id=uploaded.id,
                    endpoint="/v1/chat/completions",
                    completion_window="24h",
                )
                retrieved = client.batches.retrieve(created.id)
                listed = client.batches.list(limit=1)
                content = client.files.content("file-out").text
                cancelled = client.batches.cancel(created.id)
            finally:
                client.close()
            return {
                "file": uploaded.id,
                "batch": created.id,
                "retrieved": retrieved.id,
                "listed": [entry.id for entry in listed.data],
                "content": content,
                "cancelled": cancelled.status,
            }

        result = await asyncio.to_thread(_run)

    assert result["file"] == "file-1"
    assert result["batch"] == "batch-1"
    assert result["retrieved"] == "batch-1"
    assert result["listed"] == ["batch-1"]
    assert json.loads(result["content"])["custom_id"] == "a"
    assert result["cancelled"] == "cancelling"

    # The upload was a real multipart form, forwarded as such.
    upload = next(r for r in fake.requests if r.parsed_path == "/v1/files")
    assert upload.headers["Content-Type"].startswith("multipart/form-data; boundary=")
    assert REQUEST_LINE in upload.body


@pytest.mark.asyncio
async def test_the_anthropic_sdk_round_trips_a_batch(batch_upstream):
    anthropic = pytest.importorskip("anthropic")
    fake, url = batch_upstream
    async with serve(raw_config(("AN", anthropic_provider(url)))) as served:
        client = anthropic.Anthropic(
            api_key="client-key", base_url=f"http://127.0.0.1:{served.port}"
        )
        request = {
            "custom_id": "a",
            "params": {
                "model": "claude-x",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            },
        }

        def _run() -> dict:
            try:
                created = client.messages.batches.create(requests=[request])
                retrieved = client.messages.batches.retrieve(created.id)
                listed = client.messages.batches.list(limit=1)
                results = [
                    entry.custom_id
                    for entry in client.messages.batches.results("msgbatch_1")
                ]
                cancelled = client.messages.batches.cancel(created.id)
            finally:
                client.close()
            return {
                "id": created.id,
                "retrieved": retrieved.id,
                "listed": [entry.id for entry in listed.data],
                "results": results,
                "cancelled": cancelled.processing_status,
            }

        result = await asyncio.to_thread(_run)

    assert result["id"] == "msgbatch_1"
    assert result["retrieved"] == "msgbatch_1"
    assert result["listed"] == ["msgbatch_1"]
    assert result["results"] == ["a"]
    assert result["cancelled"] == "canceling"
    create = next(
        r
        for r in fake.requests
        if r.method == "POST" and r.parsed_path == "/v1/messages/batches"
    )
    assert json.loads(create.body)["requests"][0]["custom_id"] == "a"


@pytest.mark.asyncio
async def test_the_gemini_sdk_round_trips_a_batch(batch_upstream):
    genai = pytest.importorskip("google.genai")
    types = pytest.importorskip("google.genai.types")
    fake, url = batch_upstream
    async with serve(raw_config(("G", google_provider(url)))) as served:
        # Name the API version the gateway serves: the Gemini route lives
        # under /v1beta (the catalog's ``route_path``).  google-genai 3.x
        # defaults to ``v1`` for the Developer API, and the gateway does not
        # alias that prefix yet — see #1936.  Pinning the version here keeps
        # this test about the batch surface, not about the SDK's default.
        client = genai.Client(
            api_key="client-key",
            http_options=types.HttpOptions(
                base_url=f"http://127.0.0.1:{served.port}",
                api_version="v1beta",
            ),
        )
        src = [{"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}]

        def _run() -> dict:
            try:
                created = client.batches.create(model="gemini-2.5-flash", src=src)
                fetched = client.batches.get(name=created.name)
                listed = [op.name for op in client.batches.list()]
                client.batches.cancel(name="batches/op-1")
            finally:
                client.close()
            return {
                "created": created.name,
                "fetched": fetched.name,
                "listed": listed,
            }

        result = await asyncio.to_thread(_run)

    assert result["created"] == "batches/op-1"
    assert result["fetched"] == "batches/op-1"
    assert result["listed"] == ["batches/op-1"]
    create = next(
        r for r in fake.requests if r.parsed_path.endswith(":batchGenerateContent")
    )
    assert create.parsed_path == "/v1beta/models/gemini-2.5-flash:batchGenerateContent"
    # The inline request list travels inside the vendor's own envelope.
    assert json.loads(create.body)["batch"]["inputConfig"]["requests"]["requests"]
    assert any(r.parsed_path == "/v1beta/batches/op-1:cancel" for r in fake.requests)
