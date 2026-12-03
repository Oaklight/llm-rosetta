"""Streaming the batch Files upload (#1931).

``POST /v1/files`` no longer reads its body whole: it spools the request (in
memory while small, on disk past a threshold) and relays the spool upstream.
The tests drive the real socket server against an upstream that consumes the
body in bounded chunks, so the claims are measured rather than inferred: the
bytes arrive unchanged, the gateway's peak memory does not follow the
upload's size, and the server's own cap still answers first.
"""

from __future__ import annotations

import asyncio
import hashlib
import tracemalloc
from collections.abc import Awaitable, Callable, Iterator
from typing import TypeVar

import pytest

from llm_rosetta_gateway.app import routes_batch
from llm_rosetta_gateway.batch import upload as upload_module

from .batch_harness import (
    Served,
    dechunk,
    openai_provider,
    serve,
    start_batch_upstream,
)

BOUNDARY = "BOUND"
HEAD = (
    f"--{BOUNDARY}\r\n"
    'Content-Disposition: form-data; name="purpose"\r\n\r\n'
    "batch\r\n"
    f"--{BOUNDARY}\r\n"
    'Content-Disposition: form-data; name="file"; filename="big.jsonl"\r\n'
    "Content-Type: application/jsonl\r\n\r\n"
).encode()
TAIL = f"\r\n--{BOUNDARY}--\r\n".encode()


def _config(url: str, *, max_body_size: int | None = None) -> dict:
    server: dict = {"open_on_no_keys": True}
    if max_body_size is not None:
        server["max_body_size"] = max_body_size
    return {
        "providers": {"OA": openai_provider(url)},
        "models": {},
        "server": server,
    }


def _payload_chunks(size: int, chunk: int = 64 * 1024) -> Iterator[bytes]:
    """The file part's bytes, produced a block at a time by the client."""
    block = b"x" * chunk
    sent = 0
    while sent < size:
        take = min(chunk, size - sent)
        yield block[:take]
        sent += take


def _rss_bytes() -> int | None:
    """The process's current resident set, or ``None`` where unreadable."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


_T = TypeVar("_T")


async def _sample_rss_while(work: Callable[[], Awaitable[_T]]) -> tuple[_T, int]:
    """Run *work*, sampling RSS until it finishes; return its result and peak."""
    peak = _rss_bytes() or 0
    task = asyncio.ensure_future(work())
    while not task.done():
        peak = max(peak, _rss_bytes() or 0)
        await asyncio.sleep(0.02)
    return await task, peak


def _multipart_digest(size: int) -> str:
    """The digest of the whole body, computed without holding it."""
    digest = hashlib.sha256()
    digest.update(HEAD)
    for chunk in _payload_chunks(size):
        digest.update(chunk)
    digest.update(TAIL)
    return digest.hexdigest()


async def _stream_post(
    served: Served,
    *,
    chunks: Callable[[], Iterator[bytes]],
    total: int,
    content_type: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """POST a body from a generator, never building it in memory."""
    reader, writer = await asyncio.open_connection("127.0.0.1", served.port)
    lines = [
        "POST /v1/files HTTP/1.1",
        "Host: t",
        "Connection: close",
        f"Content-Type: {content_type or f'multipart/form-data; boundary={BOUNDARY}'}",
        f"Content-Length: {total}",
    ]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
    writer.write(HEAD)
    for chunk in chunks():
        writer.write(chunk)
        await writer.drain()
    writer.write(TAIL)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()

    raw_head, _, payload = data.partition(b"\r\n\r\n")
    status_line, *header_lines = raw_head.decode().split("\r\n")
    headers = {
        key.strip().lower(): value.strip()
        for key, _, value in (line.partition(":") for line in header_lines)
    }
    if headers.get("transfer-encoding", "").lower() == "chunked":
        payload = dechunk(payload)
    return int(status_line.split()[1]), headers, payload


@pytest.mark.asyncio
async def test_a_large_upload_is_relayed_with_bounded_memory(monkeypatch):
    size = 8 * 1024 * 1024
    # One megabyte in memory, the rest on disk: the acceptance claim is that
    # peak memory stays far under the upload's size.
    monkeypatch.setattr(upload_module, "SPOOL_MEMORY_BYTES", 1024 * 1024)
    total = len(HEAD) + size + len(TAIL)

    with start_batch_upstream(retain_body=False) as (fake, url):
        async with serve(_config(url)) as served:
            tracemalloc.start()
            try:
                status, headers, _ = await _stream_post(
                    served,
                    chunks=lambda: _payload_chunks(size),
                    total=total,
                )
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()

    assert status == 200
    assert headers["x-rosetta-conversion"] == "passthrough"
    seen = fake.requests[-1]
    assert seen.parsed_path == "/v1/files"
    assert seen.body == b""  # the fake never held the upload
    assert seen.body_length == total
    assert seen.body_sha256 == _multipart_digest(size)
    assert peak < size // 2, f"peak {peak} bytes for an {size} byte upload"


@pytest.mark.asyncio
async def test_the_server_cap_still_answers_before_the_route_runs():
    size = 4 * 1024 * 1024
    total = len(HEAD) + size + len(TAIL)

    with start_batch_upstream(retain_body=False) as (fake, url):
        async with serve(_config(url, max_body_size=1024 * 1024)) as served:
            status, _, _ = await _stream_post(
                served, chunks=lambda: _payload_chunks(size), total=total
            )

    assert status == 413
    assert not [r for r in fake.requests if r.parsed_path == "/v1/files"]


@pytest.mark.asyncio
async def test_an_upload_past_the_route_cap_is_the_surface_413(monkeypatch):
    monkeypatch.setattr(routes_batch, "MAX_BATCH_UPLOAD_BYTES", 64)
    size = 1024

    with start_batch_upstream() as (fake, url):
        async with serve(_config(url)) as served:
            status, _, payload = await _stream_post(
                served,
                chunks=lambda: _payload_chunks(size),
                total=len(HEAD) + size + len(TAIL),
            )

    assert status == 413
    assert b"batch upload limit" in payload
    assert not fake.requests


@pytest.mark.skipif(_rss_bytes() is None, reason="needs /proc/self/status (Linux)")
@pytest.mark.parametrize("mib", [128, 255], ids=["128MiB", "255MiB"])
@pytest.mark.asyncio
async def test_a_large_upload_keeps_rss_flat(monkeypatch, mib):
    """The acceptance for #1931: peak RSS stays flat against its idle base.

    Two sizes, both inside the 256 MiB route cap, at the documented vendor
    container ceilings.  A reader that still retained the body would grow the
    process by the upload's size (>=128 MiB here), far past the 64 MiB slack
    this allows for allocator and socket buffers.
    """
    size = mib * 1024 * 1024
    monkeypatch.setattr(upload_module, "SPOOL_MEMORY_BYTES", 1024 * 1024)
    total = len(HEAD) + size + len(TAIL)

    with start_batch_upstream(retain_body=False) as (fake, url):
        async with serve(_config(url, max_body_size=300_000_000)) as served:
            base = _rss_bytes() or 0
            (status, headers, _), peak = await _sample_rss_while(
                lambda: _stream_post(
                    served,
                    chunks=lambda: _payload_chunks(size),
                    total=total,
                )
            )

    assert status == 200
    assert headers["x-rosetta-conversion"] == "passthrough"
    seen = fake.requests[-1]
    assert seen.body_length == total
    assert seen.body_sha256 == _multipart_digest(size)
    growth = peak - base
    assert growth < 64 * 1024 * 1024, (
        f"RSS grew {growth} bytes for a {mib} MiB upload (base {base})"
    )
