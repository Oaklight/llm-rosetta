"""The streamed-upload spool (#1931).

The batch Files upload is read chunk by chunk into a ``SpooledTemporaryFile``:
in memory while it is small, on disk once it grows, never one ``bytes``
object whose size is the upload's size.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from llm_rosetta_gateway.batch.upload import (
    BodyFile,
    BodyTooLarge,
    spool_body,
)


class _Streaming:
    """A request whose body arrives in the given chunks."""

    def __init__(self, *chunks: bytes) -> None:
        self._chunks = chunks

    async def body_stream(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _NoStream:
    """A request whose route did not opt into ``stream_body``."""

    async def body_stream(self) -> AsyncIterator[bytes]:
        raise RuntimeError("body_stream() is only available on stream routes")
        yield b""  # unreachable, keeps this an async generator


@pytest.mark.asyncio
async def test_a_small_body_stays_a_memory_buffer():
    spool = await spool_body(
        _Streaming(b"abc", b"def"),
        limit=1024,
        memory_limit=1024,
    )
    try:
        # CPython's flag: the spool never left its in-memory buffer.
        assert getattr(spool, "_rolled") is False
        assert spool.read() == b"abcdef"
    finally:
        spool.close()


@pytest.mark.asyncio
async def test_a_body_past_the_threshold_rolls_over_to_disk():
    payload = bytes(range(256)) * 16  # 4 KiB, past a 1 KiB memory budget
    spool = await spool_body(
        _Streaming(payload[:1000], payload[1000:]),
        limit=1024 * 1024,
        memory_limit=1024,
    )
    try:
        assert getattr(spool, "_rolled") is True
        assert spool.read() == payload
    finally:
        spool.close()


@pytest.mark.asyncio
async def test_the_limit_is_enforced_while_reading():
    with pytest.raises(BodyTooLarge) as caught:
        await spool_body(_Streaming(b"a" * 10, b"b" * 10), limit=15)

    assert caught.value.total == 20
    assert caught.value.limit == 15
    assert "15 bytes" in str(caught.value)


@pytest.mark.asyncio
async def test_a_route_without_a_stream_keeps_the_server_error():
    with pytest.raises(RuntimeError, match="stream routes"):
        await spool_body(_NoStream(), limit=1024)


@pytest.mark.asyncio
async def test_the_outbound_view_reads_and_rewinds():
    payload = b"0123456789"
    spool = await spool_body(_Streaming(payload), limit=1024, memory_limit=1024)
    try:
        body = BodyFile(spool)
        assert not hasattr(body, "fileno")
        assert body.seek(0, 2) == len(payload)
        assert body.seek(0) == 0
        assert body.read(4) == b"0123"
        assert body.seek(0) == 0
        assert body.read() == payload
        assert body.seekable() is True
    finally:
        spool.close()
