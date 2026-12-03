"""Spool a streamed request body to a bounded-memory buffer (#1931).

The inbound server hands a ``stream_body=True`` route its body one chunk at
a time.  The batch Files upload is the one route that needs this: a client's
batch file is far larger than what should sit in RAM, while a cross-dialect
upload must be read once to decide where it goes and then either forwarded
upstream byte for byte or stored for the later batch create.

:func:`spool_body` writes the chunks into a ``SpooledTemporaryFile`` that
stays in memory up to a threshold and then rolls over to a temporary file,
so the gateway's peak memory does not follow the upload's size.  The spool
is seekable, which is also what lets the HTTP client send it as a stream and
rewind it if a stale pooled connection needs the request resent.
"""

from __future__ import annotations

import tempfile
from tempfile import SpooledTemporaryFile
from typing import Any

#: Bytes a spooled body may occupy in memory before it rolls over to a
#: temporary file.  A multipart batch upload that is small stays a memory
#: buffer (no disk churn); a large one is billed to the filesystem.
SPOOL_MEMORY_BYTES = 4 * 1024 * 1024


class BodyTooLarge(Exception):
    """A streamed body crossed the route's own limit while being read.

    Attributes:
        total: Bytes read when the limit was crossed.
        limit: The route's limit, in bytes.
    """

    def __init__(self, total: int, limit: int) -> None:
        super().__init__(f"request body exceeded {limit} bytes (read {total} bytes)")
        self.total = total
        self.limit = limit


async def spool_body(
    request: Any,
    *,
    limit: int,
    memory_limit: int | None = None,
) -> SpooledTemporaryFile[bytes]:
    """Read a streaming request body into a seekable spool.

    Args:
        request: The request, whose route opted into ``stream_body=True``.
        limit: Largest body to accept, in bytes.  It is enforced while the
            body is read, not from a declared length.
        memory_limit: Bytes the spool may hold in memory before rolling
            over to a temporary file.  Defaults to
            ``SPOOL_MEMORY_BYTES``, resolved at call time so a test can lower
            it for one run.

    Returns:
        The spool, rewound to its start.

    Raises:
        BodyTooLarge: The body crossed *limit*.  The spool is closed.
    """
    budget = SPOOL_MEMORY_BYTES if memory_limit is None else memory_limit
    spool: SpooledTemporaryFile[bytes] = tempfile.SpooledTemporaryFile(max_size=budget)
    total = 0
    try:
        async for chunk in request.body_stream():
            total += len(chunk)
            if total > limit:
                raise BodyTooLarge(total, limit)
            spool.write(chunk)
    except BaseException:
        spool.close()
        raise
    spool.seek(0)
    return spool


class BodyFile:
    """A seekable, file-like view of a spool for the outbound client.

    ``fileno()`` is deliberately absent: the HTTP client measures a stream
    body with ``fileno()`` first, and on a ``SpooledTemporaryFile`` that call
    forces a rollover to disk even for a body far under the threshold.  With
    only ``read``/``seek``/``tell`` the client falls back to its seek probe,
    and a small body stays in memory.
    """

    __slots__ = ("_spool",)

    def __init__(self, spool: SpooledTemporaryFile[bytes]) -> None:
        self._spool = spool

    def read(self, size: int = -1) -> bytes:
        """Read up to *size* bytes from the spool."""
        return self._spool.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move the spool's position and return the new absolute offset."""
        return self._spool.seek(offset, whence)

    def tell(self) -> int:
        """The spool's current position."""
        return self._spool.tell()

    def seekable(self) -> bool:
        """A spool can always be rewound for a retried request."""
        return True


__all__ = ["BodyFile", "BodyTooLarge", "SPOOL_MEMORY_BYTES", "spool_body"]
