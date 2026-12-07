"""The gateway's own copy of a client batch file (#1509 B4).

A cross-dialect OpenAI-dialect batch starts with a Files upload the upstream
must never see: the lines name the client's endpoint, and the upstream speaks
another dialect.  The upload is kept here — on disk beside ``gateway.db``, a
sidecar JSON per file — until the batches create converts it.

The ids are the gateway's own (``bclf_`` + 32 hex), recognisable on every
route that also relays a client's upstream ids, and validated on read so a
client-supplied id cannot walk the filesystem.

A file may carry an expiry (#2000): result files are written once, kept for
the dialect's retention window, and purged by a background job.  Writes are
atomic (temp file then ``os.replace``), so a crash leaves either the previous
file or the complete new one, never a half-written result that a poll would
serve.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..transport._base import ReadableBody


#: The gateway's prefix for a client batch file.  ``bcl_`` is the batch id's
#: prefix; a file id must not be mistaken for one.
FILE_PREFIX = "bclf_"

_FILE_ID = re.compile(r"^bclf_[0-9a-f]{32}$")

_META_SUFFIX = ".meta.json"
_CONTENT_SUFFIX = ".content"

#: A file without a sidecar is a crash leftover; keep it a day before sweeping.
_ORPHAN_GRACE_SECONDS = 24 * 3600


class ResultTooLarge(Exception):
    """A batch result exceeded the configured materialization ceiling.

    Attributes:
        limit: The configured byte ceiling.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(f"the batch result exceeds the {limit}-byte limit")


class PendingFile:
    """A file being written, committed only when the whole result is ready.

    A batch result spans one or two files (an OpenAI-shaped job has an output
    and an error file).  Both are written to temp paths and committed
    together, so a poll never sees one new file beside one stale one, and an
    overflow in the second file leaves neither behind.
    """

    __slots__ = (
        "file_id",
        "filename",
        "purpose",
        "expires_at",
        "size",
        "_tmp",
        "_handle",
        "_closed",
    )

    def __init__(
        self,
        file_id: str,
        filename: str,
        purpose: str,
        expires_at: int | None,
        tmp: Path,
        handle: Any,
    ) -> None:
        self.file_id = file_id
        self.filename = filename
        self.purpose = purpose
        self.expires_at = expires_at
        self.size = 0
        self._tmp = tmp
        self._handle = handle
        self._closed = False

    def write_line(self, line: str) -> int:
        """Write one line, returning the bytes it added."""
        return self.write_bytes(
            (line if line.endswith("\n") else line + "\n").encode("utf-8")
        )

    def write_bytes(self, data: bytes) -> int:
        """Write raw bytes, returning their length."""
        self._handle.write(data)
        self.size += len(data)
        return len(data)

    def close(self) -> None:
        """Flush and close the temp file (idempotent)."""
        if not self._closed:
            self._handle.close()
            self._closed = True


@dataclass(frozen=True, slots=True)
class ClientFile:
    """One stored upload or result.

    Attributes:
        file_id: The id returned to the client.
        filename: The name the client sent.
        purpose: The OpenAI purpose the upload declared (``batch``,
            ``batch_output``).
        size: The body's length in bytes.
        created_at: Unix seconds.
        expires_at: Unix seconds when the file may be purged, or ``None`` for
            a file with no explicit deadline (an old record, or an upload).
    """

    file_id: str
    filename: str
    purpose: str
    size: int
    created_at: int
    expires_at: int | None = None


class ClientFileStore:
    """Client uploads and results, one content + sidecar pair each."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        """The directory the files live in."""
        return self._root

    def _content(self, file_id: str) -> Path:
        return self._root / f"{file_id}{_CONTENT_SUFFIX}"

    def _meta(self, file_id: str) -> Path:
        return self._root / f"{file_id}{_META_SUFFIX}"

    def _atomic_write(self, path: Path, data: bytes) -> None:
        """Write *data* so a crash leaves the old file or the new one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def put(self, data: bytes, *, filename: str, purpose: str) -> ClientFile:
        """Store one upload and return its record.

        Args:
            data: The file's bytes.
            filename: The client's filename (kept for the file object).
            purpose: The declared purpose.

        Returns:
            The stored file's record.
        """
        return self.put_as(
            f"{FILE_PREFIX}{uuid.uuid4().hex}",
            data,
            filename=filename,
            purpose=purpose,
        )

    def put_as(
        self,
        file_id: str,
        data: bytes,
        *,
        filename: str,
        purpose: str,
        expires_at: int | None = None,
    ) -> ClientFile:
        """Store *data* under a caller-chosen id.

        The cross-dialect proxy derives its result-file ids from the client
        batch id, so a restart finds the same files instead of writing new
        ones.

        Args:
            file_id: A ``bclf_`` id, which the store validates.
            data: The file's bytes.
            filename: The name the file object reports.
            purpose: The declared purpose.
            expires_at: Unix seconds when the file may be purged.

        Returns:
            The stored file's record.

        Raises:
            ValueError: *file_id* is not a well-formed id.
        """
        if not _FILE_ID.match(file_id):
            raise ValueError(f"{file_id!r} is not a batch file id")
        record = ClientFile(
            file_id=file_id,
            filename=filename,
            purpose=purpose,
            size=len(data),
            created_at=int(time.time()),
            expires_at=expires_at,
        )
        self._atomic_write(self._content(file_id), data)
        self._write_meta(record)
        return record

    def put_lines(
        self,
        file_id: str,
        lines: Iterable[str],
        *,
        filename: str,
        purpose: str,
        expires_at: int | None = None,
        max_bytes: int | None = None,
    ) -> ClientFile:
        """Stream *lines* into one file, refusing a body over *max_bytes*.

        The lines are encoded and written one at a time, so a large JSONL
        result never becomes one string in memory.  The ceiling is checked as
        the bytes land; an over-limit write leaves no file behind.

        Args:
            file_id: A ``bclf_`` id.
            lines: The text lines, without a trailing newline.
            filename: The name the file object reports.
            purpose: The declared purpose.
            expires_at: Unix seconds when the file may be purged.
            max_bytes: The ceiling, or ``None`` for no ceiling.

        Returns:
            The stored file's record.

        Raises:
            ValueError: *file_id* is not a well-formed id.
            ResultTooLarge: the encoded body exceeded *max_bytes*.
        """
        if not _FILE_ID.match(file_id):
            raise ValueError(f"{file_id!r} is not a batch file id")
        self._root.mkdir(parents=True, exist_ok=True)
        tmp = self._content(file_id).with_name(self._content(file_id).name + ".tmp")
        size = 0
        try:
            with tmp.open("wb") as dest:
                for line in lines:
                    chunk = (line if line.endswith("\n") else line + "\n").encode(
                        "utf-8"
                    )
                    size += len(chunk)
                    if max_bytes is not None and size > max_bytes:
                        raise ResultTooLarge(max_bytes)
                    dest.write(chunk)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, self._content(file_id))
        record = ClientFile(
            file_id=file_id,
            filename=filename,
            purpose=purpose,
            size=size,
            created_at=int(time.time()),
            expires_at=expires_at,
        )
        self._write_meta(record)
        return record

    def put_stream(
        self,
        source: ReadableBody,
        *,
        size: int,
        filename: str,
        purpose: str,
        expires_at: int | None = None,
    ) -> ClientFile:
        """Store *size* bytes read from *source*, copying in bounded chunks.

        A streamed upload is never assembled into one ``bytes`` object: the
        caller positions *source* at the file part and this copies it to the
        store, so a large batch file costs disk, not gateway RAM (#1931).

        Args:
            source: A readable binary stream, positioned at the file's start.
            size: The file's exact byte length.
            filename: The name the file object reports.
            purpose: The declared purpose.
            expires_at: Unix seconds when the file may be purged.

        Returns:
            The stored file's record.

        Raises:
            ValueError: The stream ended before *size* bytes were copied.
        """
        file_id = f"{FILE_PREFIX}{uuid.uuid4().hex}"
        self._root.mkdir(parents=True, exist_ok=True)
        tmp = self._content(file_id).with_name(self._content(file_id).name + ".tmp")
        remaining = size
        try:
            with tmp.open("wb") as dest:
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError(
                            "a file upload ended before its declared length"
                        )
                    dest.write(chunk)
                    remaining -= len(chunk)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, self._content(file_id))
        record = ClientFile(
            file_id=file_id,
            filename=filename,
            purpose=purpose,
            size=size,
            created_at=int(time.time()),
            expires_at=expires_at,
        )
        self._write_meta(record)
        return record

    def _write_meta(self, record: ClientFile) -> None:
        """Write one record's sidecar JSON."""
        self._atomic_write(
            self._meta(record.file_id),
            json.dumps(
                {
                    "filename": record.filename,
                    "purpose": record.purpose,
                    "size": record.size,
                    "created_at": record.created_at,
                    "expires_at": record.expires_at,
                }
            ).encode("utf-8"),
        )

    def get(self, file_id: str) -> ClientFile | None:
        """One stored file's record, or ``None`` for an unknown id."""
        if not _FILE_ID.match(file_id):
            return None
        meta = self._meta(file_id)
        try:
            stored = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(stored, dict):
            return None
        expires_at = stored.get("expires_at")
        return ClientFile(
            file_id=file_id,
            filename=str(stored.get("filename", "")),
            purpose=str(stored.get("purpose", "")),
            size=int(stored.get("size", 0)),
            created_at=int(stored.get("created_at", 0)),
            expires_at=int(expires_at) if isinstance(expires_at, int) else None,
        )

    def read(self, file_id: str) -> bytes:
        """One stored file's bytes.

        Raises:
            FileNotFoundError: the id is unknown or names no stored content.
        """
        if self.get(file_id) is None:
            raise FileNotFoundError(file_id)
        return self._content(file_id).read_bytes()

    def read_chunks(
        self, file_id: str, chunk_size: int = 1024 * 1024
    ) -> Iterator[bytes]:
        """One stored file's bytes, in bounded chunks.

        Raises:
            FileNotFoundError: the id is unknown or names no stored content.
        """
        if self.get(file_id) is None:
            raise FileNotFoundError(file_id)
        with self._content(file_id).open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    return
                yield chunk

    async def aread_chunks(
        self, file_id: str, chunk_size: int = 1024 * 1024
    ) -> AsyncIterator[bytes]:
        """One stored file's bytes as an async stream for a response body."""
        if self.get(file_id) is None:
            raise FileNotFoundError(file_id)
        handle = self._content(file_id).open("rb")
        try:
            while True:
                chunk = await asyncio.to_thread(handle.read, chunk_size)
                if not chunk:
                    return
                yield chunk
        finally:
            await asyncio.to_thread(handle.close)

    def delete(self, file_id: str) -> bool:
        """Remove one stored file.  Returns whether anything was removed."""
        if self.get(file_id) is None:
            return False
        for path in (self._content(file_id), self._meta(file_id)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        return True

    def pending(
        self,
        file_id: str,
        *,
        filename: str,
        purpose: str,
        expires_at: int | None = None,
    ) -> PendingFile:
        """Begin a file whose bytes are written in caller-controlled order.

        The temp file is committed by :meth:`commit`; an abandoned one is
        removed by :meth:`abort`.  Two pending files let a materializer write
        an OpenAI-shaped batch's output and error files in one pass.

        The temp name is unique per call, so two terminal polls that race each
        other never write the same bytes into one file: each commits a complete
        container and ``os.replace`` lets the last whole result win.

        Args:
            file_id: A ``bclf_`` id.
            filename: The name the file object reports.
            purpose: The declared purpose.
            expires_at: Unix seconds when the file may be purged.

        Returns:
            The writable handle.

        Raises:
            ValueError: *file_id* is not a well-formed id.
        """
        if not _FILE_ID.match(file_id):
            raise ValueError(f"{file_id!r} is not a batch file id")
        self._root.mkdir(parents=True, exist_ok=True)
        content = self._content(file_id)
        tmp = content.with_name(f"{content.name}.{uuid.uuid4().hex}.tmp")
        return PendingFile(file_id, filename, purpose, expires_at, tmp, tmp.open("wb"))

    def commit(self, pending: PendingFile) -> ClientFile:
        """Turn a pending file into a stored one."""
        pending.close()
        os.replace(pending._tmp, self._content(pending.file_id))
        record = ClientFile(
            file_id=pending.file_id,
            filename=pending.filename,
            purpose=pending.purpose,
            size=pending.size,
            created_at=int(time.time()),
            expires_at=pending.expires_at,
        )
        self._write_meta(record)
        return record

    def abort(self, pending: PendingFile) -> None:
        """Discard a pending file, leaving nothing behind."""
        pending.close()
        pending._tmp.unlink(missing_ok=True)

    def purge_expired(
        self, now: int | None = None, *, default_ttl_days: int = 30
    ) -> int:
        """Delete expired files, and crash leftovers old enough to be dead.

        A record with no explicit ``expires_at`` (written before this field
        existed) is treated as kept for *default_ttl_days* from its creation.

        Args:
            now: Unix seconds; defaults to the wall clock.
            default_ttl_days: The fallback retention for an old record whose
                dialect setting was not written on it.

        Returns:
            How many files were removed.
        """
        moment = int(time.time()) if now is None else int(now)
        removed = 0
        for meta in self._root.glob(f"*{_META_SUFFIX}"):
            file_id = meta.name[: -len(_META_SUFFIX)]
            record = self.get(file_id)
            if record is None:
                # An unreadable or half-written sidecar: sweep once it is old.
                if self._old_enough(meta, moment, default_ttl_days):
                    self._unlink_pair(file_id)
                    removed += 1
                continue
            expiry = record.expires_at
            if expiry is None:
                expiry = record.created_at + default_ttl_days * 86400
            if expiry <= moment:
                self._unlink_pair(file_id)
                removed += 1
        for content in self._root.glob(f"*{_CONTENT_SUFFIX}"):
            file_id = content.name[: -len(_CONTENT_SUFFIX)]
            if not _FILE_ID.match(file_id) or self._meta(file_id).exists():
                continue
            if self._old_enough(content, moment, default_ttl_days):
                content.unlink(missing_ok=True)
                removed += 1
        return removed

    def _old_enough(self, path: Path, moment: int, ttl_days: int) -> bool:
        grace = max(_ORPHAN_GRACE_SECONDS, ttl_days * 86400)
        try:
            return path.stat().st_mtime <= moment - grace
        except OSError:
            return False

    def _unlink_pair(self, file_id: str) -> None:
        for path in (self._content(file_id), self._meta(file_id)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass


__all__ = [
    "FILE_PREFIX",
    "ClientFile",
    "ClientFileStore",
    "PendingFile",
    "ResultTooLarge",
]
