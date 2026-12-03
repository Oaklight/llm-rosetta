"""The gateway's own copy of a client batch file (#1509 B4).

A cross-dialect OpenAI-dialect batch starts with a Files upload the upstream
must never see: the lines name the client's endpoint, and the upstream speaks
another dialect.  The upload is kept here — on disk beside ``gateway.db``, a
sidecar JSON per file — until the batches create converts it.

The ids are the gateway's own (``bclf_`` + 32 hex), recognisable on every
route that also relays a client's upstream ids, and validated on read so a
client-supplied id cannot walk the filesystem.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from ..transport._base import ReadableBody


#: The gateway's prefix for a client batch file.  ``bcl_`` is the batch id's
#: prefix; a file id must not be mistaken for one.
FILE_PREFIX = "bclf_"

_FILE_ID = re.compile(r"^bclf_[0-9a-f]{32}$")


@dataclass(frozen=True, slots=True)
class ClientFile:
    """One stored upload.

    Attributes:
        file_id: The id returned to the client.
        filename: The name the client sent.
        purpose: The OpenAI purpose the upload declared (``batch``).
        size: The body's length in bytes.
        created_at: Unix seconds.
    """

    file_id: str
    filename: str
    purpose: str
    size: int
    created_at: int


class ClientFileStore:
    """Client uploads, one ``<id>.content`` + ``<id>.meta.json`` pair each."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        """The directory the uploads live in."""
        return self._root

    def _content(self, file_id: str) -> Path:
        return self._root / f"{file_id}.content"

    def _meta(self, file_id: str) -> Path:
        return self._root / f"{file_id}.meta.json"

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
        self, file_id: str, data: bytes, *, filename: str, purpose: str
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

        Returns:
            The stored file's record.

        Raises:
            ValueError: *file_id* is not a well-formed id.
        """
        if not _FILE_ID.match(file_id):
            raise ValueError(f"{file_id!r} is not a batch file id")
        self._root.mkdir(parents=True, exist_ok=True)
        record = ClientFile(
            file_id=file_id,
            filename=filename,
            purpose=purpose,
            size=len(data),
            created_at=int(time.time()),
        )
        self._content(file_id).write_bytes(data)
        self._write_meta(record)
        return record

    def put_stream(
        self, source: ReadableBody, *, size: int, filename: str, purpose: str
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

        Returns:
            The stored file's record.

        Raises:
            ValueError: The stream ended before *size* bytes were copied.
        """
        file_id = f"{FILE_PREFIX}{uuid.uuid4().hex}"
        self._root.mkdir(parents=True, exist_ok=True)
        remaining = size
        with self._content(file_id).open("wb") as dest:
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("a file upload ended before its declared length")
                dest.write(chunk)
                remaining -= len(chunk)
        record = ClientFile(
            file_id=file_id,
            filename=filename,
            purpose=purpose,
            size=size,
            created_at=int(time.time()),
        )
        self._write_meta(record)
        return record

    def _write_meta(self, record: ClientFile) -> None:
        """Write one record's sidecar JSON."""
        self._meta(record.file_id).write_text(
            json.dumps(
                {
                    "filename": record.filename,
                    "purpose": record.purpose,
                    "size": record.size,
                    "created_at": record.created_at,
                }
            ),
            encoding="utf-8",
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
        return ClientFile(
            file_id=file_id,
            filename=str(stored.get("filename", "")),
            purpose=str(stored.get("purpose", "")),
            size=int(stored.get("size", 0)),
            created_at=int(stored.get("created_at", 0)),
        )

    def read(self, file_id: str) -> bytes:
        """One stored file's bytes.

        Raises:
            FileNotFoundError: the id is unknown or names no stored content.
        """
        if self.get(file_id) is None:
            raise FileNotFoundError(file_id)
        return self._content(file_id).read_bytes()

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


__all__ = ["FILE_PREFIX", "ClientFile", "ClientFileStore"]
