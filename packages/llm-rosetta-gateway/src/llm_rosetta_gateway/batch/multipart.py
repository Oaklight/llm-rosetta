"""Read a client's ``multipart/form-data`` upload (#1509 B4).

The gateway only ever *receives* multipart on one route — the OpenAI Files
upload a cross-dialect batch starts with — and only needs one part from it,
the file.  A full RFC 7578 implementation would be a dependency in
everything but name; this reads exactly what the batch flow sends: a
boundary, parts with ``Content-Disposition`` and optional ``Content-Type``,
and their bytes.

The gateway parses an upload to decide what it is: a cross-dialect batch has
to read the file the client sent, and a same-dialect one is forwarded byte
for byte.  Neither path keeps the body in memory (#1931).

Two readers share one parser: :func:`parse_multipart` takes the whole body
as ``bytes`` (small uploads, tests), and :func:`iter_part_spans` scans a
seekable spool and yields byte ranges, so the gateway can decide what a
large upload needs without holding it in memory (#1931).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Protocol

from ..transport._base import ReadableBody

_BOUNDARY = re.compile(r'boundary="?([^";]+)"?')
_DISPOSITION_NAME = re.compile(r'name="([^"]*)"')
_DISPOSITION_FILENAME = re.compile(r'filename="([^"]*)"')

#: Bytes read per scan step when locating a boundary in a streamed body.
_SCAN_CHUNK = 64 * 1024
#: Most header bytes one part may carry before the body is refused.  A real
#: part's headers are two short lines; the cap keeps a malformed upload from
#: growing the reader's memory with its own header block.
_HEADER_LIMIT = 64 * 1024


class _SeekableBody(ReadableBody, Protocol):
    """A seekable body that can also read a line, for a part's headers."""

    def readline(self, limit: int = -1, /) -> bytes:
        """Read through the next line break, at most *limit* bytes."""
        ...


@dataclass(frozen=True, slots=True)
class FormPart:
    """One part of a multipart body.

    Attributes:
        name: The form field name (``file``, ``purpose``, ...).
        filename: The client's filename, for a file part.
        content_type: The part's own ``Content-Type``, when it sent one.
        data: The part's bytes, exactly as sent.
    """

    name: str
    filename: str | None
    content_type: str | None
    data: bytes


@dataclass(frozen=True, slots=True)
class PartSpan:
    """Where one part's bytes sit in a body that was never read whole.

    A streamed upload is spooled to disk and parsed in place: the reader
    records each part's byte range instead of copying it into memory, and a
    caller reads only what it needs (a form field's few bytes, a file's first
    line) or copies the range to its destination.

    Attributes:
        name: The form field name (``file``, ``purpose``, ...).
        filename: The client's filename, for a file part.
        content_type: The part's own ``Content-Type``, when it sent one.
        offset: Byte offset of the part's data from the body's start.
        length: The part's byte length, its trailing CRLF excluded.
    """

    name: str
    filename: str | None
    content_type: str | None
    offset: int
    length: int


def iter_part_spans(stream: _SeekableBody, content_type: str) -> Iterator[PartSpan]:
    """Yield every part of a multipart body without holding it in memory.

    The body must be a seekable stream positioned anywhere; the reader seeks
    it to the start and scans forward, so peak memory follows the scan chunk
    (``_SCAN_CHUNK``), not the body.  A part's bytes are not yielded — only
    the byte range they occupy, so the caller decides whether to read them.

    Args:
        stream: The seekable body (a spooled upload).
        content_type: The request's ``Content-Type`` header, whose
            ``boundary`` parameter names the delimiter.

    Yields:
        One :class:`PartSpan` per part that carries a field name, in wire
        order.

    Raises:
        ValueError: the header carries no boundary, the body does not start
            with one, a part has no closing boundary, or a part's header
            block is oversized or unterminated.
    """
    delimiter = _delimiter(content_type)
    stream.seek(0)
    if _scan(stream, delimiter) is None:
        raise ValueError("multipart body holds no boundary")
    while True:
        # The scan leaves the stream just past a delimiter: what follows is
        # either the CRLF that starts the next part or "--" ending the body.
        marker = stream.read(2)
        if marker == b"--":
            return
        if marker != b"\r\n":
            raise ValueError("multipart delimiter is not followed by CRLF or --")
        head = _read_header_block(stream)
        start = stream.tell()
        # A part ends at the line break before its delimiter.  RFC 7578 says
        # CRLF; a bare LF is tolerated the way the byte parser tolerates it.
        end = _scan(stream, b"\n" + delimiter)
        if end is None:
            raise ValueError("a multipart part has no closing boundary")
        length = end - start
        after = stream.tell()
        if length:
            stream.seek(end - 1)
            if stream.read(1) == b"\r":
                length -= 1
        stream.seek(after)
        parsed = _parse_headers(head)
        if parsed is not None:
            name, filename, part_type = parsed
            yield PartSpan(
                name=name,
                filename=filename,
                content_type=part_type,
                offset=start,
                length=length,
            )


def _delimiter(content_type: str) -> bytes:
    """The body's delimiter bytes, from the header's ``boundary`` parameter."""
    match = _BOUNDARY.search(content_type)
    if match is None:
        raise ValueError("multipart body has no boundary in its Content-Type")
    return b"--" + match.group(1).encode("utf-8")


def _scan(stream: ReadableBody, needle: bytes) -> int | None:
    """Find *needle* at or after the stream's position, leaving it past it.

    Reads the stream in ``_SCAN_CHUNK`` steps and keeps only the tail that
    could still hold a needle split across two reads, so a boundary in the
    middle of a 200 MiB part is found without holding the part.

    Returns:
        The needle's absolute offset, or ``None`` at end of stream.
    """
    keep = len(needle) - 1
    tail = b""
    while True:
        chunk = stream.read(_SCAN_CHUNK)
        data = tail + chunk
        found = data.find(needle)
        if found >= 0:
            start = stream.tell() - len(data) + found
            stream.seek(start + len(needle))
            return start
        if not chunk:
            return None
        tail = data[-keep:] if keep else b""


def _read_header_block(stream: _SeekableBody) -> bytes:
    """Read one part's headers up to and including the blank line."""
    lines: list[bytes] = []
    total = 0
    while True:
        line = stream.readline(_HEADER_LIMIT)
        total += len(line)
        if total > _HEADER_LIMIT:
            raise ValueError("a multipart part's headers are too long")
        if not line:
            raise ValueError("a multipart part ends inside its headers")
        if line in (b"\r\n", b"\n"):
            return b"".join(lines)
        lines.append(line)


def parse_multipart(body: bytes, content_type: str) -> dict[str, FormPart]:
    """Parse *body* into its parts, keyed by form field name.

    Args:
        body: The raw request body.
        content_type: The request's ``Content-Type`` header, whose
            ``boundary`` parameter names the delimiter.

    Returns:
        Field name → part.  A repeated field name keeps the last part, which
        is what a form sends when a value is overridden.

    Raises:
        ValueError: the header carries no boundary, or the body does not hold
            a well-formed part.
    """
    delimiter = _delimiter(content_type)
    parts: dict[str, FormPart] = {}
    for chunk in body.split(delimiter):
        if not chunk or chunk in (b"--", b"--\r\n", b"\r\n"):
            continue
        # Every part starts right after the delimiter with CRLF; the closing
        # delimiter is followed only by "--".
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        head, separator, data = chunk.partition(b"\r\n\r\n")
        if not separator:
            continue
        part = _parse_part(head, data)
        if part is not None:
            parts[part.name] = part
    return parts


def _parse_part(head: bytes, data: bytes) -> FormPart | None:
    """One part's headers and bytes, or ``None`` when it names no field."""
    parsed = _parse_headers(head)
    if parsed is None:
        return None
    name, filename, content_type = parsed
    # The CRLF before the next delimiter belongs to the delimiter, not the data.
    if data.endswith(b"\r\n"):
        data = data[:-2]
    return FormPart(name=name, filename=filename, content_type=content_type, data=data)


def _parse_headers(head: bytes) -> tuple[str, str | None, str | None] | None:
    """A part's ``(field name, filename, content type)``, or ``None``."""
    name: str | None = None
    filename: str | None = None
    content_type: str | None = None
    for line in head.decode("utf-8", "replace").split("\r\n"):
        lowered = line.lower()
        if lowered.startswith("content-disposition:"):
            if (found := _DISPOSITION_NAME.search(line)) is not None:
                name = found.group(1)
            if (found := _DISPOSITION_FILENAME.search(line)) is not None:
                filename = found.group(1)
        elif lowered.startswith("content-type:"):
            content_type = line.split(":", 1)[1].strip()
    if name is None:
        return None
    return name, filename, content_type


def encode_multipart(
    fields: Mapping[str, str],
    *,
    file_field: str,
    filename: str,
    file_bytes: bytes,
    file_content_type: str = "application/jsonl",
    boundary: str,
) -> tuple[bytes, str]:
    """Build the multipart body an OpenAI Files upload expects.

    Args:
        fields: Plain text fields (``purpose``).
        file_field: The form field name of the file part (``file``).
        filename: The filename to declare.
        file_bytes: The file's bytes.
        file_content_type: The file part's ``Content-Type``.
        boundary: The delimiter; the caller renders it into the header.

    Returns:
        ``(body, content_type_header)``.
    """
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    chunks.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; '
        f'filename="{filename}"\r\n'
        f"Content-Type: {file_content_type}\r\n\r\n".encode()
        + file_bytes
        + b"\r\n"
    )
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


__all__ = [
    "FormPart",
    "PartSpan",
    "encode_multipart",
    "iter_part_spans",
    "parse_multipart",
]
