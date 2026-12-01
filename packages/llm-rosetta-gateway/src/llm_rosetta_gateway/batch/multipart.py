"""Read a client's ``multipart/form-data`` upload (#1509 B4).

The gateway only ever *receives* multipart on one route — the OpenAI Files
upload a cross-dialect batch starts with — and only needs one part from it,
the file.  A full RFC 7578 implementation would be a dependency in
everything but name; this reads exactly what the batch flow sends: a
boundary, parts with ``Content-Disposition`` and optional ``Content-Type``,
and their bytes.

The same-dialect relay never parses an upload (it forwards the bytes
unchanged); this module exists because a cross-dialect batch has to read the
file the client sent, and the only copy of it is in this body.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

_BOUNDARY = re.compile(r'boundary="?([^";]+)"?')
_DISPOSITION_NAME = re.compile(r'name="([^"]*)"')
_DISPOSITION_FILENAME = re.compile(r'filename="([^"]*)"')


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
    match = _BOUNDARY.search(content_type)
    if match is None:
        raise ValueError("multipart body has no boundary in its Content-Type")
    boundary = match.group(1).encode("utf-8")
    delimiter = b"--" + boundary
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
    # The CRLF before the next delimiter belongs to the delimiter, not the data.
    if data.endswith(b"\r\n"):
        data = data[:-2]
    return FormPart(name=name, filename=filename, content_type=content_type, data=data)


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


__all__ = ["FormPart", "encode_multipart", "parse_multipart"]
