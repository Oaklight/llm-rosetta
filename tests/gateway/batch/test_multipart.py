"""Reading and building multipart bodies for the cross-dialect batch (#1509 B4)."""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.batch.multipart import (
    encode_multipart,
    parse_multipart,
)


def _body(
    *, boundary: str = "X-BOUNDARY", file_line: bytes = b'{"custom_id": "a"}'
) -> bytes:
    head = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        "batch\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="input.jsonl"\r\n'
        "Content-Type: application/jsonl\r\n\r\n"
    ).encode()
    return head + file_line + b"\r\n" + f"--{boundary}--\r\n".encode()


class TestParse:
    def test_the_fields_and_the_file_are_read(self) -> None:
        parts = parse_multipart(_body(), "multipart/form-data; boundary=X-BOUNDARY")

        assert set(parts) == {"purpose", "file"}
        assert parts["purpose"].data == b"batch"
        assert parts["file"].filename == "input.jsonl"
        assert parts["file"].content_type == "application/jsonl"
        assert parts["file"].data == b'{"custom_id": "a"}'

    def test_a_quoted_boundary_is_accepted(self) -> None:
        parts = parse_multipart(_body(), 'multipart/form-data; boundary="X-BOUNDARY"')

        assert parts["purpose"].data == b"batch"

    def test_binary_content_keeps_every_byte(self) -> None:
        payload = bytes(range(256))

        parts = parse_multipart(
            _body(file_line=payload), "multipart/form-data; boundary=X-BOUNDARY"
        )

        assert parts["file"].data == payload

    def test_a_missing_boundary_is_refused(self) -> None:
        with pytest.raises(ValueError, match="boundary"):
            parse_multipart(_body(), "multipart/form-data")

    def test_a_part_without_a_name_is_skipped(self) -> None:
        body = (
            b"--B\r\nContent-Type: text/plain\r\n\r\nignored\r\n"
            b'--B\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
            b"--B--\r\n"
        )

        parts = parse_multipart(body, "multipart/form-data; boundary=B")

        assert set(parts) == {"purpose"}


class TestEncode:
    def test_the_encoder_round_trips_through_the_parser(self) -> None:
        body, content_type = encode_multipart(
            {"purpose": "batch"},
            file_field="file",
            filename="converted.jsonl",
            file_bytes=b'{"key": 1}\n',
            boundary="B2",
        )

        parts = parse_multipart(body, content_type)

        assert content_type == "multipart/form-data; boundary=B2"
        assert parts["purpose"].data == b"batch"
        assert parts["file"].filename == "converted.jsonl"
        assert parts["file"].data == b'{"key": 1}\n'
