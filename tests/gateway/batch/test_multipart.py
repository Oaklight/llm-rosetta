"""Reading and building multipart bodies for the cross-dialect batch (#1509 B4)."""

from __future__ import annotations

import io

import pytest

from llm_rosetta_gateway.batch.multipart import (
    PartSpan,
    encode_multipart,
    iter_part_spans,
    parse_multipart,
)


def _head(boundary: str = "X-BOUNDARY") -> bytes:
    return (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        "batch\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="input.jsonl"\r\n'
        "Content-Type: application/jsonl\r\n\r\n"
    ).encode()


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


# ---------------------------------------------------------------------------
# The streaming reader (#1931): byte ranges instead of part bytes
# ---------------------------------------------------------------------------


def _span_body(file_bytes: bytes, boundary: str = "X-BOUNDARY") -> bytes:
    return _head(boundary) + file_bytes + b"\r\n" + f"--{boundary}--\r\n".encode()


def _spans(body: bytes, boundary: str = "X-BOUNDARY") -> dict[str, PartSpan]:
    reader = iter_part_spans(
        io.BytesIO(body), f"multipart/form-data; boundary={boundary}"
    )
    return {span.name: span for span in reader}


class TestSpans:
    def test_the_spans_carry_the_same_parts_as_the_byte_reader(self) -> None:
        body = _body()
        parts = parse_multipart(body, "multipart/form-data; boundary=X-BOUNDARY")

        spans = _spans(body)

        assert set(spans) == set(parts)
        for name, span in spans.items():
            start = span.offset
            assert body[start : start + span.length] == parts[name].data
            assert span.filename == parts[name].filename
            assert span.content_type == parts[name].content_type

    def test_binary_content_across_several_read_steps_keeps_every_byte(self) -> None:
        payload = bytes(range(256)) * 1024  # 256 KiB, no boundary text inside
        body = _span_body(payload)

        span = _spans(body)["file"]

        assert body[span.offset : span.offset + span.length] == payload

    def test_a_delimiter_split_across_two_read_steps_is_found(self) -> None:
        boundary = "X-BOUNDARY"
        head = _head(boundary)
        # The "\n--" that ends the file part starts three bytes before the
        # reader's 64 KiB step, so it straddles two reads.
        needle_start = 64 * 1024 - 3
        payload = b"x" * (needle_start - len(head))
        body = _span_body(payload, boundary)

        span = _spans(body, boundary)["file"]

        assert body[span.offset : span.offset + span.length] == payload

    def test_an_empty_part_is_zero_bytes(self) -> None:
        body = (
            b'--B\r\nContent-Disposition: form-data; name="file"; '
            b'filename="e"\r\n\r\n\r\n--B--\r\n'
        )

        assert _spans(body, "B")["file"].length == 0

    def test_a_missing_boundary_is_refused(self) -> None:
        with pytest.raises(ValueError, match="boundary"):
            list(iter_part_spans(io.BytesIO(_body()), "multipart/form-data"))

    def test_a_body_without_its_first_boundary_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no boundary"):
            list(
                iter_part_spans(
                    io.BytesIO(b"not a multipart body"),
                    "multipart/form-data; boundary=X-BOUNDARY",
                )
            )

    def test_an_unterminated_part_is_refused(self) -> None:
        reader = iter_part_spans(
            io.BytesIO(_head() + b"no closing delimiter"),
            "multipart/form-data; boundary=X-BOUNDARY",
        )
        with pytest.raises(ValueError, match="closing boundary"):
            list(reader)
