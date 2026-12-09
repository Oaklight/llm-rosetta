"""The shared passthrough relay used by the non-conversion routes."""

from __future__ import annotations

import json

from llm_rosetta_gateway.proxy import relay_response
from llm_rosetta_gateway.transport._base import UpstreamResponse


def test_raw_bytes_are_relayed_unchanged() -> None:
    """A normal answer keeps its exact bytes and JSON content type."""
    raw = b'{"input_tokens": 7}'

    response = relay_response(UpstreamResponse(200, {"input_tokens": 7}, raw), "rid")

    assert response.status_code == 200
    assert response.body == raw
    assert response.headers["Content-Type"] == "application/json"
    assert response.headers["x-request-id"] == "rid"
    assert response.headers["x-rosetta-conversion"] == "passthrough"


def test_a_body_without_raw_bytes_is_serialized() -> None:
    """A lane that fills ``body`` but leaves ``raw_content`` empty is served."""
    response = relay_response(UpstreamResponse(200, {"input_tokens": 42}, b""), "rid")

    assert json.loads(response.body) == {"input_tokens": 42}
    assert response.headers["Content-Type"] == "application/json"
    assert response.headers["x-rosetta-conversion"] == "passthrough"


def test_a_body_that_is_not_json_is_relayed_as_text() -> None:
    """An upstream error page is not relabelled as JSON."""
    raw = b"<html>bad gateway</html>"

    response = relay_response(UpstreamResponse(502, None, raw), "rid")

    assert response.status_code == 502
    assert response.body == raw
    assert response.headers["Content-Type"] == "text/plain; charset=utf-8"
    assert response.headers["x-request-id"] == "rid"
    assert response.headers["x-rosetta-conversion"] == "passthrough"


def test_no_body_and_no_bytes_is_an_empty_answer() -> None:
    """An answer with neither a body nor bytes stays empty, not ``{}``."""
    response = relay_response(UpstreamResponse(204, None, b""), "rid")

    assert response.status_code == 204
    assert response.body in (b"", None)
    assert response.headers["x-rosetta-conversion"] == "passthrough"


def test_raw_bytes_win_over_a_differing_parsed_body() -> None:
    """The bytes are what the upstream sent, even when a body was parsed too."""
    raw = b'{"input_tokens": 7}'

    response = relay_response(UpstreamResponse(200, {"input_tokens": 999}, raw), "rid")

    assert response.body == raw
    assert response.headers["Content-Type"] == "application/json"
