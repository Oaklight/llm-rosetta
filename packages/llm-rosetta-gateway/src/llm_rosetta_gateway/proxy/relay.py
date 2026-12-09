"""Relay an upstream answer to the client unchanged.

Four routes forward a request without converting it and return the upstream's
answer as their own: token counting, context compaction, the native batch
surface, and a typed refusal.  They must agree on the bytes, the inferred
content type and the headers that mark the answer unconverted, so the relay
lives here once instead of in each caller.
"""

from __future__ import annotations

import json
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import Response


def relay_response(resp: Any, request_id: str) -> Response:
    """Return an upstream answer as the client's, unchanged.

    The transport hands back the body, not its headers, so the raw bytes are
    preferred: they are byte-for-byte what the upstream sent.  A lane that
    fills ``body`` but leaves ``raw_content`` empty (a capability transport,
    say) would otherwise answer ``{}``, so its parsed body is serialized
    instead.  The content type is inferred from the bytes actually sent: an
    error page the transport could not parse as JSON (an HTML 502 from a
    proxy, say) is not relabelled as JSON.

    Args:
        resp: The upstream response (``status_code``, ``body``,
            ``raw_content``).
        request_id: The client's request id, echoed in ``x-request-id``.

    Returns:
        A response carrying the upstream status, bytes and inferred content
        type, marked ``x-rosetta-conversion: passthrough``.
    """
    raw = resp.raw_content
    if not raw and resp.body is not None:
        raw = json.dumps(resp.body).encode()
    try:
        json.loads(raw or b"")
        content_type = "application/json"
    except ValueError:
        content_type = "text/plain; charset=utf-8"
    response = Response(
        body=raw,
        status_code=resp.status_code,
        content_type=content_type,
    )
    response.headers["x-request-id"] = request_id
    response.headers["x-rosetta-conversion"] = "passthrough"
    return response
