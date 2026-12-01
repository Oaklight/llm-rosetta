"""The ``gemini_file`` codec: one JSONL line per item, keyed by ``key``.

Request line (measured against the Gemini Batch API guide, fetched
2026-11-30): ``{"key": "request-1", "request": GenerateContentRequest}``.
"The user-defined key is used in the response to indicate which output is
the result of which request... the request with the key defined as
`request-1` will have its response annotated with the same key name" — the
guide states the join but not the literal result line, so the result shape
below follows the same flat ``key`` the request line uses rather than the
inline route's nested ``metadata``, and is marked 未验证 (unverified) where it
is inferred rather than quoted:

* success: ``{"key": "request-1", "response": GenerateContentResponse}``
  (unverified: field name ``response``, by analogy with the inline route).
* failure: ``{"key": "request-1", "error": {...}}`` (unverified: both the
  field name and the error's own shape; also accepts ``status``, in case the
  file route uses the ``google.rpc.Status`` shape some Google batch APIs use
  elsewhere).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from llm_rosetta.ir.model import BatchItem, BatchItemError, BatchResultItem

from .._lines import MALFORMED, dump_line, iter_entries
from .._read_error import BatchReadError
from ._gemini_common import read_job, read_request_body, request_body


def read_requests(
    container: Iterable[Any], *, converter: Any, model: str = "", **_: Any
) -> Iterator[BatchItem | BatchReadError]:
    """One ``BatchItem`` per request line, keyed by its own ``key``."""
    for entry in iter_entries(container):
        if entry is MALFORMED:
            yield BatchReadError.of("malformed_line", "the line is not a JSON object")
            continue
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            yield BatchReadError.of("missing_custom_id", "the line has no key")
            continue
        request = entry.get("request")
        if not isinstance(request, Mapping):
            yield BatchReadError.of(
                "missing_request", "the line has no request", client_ref=key
            )
            continue
        try:
            ir_request = read_request_body(converter, request, model=model)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            yield BatchReadError.of("invalid_request", str(exc), client_ref=key)
            continue
        yield BatchItem(client_ref=key, request=ir_request)


def write_requests(
    items: Iterable[BatchItem], *, converter: Any, **_: Any
) -> Iterator[str]:
    """One JSONL line of text per item, in the order given."""
    for item in items:
        yield dump_line(
            {
                "key": item["client_ref"],
                "request": request_body(converter, item["request"]),
            }
        )


def read_results(
    container: Iterable[Any], *, converter: Any, **_: Any
) -> Iterator[BatchResultItem | BatchReadError]:
    """One ``BatchResultItem`` per result line, keyed by its own ``key``."""
    for entry in iter_entries(container):
        if entry is MALFORMED:
            yield BatchReadError.of("malformed_line", "the line is not a JSON object")
            continue
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            yield BatchReadError.of("missing_custom_id", "the line has no key")
            continue
        error = entry.get("error") or entry.get("status")
        response = entry.get("response")
        if error:
            yield BatchResultItem(
                client_ref=key,
                error=BatchItemError(
                    code=str(error.get("code") or "error"),
                    message=str(error.get("message") or ""),
                ),
            )
            continue
        if not isinstance(response, Mapping):
            yield BatchReadError.of(
                "unknown_result_shape",
                "the line has neither response nor error",
                client_ref=key,
            )
            continue
        try:
            ir_response = converter.response_from_provider(dict(response))
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            yield BatchReadError.of("invalid_response", str(exc), client_ref=key)
            continue
        yield BatchResultItem(client_ref=key, response=ir_response)


def write_results(
    results: Iterable[BatchResultItem], *, converter: Any, **_: Any
) -> Iterator[str]:
    """One JSONL line of text per result."""
    for result in results:
        key = result["client_ref"]
        error = result.get("error")
        if error:
            yield dump_line(
                {
                    "key": key,
                    "error": {
                        "code": error.get("code"),
                        "message": error.get("message"),
                    },
                }
            )
            continue
        response = result.get("response")
        yield dump_line(
            {
                "key": key,
                "response": converter.response_to_provider(response)
                if response
                else {},
            }
        )


__all__ = [
    "read_job",
    "read_requests",
    "read_results",
    "write_requests",
    "write_results",
]
