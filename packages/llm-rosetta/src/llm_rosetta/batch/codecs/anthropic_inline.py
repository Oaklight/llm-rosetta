"""The ``anthropic_inline`` codec: one inline create body, one JSONL result stream.

Measured against the Anthropic Message Batches API reference (2026-11-30):
the create body is ``{"requests": [{"custom_id", "params"}]}`` — one JSON
document, never a file — and results are ``.jsonl`` at ``results_url``, one
``MessageBatchIndividualResponse`` per line: ``{"custom_id", "result":
{"type": "succeeded", "message": ...} | {"type": "errored", "error":
{"type": "error", "error": {"type", "message"}}} | {"type": "canceled"} |
{"type": "expired"}}``.

``custom_id`` must match ``^[A-Za-z0-9_-]{1,64}$``; :func:`write_requests`
refuses one that does not, rather than let Anthropic's own 400 be the first
place the client hears about it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from llm_rosetta.formats.batch import BatchSpec
from llm_rosetta.ir.model import (
    BatchItem,
    BatchItemCounts,
    BatchItemError,
    BatchJob,
    BatchResultItem,
)

from .._lines import MALFORMED, dump_line, iter_entries
from .._read_error import BatchReadError
from .._time import epoch_seconds
from ..job import read_state

#: Anthropic's own constraint on ``custom_id`` (the Message Batches API
#: reference, 2026-11-30).
CUSTOM_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: A result whose request simply did not get to run — not an error of its
#: own, but not a response either.
_TERMINAL_WITHOUT_RESPONSE = {
    "canceled": ("canceled", "the request was canceled", False),
    "expired": ("expired", "the request expired before it ran", True),
}


def read_requests(
    container: Mapping[str, Any], *, converter: Any, **_: Any
) -> Iterator[BatchItem | BatchReadError]:
    """One ``BatchItem`` per entry of ``container["requests"]``.

    Args:
        container: The whole create body, ``{"requests": [...]}``.

    Raises:
        ValueError: *container* is not shaped like a create body at all —
            not one item's problem, the whole call's.
    """
    requests = container.get("requests") if isinstance(container, Mapping) else None
    if not isinstance(requests, list):
        raise ValueError(
            'an anthropic_inline request container must be {"requests": [...]}'
        )
    for entry in requests:
        if not isinstance(entry, Mapping):
            yield BatchReadError.of("malformed_line", "the entry is not a JSON object")
            continue
        custom_id = entry.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            yield BatchReadError.of("missing_custom_id", "the entry has no custom_id")
            continue
        params = entry.get("params")
        if not isinstance(params, Mapping):
            yield BatchReadError.of(
                "missing_params", "the entry has no params", client_ref=custom_id
            )
            continue
        try:
            ir_request = converter.request_from_provider(dict(params))
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            yield BatchReadError.of("invalid_request", str(exc), client_ref=custom_id)
            continue
        yield BatchItem(client_ref=custom_id, request=ir_request)


def write_requests(
    items: Iterable[BatchItem], *, converter: Any, **_: Any
) -> dict[str, Any]:
    """The whole create body, ``{"requests": [...]}``.

    Raises:
        ValueError: an item's ``client_ref`` does not match
            :data:`CUSTOM_ID_PATTERN`.
    """
    requests: list[dict[str, Any]] = []
    for item in items:
        custom_id = item["client_ref"]
        if not CUSTOM_ID_PATTERN.fullmatch(custom_id):
            raise ValueError(
                f"custom_id {custom_id!r} does not match "
                f"{CUSTOM_ID_PATTERN.pattern!r}, which Anthropic requires"
            )
        params, _warnings = converter.request_to_provider(item["request"])
        requests.append({"custom_id": custom_id, "params": params})
    return {"requests": requests}


def read_results(
    container: Iterable[Any], *, converter: Any, **_: Any
) -> Iterator[BatchResultItem | BatchReadError]:
    """One ``BatchResultItem`` per line of the results JSONL stream."""
    for entry in iter_entries(container):
        if entry is MALFORMED:
            yield BatchReadError.of("malformed_line", "the line is not a JSON object")
            continue
        custom_id = entry.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            yield BatchReadError.of("missing_custom_id", "the line has no custom_id")
            continue
        result = entry.get("result")
        if not isinstance(result, Mapping):
            yield BatchReadError.of(
                "missing_result", "the line has no result", client_ref=custom_id
            )
            continue
        kind = result.get("type")
        if kind == "succeeded":
            message = result.get("message")
            if not isinstance(message, Mapping):
                yield BatchReadError.of(
                    "missing_message",
                    "a succeeded result has no message",
                    client_ref=custom_id,
                )
                continue
            try:
                ir_response = converter.response_from_provider(dict(message))
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                yield BatchReadError.of(
                    "invalid_response", str(exc), client_ref=custom_id
                )
                continue
            yield BatchResultItem(client_ref=custom_id, response=ir_response)
        elif kind == "errored":
            inner = _inner_error(result.get("error"))
            yield BatchResultItem(
                client_ref=custom_id,
                error=BatchItemError(
                    code=inner.get("type", "error"),
                    message=inner.get("message", ""),
                    retryable=inner.get("type")
                    in ("rate_limit_error", "overloaded_error", "timeout_error"),
                ),
            )
        elif kind in _TERMINAL_WITHOUT_RESPONSE:
            code, message, retryable = _TERMINAL_WITHOUT_RESPONSE[kind]
            yield BatchResultItem(
                client_ref=custom_id,
                error=BatchItemError(code=code, message=message, retryable=retryable),
            )
        else:
            yield BatchReadError.of(
                "unknown_result_type",
                f"result.type {kind!r} is not recognized",
                client_ref=custom_id,
            )


def _inner_error(error: Any) -> dict[str, Any]:
    """The ``ErrorObject`` inside Anthropic's ``{"type":"error","error":{...}}``."""
    if isinstance(error, Mapping) and isinstance(error.get("error"), Mapping):
        return dict(error["error"])
    return dict(error) if isinstance(error, Mapping) else {}


def write_results(
    results: Iterable[BatchResultItem], *, converter: Any, **_: Any
) -> Iterator[str]:
    """One JSONL line of text per result."""
    for result in results:
        custom_id = result["client_ref"]
        error = result.get("error")
        response = result.get("response")
        if error and error.get("code") in _TERMINAL_WITHOUT_RESPONSE:
            yield dump_line({"custom_id": custom_id, "result": {"type": error["code"]}})
            continue
        if error:
            yield dump_line(
                {
                    "custom_id": custom_id,
                    "result": {
                        "type": "errored",
                        "error": {
                            "type": "error",
                            "error": {
                                "type": error.get("code", "api_error"),
                                "message": error.get("message", ""),
                            },
                        },
                    },
                }
            )
            continue
        message = converter.response_to_provider(response) if response else {}
        yield dump_line(
            {
                "custom_id": custom_id,
                "result": {"type": "succeeded", "message": message},
            }
        )


__all__ = [
    "CUSTOM_ID_PATTERN",
    "read_job",
    "read_requests",
    "read_results",
    "write_requests",
    "write_results",
]


def read_job(body: Mapping[str, Any], *, spec: BatchSpec) -> BatchJob:
    """Read an Anthropic message-batch object as the IR job envelope.

    The envelope only: results are served from ``results_url`` once the batch
    ends, never on the object itself.

    Args:
        body: The parsed message-batch object.
        spec: The ``anthropic_inline`` record, for the state vocabulary.

    Returns:
        The normalized job.

    Raises:
        ValueError: the object has no ``id`` or ``processing_status``, or the
            status is not one Anthropic publishes.
    """
    job_id = body.get("id")
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("the message batch object has no id")
    status = body.get("processing_status")
    if not isinstance(status, str) or not status:
        raise ValueError(f"message batch {job_id!r} has no processing_status")
    job: BatchJob = {"id": job_id, "state": read_state(spec, status), "mode": "native"}
    raw_counts = body.get("request_counts")
    if isinstance(raw_counts, Mapping):
        counts: BatchItemCounts = {}
        if isinstance(value := raw_counts.get("processing"), int):
            counts["processing"] = value
        if isinstance(value := raw_counts.get("succeeded"), int):
            counts["succeeded"] = value
        if isinstance(value := raw_counts.get("errored"), int):
            counts["errored"] = value
        if isinstance(value := raw_counts.get("canceled"), int):
            counts["cancelled"] = value
        if isinstance(value := raw_counts.get("expired"), int):
            counts["expired"] = value
        if counts:
            job["counts"] = counts
    if (created := epoch_seconds(body.get("created_at"))) is not None:
        job["created_at"] = created
    if (expires := epoch_seconds(body.get("expires_at"))) is not None:
        job["expires_at"] = expires
    return job
