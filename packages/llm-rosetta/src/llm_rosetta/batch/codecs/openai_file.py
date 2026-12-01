"""The ``openai_file`` codec: one JSONL line per item, shared by
``chat_completions`` and ``open_responses``.

Request line (measured against the OpenAI Batch API guide, 2026-11-13):
``{"custom_id", "method": "POST", "url", "body"}``.  Result line: ``{"id",
"custom_id", "response": {"status_code", "request_id", "body"} | null,
"error": {...} | null}`` — the same shape whichever of the two result files
(``output_file_id`` / ``error_file_id``) a line came from, so a caller feeds
both streams through :func:`read_results` without telling them apart first.
"""

from __future__ import annotations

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
from ..job import read_state

#: OpenAI's own field, repeated on every line.
_METHOD = "POST"


def read_requests(
    container: Iterable[Any], *, converter: Any, **_: Any
) -> Iterator[BatchItem | BatchReadError]:
    """One ``BatchItem`` per request line, or a read error for a bad one."""
    for entry in iter_entries(container):
        if entry is MALFORMED:
            yield BatchReadError.of("malformed_line", "the line is not a JSON object")
            continue
        custom_id = entry.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            yield BatchReadError.of("missing_custom_id", "the line has no custom_id")
            continue
        body = entry.get("body")
        if not isinstance(body, Mapping):
            yield BatchReadError.of(
                "missing_body", "the line has no body", client_ref=custom_id
            )
            continue
        try:
            ir_request = converter.request_from_provider(dict(body))
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            yield BatchReadError.of("invalid_request", str(exc), client_ref=custom_id)
            continue
        yield BatchItem(client_ref=custom_id, request=ir_request)


def write_requests(
    items: Iterable[BatchItem],
    *,
    converter: Any,
    endpoint: str,
    **_: Any,
) -> Iterator[str]:
    """One JSONL line of text per item, in the order given."""
    for item in items:
        body, _warnings = converter.request_to_provider(item["request"])
        yield dump_line(
            {
                "custom_id": item["client_ref"],
                "method": _METHOD,
                "url": endpoint,
                "body": body,
            }
        )


def read_results(
    container: Iterable[Any], *, converter: Any, **_: Any
) -> Iterator[BatchResultItem | BatchReadError]:
    """One ``BatchResultItem`` per result line, from either result file."""
    for entry in iter_entries(container):
        if entry is MALFORMED:
            yield BatchReadError.of("malformed_line", "the line is not a JSON object")
            continue
        custom_id = entry.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            yield BatchReadError.of("missing_custom_id", "the line has no custom_id")
            continue
        error = entry.get("error")
        response = entry.get("response")
        if error:
            yield BatchResultItem(
                client_ref=custom_id,
                error=BatchItemError(
                    code=str((error or {}).get("code") or "error"),
                    message=str((error or {}).get("message") or ""),
                ),
            )
            continue
        if not isinstance(response, Mapping):
            yield BatchReadError.of(
                "unknown_result_shape",
                "the line has neither response nor error",
                client_ref=custom_id,
            )
            continue
        status_code = response.get("status_code")
        body = response.get("body")
        if (
            not isinstance(status_code, int)
            or status_code >= 400
            or not isinstance(body, Mapping)
        ):
            yield BatchResultItem(
                client_ref=custom_id,
                error=BatchItemError(
                    code=str(status_code or "error"),
                    message="the request failed upstream",
                    retryable=isinstance(status_code, int) and status_code >= 500,
                ),
            )
            continue
        try:
            ir_response = converter.response_from_provider(dict(body))
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            yield BatchReadError.of("invalid_response", str(exc), client_ref=custom_id)
            continue
        yield BatchResultItem(client_ref=custom_id, response=ir_response)


def write_results(
    results: Iterable[BatchResultItem],
    *,
    converter: Any,
    **_: Any,
) -> Iterator[str]:
    """One JSONL line of text per result, success or error alike."""
    for result in results:
        custom_id = result["client_ref"]
        error = result.get("error")
        if error:
            yield dump_line(
                {
                    "id": f"batch_req_{custom_id}",
                    "custom_id": custom_id,
                    "response": None,
                    "error": {
                        "code": error.get("code"),
                        "message": error.get("message"),
                    },
                }
            )
            continue
        response = result.get("response")
        body = converter.response_to_provider(response) if response else {}
        yield dump_line(
            {
                "id": f"batch_req_{custom_id}",
                "custom_id": custom_id,
                "response": {
                    "status_code": 200,
                    "request_id": f"req_{custom_id}",
                    "body": body,
                },
                "error": None,
            }
        )


__all__ = [
    "read_job",
    "read_requests",
    "read_results",
    "write_requests",
    "write_results",
]


def read_job(body: Mapping[str, Any], *, spec: BatchSpec) -> BatchJob:
    """Read an OpenAI batch object as the IR job envelope.

    The envelope only: OpenAI publishes results as two files named on the
    object (``output_file_id`` / ``error_file_id``), never on the object
    itself, so ``results`` is not set here.

    Args:
        body: The parsed batch object.
        spec: The ``openai_file`` record, for the state vocabulary.

    Returns:
        The normalized job.

    Raises:
        ValueError: the object has no ``id`` or ``status``, or its ``status``
            is not one OpenAI publishes.
    """
    job_id = body.get("id")
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("the batch object has no id")
    status = body.get("status")
    if not isinstance(status, str) or not status:
        raise ValueError(f"batch {job_id!r} has no status")
    job: BatchJob = {"id": job_id, "state": read_state(spec, status), "mode": "native"}
    raw_counts = body.get("request_counts")
    if isinstance(raw_counts, Mapping):
        counts: BatchItemCounts = {}
        if isinstance(value := raw_counts.get("total"), int):
            counts["total"] = value
        if isinstance(value := raw_counts.get("completed"), int):
            counts["succeeded"] = value
        if isinstance(value := raw_counts.get("failed"), int):
            counts["errored"] = value
        if counts:
            job["counts"] = counts
    if isinstance(value := body.get("created_at"), int):
        job["created_at"] = value
    if isinstance(value := body.get("expires_at"), int):
        job["expires_at"] = value
    return job
