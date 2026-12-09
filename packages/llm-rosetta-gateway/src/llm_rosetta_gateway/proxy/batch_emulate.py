"""Emulated batch: run a client's batch on an upstream with no batch API (B5).

A provider whose shim declares ``batch: {dialect: emulated}`` has no bulk
endpoint, so the gateway executes the items itself.  Each item is the client's
own request, run through the *same* pipeline a chat request takes
(``selection_context`` → ``resolve`` → ``handle_non_streaming``), which keeps
conversion, key rotation, auth and rate-limit classification in one place.

This module holds what the execution adds: the client-format wire body of an
item, the usage a client-format answer reports, the normalized state a set of
item outcomes adds up to, and one item's run.  The container rendering is
core's (``ir_to_batch_results``), as it is on the native paths.
"""

from __future__ import annotations

import json
import logging
from typing import Any, cast

from llm_rosetta.api import BatchItemError, BatchJobState, ProviderType

from ..jobs.model import (
    JOB_CANCELLED,
    JOB_FAILED,
    JOB_QUEUED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
)
from ..transport import MissingLaneTransport, resolver_for_app
from .batch_surfaces import is_file_surface_format
from .prepare import extract_model

logger = logging.getLogger(__name__)

#: The jobs-subsystem kind an emulated batch runs as.
EMULATE_KIND = "batch.emulate"

#: A client body that came back in a shape the batch cannot use.
STATUS_CLIENT_ERROR = 400


def wire_bodies(
    client_format: str, container: Any, *, model: str = ""
) -> list[dict[str, Any]]:
    """The client-format wire body of every item in an *inline* container.

    The file surface (``chat_completions`` / ``open_responses``) arrives as
    JSONL, so its bodies are :func:`line_bodies` of the upload instead.

    Args:
        client_format: ``messages`` or ``google_generate``.
        container: The parsed create body.
        model: The model a per-item body does not carry.  Gemini names its
            model once for the whole batch (in the path), so each item body
            needs it before the pipeline can route the run.

    Returns:
        The bodies, in the container's order.

    Raises:
        ValueError: The container is not the shape the format documents.
    """
    if client_format == "messages":
        entries = container.get("requests", [])
        return [dict(entry.get("params") or {}) for entry in entries]
    if client_format == "google_generate":
        batch = container.get("batch") or {}
        config = batch.get("input_config") or batch.get("inputConfig") or {}
        requests = config.get("requests") or {}
        entries = requests.get("requests", []) if isinstance(requests, dict) else []
        out: list[dict[str, Any]] = []
        for entry in entries:
            body = entry.get("request", entry)
            item = dict(body) if isinstance(body, dict) else {}
            if model:
                item.setdefault("model", model)
            out.append(item)
        return out
    raise ValueError(f"{client_format!r} has no inline batch container")


def line_bodies(text: str) -> list[dict[str, Any]]:
    """The request body of every line in an OpenAI-shaped JSONL upload."""
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parsed = json.loads(line)
        body = parsed.get("body") if isinstance(parsed, dict) else None
        out.append(dict(body) if isinstance(body, dict) else {})
    return out


def item_usage(client_format: str, body: dict[str, Any]) -> dict[str, Any] | None:
    """The usage a client-format answer reports, in neutral token keys."""
    if client_format == "chat_completions":
        raw = body.get("usage")
        if not isinstance(raw, dict):
            return None
        return {
            "input_tokens": int(raw.get("prompt_tokens") or 0),
            "output_tokens": int(raw.get("completion_tokens") or 0),
            "total_tokens": int(raw.get("total_tokens") or 0),
        }
    if client_format == "open_responses":
        raw = body.get("usage")
        if not isinstance(raw, dict):
            return None
        return {
            "input_tokens": int(raw.get("input_tokens") or 0),
            "output_tokens": int(raw.get("output_tokens") or 0),
            "total_tokens": int(raw.get("total_tokens") or 0),
        }
    if client_format == "messages":
        raw = body.get("usage")
        if not isinstance(raw, dict):
            return None
        return {
            "input_tokens": int(raw.get("input_tokens") or 0),
            "output_tokens": int(raw.get("output_tokens") or 0),
            "total_tokens": int(raw.get("input_tokens") or 0)
            + int(raw.get("output_tokens") or 0),
        }
    if client_format == "google_generate":
        raw = body.get("usageMetadata")
        if not isinstance(raw, dict):
            return None
        return {
            "input_tokens": int(raw.get("promptTokenCount") or 0),
            "output_tokens": int(raw.get("candidatesTokenCount") or 0),
            "total_tokens": int(raw.get("totalTokenCount") or 0),
        }
    return None


def item_error(
    status_code: int, text: str, *, retryable: bool = False
) -> BatchItemError:
    """The normalized error an item's failed run reports.

    The body is already the client's own error envelope (the pipeline built
    it), so its message and code are passed through; a body that is not one
    falls back to the status line.
    """
    code = str(status_code)
    message = text.strip() or f"upstream status {status_code}"
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or message)
            key = err.get("code") or err.get("type")
            if key:
                code = str(key)
        elif isinstance(err, str) and err:
            message = err
    error: BatchItemError = {"code": code, "message": message}
    if retryable:
        error["retryable"] = True
    return error


def retryable_status(status_code: int) -> bool:
    """Whether another attempt is worth making: throttling or a server fault."""
    return status_code == 429 or status_code >= 500


async def run_item(
    app: Any, client_format: str, body: dict[str, Any]
) -> tuple[int, dict[str, Any] | None, str]:
    """Run one item through the ordinary chat pipeline.

    Args:
        app: The serving app (its transport and config).
        client_format: The client's wire format, which is the pipeline's
            source format.
        body: The client's own request body.

    Returns:
        ``(status_code, response_body, text)``.  A success carries the
        client-format response; a refusal carries no body and the upstream's
        (or the pipeline's) text.
    """
    from ..proxy.engine import handle_non_streaming

    config = app.gateway_config
    model = extract_model(cast(ProviderType, client_format), body)
    if not isinstance(model, str) or not model:
        return STATUS_CLIENT_ERROR, None, "the item names no model"
    ctx = config.selection_context(model, client_format)
    try:
        route, pinfo = config.resolve(ctx)
    except Exception as exc:  # noqa: BLE001 - a refusal is this item's answer
        return STATUS_CLIENT_ERROR, None, str(exc)
    try:
        transport = resolver_for_app(app).for_provider(pinfo)
    except MissingLaneTransport as exc:
        return 503, None, str(exc)
    try:
        response, _profile = await handle_non_streaming(
            route,
            pinfo,
            body,
            transport=transport,
            selection=ctx,
            config=config,
        )
    except Exception as exc:  # noqa: BLE001 - one item must not end the job
        logger.debug("emulated batch item raised", exc_info=True)
        return 502, None, str(exc)
    raw = response.body or b""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    if response.status_code >= 400:
        return response.status_code, None, text
    try:
        parsed = json.loads(text)
    except ValueError:
        return 502, None, text
    if not isinstance(parsed, dict):
        return 502, None, text
    return response.status_code, parsed, text


def job_state(
    status: str,
    counts: dict[str, int],
    *,
    expired: bool = False,
) -> BatchJobState:
    """The normalized state a job's own status and its item counts add up to.

    ``partially_completed`` is derived here the way the read paths derive it:
    some items finished and some did not.  A cancelled job is cancelled even
    when no item was reached, because the client asked for that answer.
    """
    if status == JOB_CANCELLED:
        return "cancelled"
    if status in (JOB_QUEUED, JOB_RUNNING):
        return "queued" if status == JOB_QUEUED else "running"
    succeeded = counts.get("succeeded", 0)
    failed = counts.get("errored", 0)
    canceled = counts.get("canceled", 0)
    expired_count = counts.get("expired", 0)
    unfinished = canceled + expired_count
    if expired or (expired_count and not succeeded):
        return "expired"
    if status == JOB_FAILED:
        return "failed"
    if succeeded and (failed or unfinished):
        return "partially_completed"
    if not succeeded and (failed or unfinished):
        return "failed"
    if status == JOB_SUCCEEDED:
        return "completed"
    return "running"


def normalized_counts(counts: dict[str, int]) -> dict[str, int]:
    """Item counts in the IR vocabulary the renderers read."""
    return {
        "total": counts.get("total", 0),
        "succeeded": counts.get("succeeded", 0),
        "errored": counts.get("errored", 0),
        "cancelled": counts.get("canceled", 0),
        "expired": counts.get("expired", 0),
        "processing": counts.get("pending", 0) + counts.get("running", 0),
    }


#: The error code each unfinished outcome reports in an OpenAI result line.
_OPENAI_ERROR_CODES: dict[str, str] = {
    "canceled": "batch_cancelled",
    "expired": "batch_expired",
}


def result_container(client_format: str, items: list[Any]) -> Any:
    """The client dialect's result container for stored emulated items.

    Built in the shape the dialect's own results arrive in, then read back
    through the codec (:func:`llm_rosetta.api.batch_results_to_ir`), so an
    item's client body becomes an IR response exactly the way a native
    result does — there is no second renderer here.

    Args:
        client_format: The client's wire format.
        items: :class:`~llm_rosetta_gateway.batch.items.EmulatedItem` values,
            in submission order.
    """
    if is_file_surface_format(client_format):
        lines: list[dict[str, Any]] = []
        for item in items:
            if item.state == "succeeded" and item.response is not None:
                lines.append(
                    {
                        "id": item.client_ref,
                        "custom_id": item.client_ref,
                        "response": {
                            "status_code": 200,
                            "request_id": "",
                            "body": item.response,
                        },
                        "error": None,
                    }
                )
            else:
                error = _wire_error(item)
                lines.append(
                    {
                        "id": item.client_ref,
                        "custom_id": item.client_ref,
                        "response": None,
                        "error": {
                            "code": _OPENAI_ERROR_CODES.get(item.state, error["code"]),
                            "message": error["message"],
                        },
                    }
                )
        return lines
    if client_format == "messages":
        lines = []
        for item in items:
            if item.state == "succeeded" and item.response is not None:
                lines.append(
                    {
                        "custom_id": item.client_ref,
                        "result": {"type": "succeeded", "message": item.response},
                    }
                )
            elif item.state in ("canceled", "expired"):
                lines.append(
                    {"custom_id": item.client_ref, "result": {"type": item.state}}
                )
            else:
                lines.append(
                    {
                        "custom_id": item.client_ref,
                        "result": {"type": "errored", "error": _wire_error(item)},
                    }
                )
        return lines
    if client_format == "google_generate":
        entries: list[dict[str, Any]] = []
        for item in items:
            if item.state == "succeeded" and item.response is not None:
                entries.append({"response": item.response})
            else:
                entries.append({"error": _wire_error(item)})
        return entries
    raise ValueError(f"{client_format!r} has no batch result container")


def _wire_error(item: Any) -> dict[str, Any]:
    """An item's stored error, or the one its unfinished state implies."""
    if item.error is not None:
        return {
            "code": str(item.error.get("code") or "error"),
            "message": str(item.error.get("message") or ""),
        }
    if item.state == "canceled":
        return {"code": "canceled", "message": "the batch was cancelled"}
    if item.state == "expired":
        return {"code": "expired", "message": "the batch's window passed"}
    return {"code": "error", "message": "the item did not run"}


__all__ = [
    "EMULATE_KIND",
    "STATUS_CLIENT_ERROR",
    "item_error",
    "item_usage",
    "job_state",
    "line_bodies",
    "normalized_counts",
    "result_container",
    "retryable_status",
    "run_item",
    "wire_bodies",
]
