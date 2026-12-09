"""Cross-dialect batch: convert, submit, read back, and render (#1509 B4).

B3 relays a batch to an upstream that speaks the client's own dialect, byte
for byte.  This module answers the other case: the client's items resolve to
a provider that speaks a *different* dialect, so the container is translated
before it is submitted and the answer is translated back.

The conversion is core's, not this module's — ``batch_to_ir`` and
``ir_to_batch`` read and write the containers, ``job_from_provider`` reads the
upstream's job envelope, and ``render_job_state`` / ``render_job_counts``
speak the client's words.  What lives here is the orchestration the gateway
owns: which provider, which dialect, what to upload, where the ids come from,
and how a positional upstream's results get their client keys back.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import quote

from llm_rosetta.api import (
    BatchItem,
    BatchJob,
    BatchResultItem,
    BatchSpec,
    ProviderType,
    batch_results_to_ir,
    batch_spec_for,
    ir_to_batch,
    ir_to_batch_results,
    job_from_provider,
    render_job_counts,
    render_job_state,
)

from ..batch.multipart import encode_multipart
from ..transport.resolver import provider_lane_key
from .batch_relay import (
    ResolvedBatchProvider,
    batch_declaration,
    batch_url,
    files_url,
)
from .batch_surfaces import is_file_surface_format

if TYPE_CHECKING:  # pragma: no cover - typing only
    from llm_rosetta.contracts.shim import BatchDeclaration
    from llm_rosetta_gateway.config import GatewayConfig

#: Why a create could not become a cross-dialect job.  ``same_dialect`` is
#: not an error: it tells the caller to hand the request to B3's relay.
CrossFailure = Literal[
    "same_dialect",
    "unknown_model",
    "multi_provider",
    "unsupported",
    "unknown_provider",
]

#: The OpenAI client surface's two formats, chosen by the create's endpoint.
_OPENAI_ENDPOINTS: dict[str, ProviderType] = {
    "/v1/chat/completions": "chat_completions",
    "/v1/responses": "open_responses",
}

#: The dialects whose results are keyed by position, not by a client id.
_POSITIONAL = frozenset({"gemini_inline", "gemini_file"})

#: States after which a dialect serves results.
BATCH_TERMINAL_STATES = frozenset(
    {"completed", "partially_completed", "cancelled", "expired", "failed"}
)


def openai_client_format(endpoint: Any) -> ProviderType:
    """The client format an OpenAI create's ``endpoint`` names."""
    if isinstance(endpoint, str) and endpoint in _OPENAI_ENDPOINTS:
        return _OPENAI_ENDPOINTS[endpoint]
    return "chat_completions"


@dataclass(frozen=True, slots=True)
class CrossTarget:
    """The upstream a cross-dialect create submits to, and how it speaks.

    Attributes:
        provider: The configured provider's name.
        info: Its runtime resolution (base URL, key ring, transport).
        format: The upstream wire format.
        spec: The format's batch record, or ``None`` for an emulated target
            whose format has no measured batch dialect (``google_interactions``).
        dialect: The batch codec id the shim declares; ``emulated`` means the
            gateway runs the items itself (B5).
        batch: The shim's own declaration.
        upstream_model: The model name the upstream knows, when configured
            under a different name than the client's.
    """

    provider: str
    info: Any
    format: str
    spec: BatchSpec | None
    dialect: str
    batch: BatchDeclaration
    upstream_model: str | None

    def resolved(self) -> ResolvedBatchProvider:
        """The B3 resolution record, for the URL builders."""
        assert self.spec is not None  # a native relay always has one
        return ResolvedBatchProvider(
            self.provider,
            self.info,
            self.spec,
            self.batch,
            upstream_model=self.upstream_model,
        )


@dataclass(frozen=True, slots=True)
class CrossSubmission:
    """What an upstream create answered with.

    Attributes:
        job: The normalized envelope.
        raw: The upstream's own job object, which the results leg still needs
            for the file ids and the ``dest`` it names.
        uploaded_file_id: The upstream file the create uploaded, for a
            file-targeted dialect.
    """

    job: BatchJob
    raw: dict[str, Any]
    uploaded_file_id: str | None


def resolve_cross_target(
    config: GatewayConfig,
    *,
    client_format: str,
    models: list[str],
    explicit_provider: str | None = None,
) -> CrossTarget | CrossFailure:
    """The upstream a client batch's items route to, if it is cross-dialect.

    Args:
        config: The served gateway config.
        client_format: The client's own wire format.
        models: The distinct client models the items named.  One provider for
            all of them, or the batch is refused: splitting changes failure
            and expiry semantics and is not a silent behaviour of B4.
        explicit_provider: A ``?provider=`` override, which may name any
            configured provider with a native batch surface.

    Returns:
        The target, or a failure reason: ``unknown_model`` (a model is not
        configured), ``multi_provider`` (the items route to more than one),
        ``unsupported`` (that provider declares no native batch surface),
        ``unknown_provider`` (the override names none), or ``same_dialect``
        (the target speaks the client's own format, so B3 relays it).
    """
    if explicit_provider is not None:
        if explicit_provider not in config.providers:
            return "unknown_provider"
        provider = explicit_provider
    else:
        names: set[str] = set()
        for model in models:
            route = config.models.get(model)
            if route is None or not route.providers:
                return "unknown_model"
            names.add(route.providers[0].name)
        if len(names) != 1:
            return "multi_provider"
        provider = names.pop()
    upstream_model: str | None = None
    model = models[0] if models else ""
    if model:
        route = config.models.get(model)
        if route is not None and route.providers:
            entry = route.providers[0]
            upstream_model = entry.upstream_model or config.model_upstream_names.get(
                model
            )
    declaration = batch_declaration(config, provider)
    if declaration is None:
        return "unsupported"
    fmt, batch = declaration
    info = config.providers[provider]
    # Native batch relay is an HTTP surface; a process lane has no vendor
    # batch endpoint to dial.  Treat such a target as having no native batch
    # rather than sending it to a placeholder host.
    if batch.dialect != "emulated" and provider_lane_key(info) != "http":
        return "unsupported"
    if batch.dialect != "emulated":
        spec = batch_spec_for("llm", fmt)
        if spec is None:
            return "unsupported"
        if fmt == client_format:
            return "same_dialect"
    else:
        # An emulated target has no upstream batch surface to relay to, so it
        # is never ``same_dialect``: B3 would forward the create to an
        # endpoint that does not exist.  The record is optional here —
        # ``google_interactions`` has none — and only the client's own
        # container needs one.
        spec = batch_spec_for("llm", fmt)
    return CrossTarget(
        provider=provider,
        info=config.providers[provider],
        format=fmt,
        spec=spec,
        dialect=batch.dialect,
        batch=batch,
        upstream_model=upstream_model,
    )


def dedupe_key(
    *, client_format: str, target: CrossTarget, container: Any, model: str
) -> str:
    """A stable key for "the same batch asked for twice"."""
    payload = json.dumps(
        {
            "client": client_format,
            "provider": target.provider,
            "dialect": target.dialect,
            "model": model,
            "container": _canonical(container),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical(container: Any) -> Any:
    """A JSON-comparable form of a translated container."""
    if isinstance(container, (list, tuple)):
        return [_canonical(item) for item in container]
    if isinstance(container, dict):
        return {key: _canonical(value) for key, value in sorted(container.items())}
    return container


def rekey_for_target(
    items: list[BatchItem], target: CrossTarget, model: str
) -> list[BatchItem]:
    """The items with every request naming the upstream's model."""
    upstream = target.upstream_model or model
    if not upstream:
        return items
    adjusted: list[BatchItem] = []
    for item in items:
        request = dict(item["request"])
        request["model"] = upstream
        adjusted.append(
            {"client_ref": item["client_ref"], "request": cast(Any, request)}
        )
    return adjusted


def translate(target: CrossTarget, items: list[BatchItem]) -> Any:
    """The target dialect's request container for *items*."""
    return ir_to_batch(target.format, items, dialect=target.dialect)


def item_refs(items: list[BatchItem]) -> tuple[str, ...]:
    """The client refs, in the order the items were submitted."""
    return tuple(item["client_ref"] for item in items)


async def submit(
    transport: Any,
    target: CrossTarget,
    container: Any,
    *,
    model: str,
) -> CrossSubmission:
    """Submit a translated container to the target, returning its job.

    A file-targeted dialect is uploaded first (the OpenAI Files API), because
    its create call names a file id rather than carrying the requests.

    Raises:
        BatchUpstreamError: the upstream answered with an error status, or
            with a body the dialect cannot be read from.
    """
    resolved = target.resolved()
    spec = target.spec
    assert spec is not None  # a native dialect always has its record
    uploaded: str | None = None
    if target.dialect == "openai_file":
        lines = list(container)
        data = "".join(f"{line}\n" for line in lines).encode("utf-8")
        uploaded = await _upload_file(transport, resolved, data)
        body = {
            "input_file_id": uploaded,
            "endpoint": spec.supported_endpoints[0],
            "completion_window": "24h",
        }
        raw = await _post_json(transport, resolved, batch_url(resolved, "create"), body)
    elif target.dialect == "anthropic_inline":
        raw = await _post_json(
            transport, resolved, batch_url(resolved, "create"), container
        )
    elif target.dialect in _POSITIONAL:
        path = batch_url(resolved, "create", model=quote(model, safe="/"))
        raw = await _post_json(transport, resolved, path, container)
    else:
        raise BatchUpstreamError(
            400, f"batch dialect {target.dialect!r} has no cross-dialect create"
        )
    job = job_from_provider(target.format, raw, dialect=target.dialect)
    return CrossSubmission(job=job, raw=raw, uploaded_file_id=uploaded)


async def read_job(
    transport: Any, target: CrossTarget, upstream_id: str
) -> dict[str, Any]:
    """The upstream's own job object."""
    resolved = target.resolved()
    response = await transport.send_raw(
        resolved.info,
        "GET",
        batch_url(resolved, "retrieve", batch_id=upstream_id),
    )
    _raise_for_upstream(response)
    return response.body if isinstance(response.body, dict) else {}


async def cancel(
    transport: Any, target: CrossTarget, upstream_id: str
) -> dict[str, Any]:
    """Cancel the upstream job and return its new object."""
    resolved = target.resolved()
    response = await transport.send_raw(
        resolved.info,
        "POST",
        batch_url(resolved, "cancel", batch_id=upstream_id),
    )
    _raise_for_upstream(response)
    return response.body if isinstance(response.body, dict) else {}


async def read_results(
    transport: Any, target: CrossTarget, raw_job: dict[str, Any]
) -> list[BatchResultItem]:
    """Every result of the upstream job, in its own reference space."""
    resolved = target.resolved()
    if target.dialect == "openai_file":
        lines: list[Any] = []
        for key in ("output_file_id", "error_file_id"):
            file_id = raw_job.get(key)
            if isinstance(file_id, str) and file_id:
                text = await _download(transport, resolved, file_id=file_id)
                lines.extend(line for line in text.splitlines() if line.strip())
        return _collect(
            batch_results_to_ir(target.format, lines, dialect=target.dialect)
        )
    if target.dialect == "anthropic_inline":
        upstream_id = raw_job.get("id")
        if not isinstance(upstream_id, str) or not upstream_id:
            raise BatchUpstreamError(502, "the upstream job has no id")
        text = await _download(
            transport,
            resolved,
            url=batch_url(resolved, "results", batch_id=upstream_id),
        )
        lines = [line for line in text.splitlines() if line.strip()]
        return _collect(batch_results_to_ir("messages", lines))
    return _collect(
        batch_results_to_ir("google_generate", raw_job, dialect=target.dialect)
    )


def _collect(iterator: Any) -> list[BatchResultItem]:
    """Read errors become per-item errors, so every client line stays answered."""
    out: list[BatchResultItem] = []
    for entry in iterator:
        if isinstance(entry, dict):
            out.append(entry)
        else:
            out.append(
                {
                    "client_ref": entry.client_ref,
                    "error": {
                        "code": entry.error["code"],
                        "message": entry.error["message"],
                    },
                }
            )
    return out


def rekey_results(
    entries: list[BatchResultItem],
    *,
    target_dialect: str,
    item_order: tuple[str, ...],
) -> list[BatchResultItem]:
    """Give a positional upstream's results back their client keys.

    A target that keys by position returns ``"0".."n-1"`` in submission
    order; the row recorded the client refs in that same order, so position
    is the join.  Every other dialect echoes the key it was given.
    """
    if target_dialect not in _POSITIONAL or not item_order:
        return entries
    remapped: list[BatchResultItem] = []
    for entry in entries:
        try:
            index = int(entry["client_ref"])
        except (TypeError, ValueError):
            remapped.append(entry)
            continue
        if 0 <= index < len(item_order):
            entry = cast(BatchResultItem, {**entry, "client_ref": item_order[index]})
        remapped.append(entry)
    return remapped


def render_client_job(
    client_format: str,
    *,
    client_batch_id: str,
    job: BatchJob,
    input_file_id: str | None = None,
    output_file_id: str | None = None,
    error_file_id: str | None = None,
    results: list[Any] | None = None,
) -> dict[str, Any]:
    """The client dialect's own job object for a normalized *job*."""
    state = render_job_state(client_format, job["state"])
    counts = render_job_counts(
        client_format, cast(Mapping[str, int], job.get("counts", {}))
    )
    # The billing fact travels with the body: an emulated job consumed the
    # interactive pool and earns no batch discount, so a client (or its logs)
    # can tell the two apart without guessing.
    mode = job.get("mode", "native")
    if is_file_surface_format(client_format):
        spec = batch_spec_for("llm", client_format)
        body: dict[str, Any] = {
            "id": client_batch_id,
            "object": "batch",
            "endpoint": spec.supported_endpoints[0] if spec else "",
            "input_file_id": input_file_id,
            "completion_window": "24h",
            "status": state,
            "request_counts": counts,
            "metadata": {"mode": mode} if mode == "emulated" else {},
            "errors": None,
        }
        if output_file_id is not None:
            body["output_file_id"] = output_file_id
        if error_file_id is not None:
            body["error_file_id"] = error_file_id
        if (created := job.get("created_at")) is not None:
            body["created_at"] = created
        if (expires := job.get("expires_at")) is not None:
            body["expires_at"] = expires
        return body
    if client_format == "messages":
        body = {
            "id": client_batch_id,
            "type": "message_batch",
            "processing_status": state,
            "request_counts": counts,
            "results_url": f"/v1/messages/batches/{client_batch_id}/results",
            "cancel_initiated_at": None,
            "archived_at": None,
        }
        if mode == "emulated":
            body["mode"] = mode
        if (created := job.get("created_at")) is not None:
            body["created_at"] = _iso(created)
        if (expires := job.get("expires_at")) is not None:
            body["expires_at"] = _iso(expires)
        return body
    # google_generate: the job names itself ``batches/<id>``.
    body = {
        "name": f"batches/{client_batch_id}",
        "state": state,
        "createTime": _iso(job.get("created_at")),
        "metadata": {},
    }
    if mode == "emulated":
        body["mode"] = mode
    if results is not None:
        # The writer returns the inline-responses array; the job resource
        # carries it under ``dest``.
        body["dest"] = {
            "inlinedResponses": ir_to_batch_results("google_generate", results)
        }
    return body


def render_client_results(client_format: str, results: list[BatchResultItem]) -> Any:
    """The client dialect's result container for *results*.

    A positional client (``google_generate``) is ordered by its own indices:
    the upstream may answer in any order, and the client's order is the only
    one it can join on.
    """
    if client_format == "google_generate":
        results = _sorted_by_index(results)
    return ir_to_batch_results(client_format, results)


def _sorted_by_index(results: list[BatchResultItem]) -> list[BatchResultItem]:
    def key(result: BatchResultItem) -> tuple[int, int]:
        try:
            return (0, int(result["client_ref"]))
        except (TypeError, ValueError):
            return (1, 0)

    return sorted(results, key=key)


def _iso(epoch: Any) -> str | None:
    if not isinstance(epoch, (int, float)):
        return None
    return (
        datetime.fromtimestamp(float(epoch), timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


# ----------------------------------------------------------------------
# Upstream calls
# ----------------------------------------------------------------------


class BatchUpstreamError(Exception):
    """The upstream answered with an error status, or an unusable body."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _raise_for_upstream(response: Any) -> None:
    if response.status_code >= 400:
        raise BatchUpstreamError(
            response.status_code, response.error_text or "upstream error"
        )


async def _post_json(
    transport: Any, resolved: ResolvedBatchProvider, url: str, body: Any
) -> dict[str, Any]:
    response = await transport.send_raw(
        resolved.info,
        "POST",
        url,
        data=json.dumps(body).encode("utf-8"),
        content_type="application/json",
    )
    _raise_for_upstream(response)
    if not isinstance(response.body, dict):
        raise BatchUpstreamError(502, "the upstream answered with no JSON object")
    return response.body


async def _upload_file(
    transport: Any, resolved: ResolvedBatchProvider, data: bytes
) -> str:
    payload, content_type = encode_multipart(
        {"purpose": "batch"},
        file_field="file",
        filename="batch.jsonl",
        file_bytes=data,
        boundary=uuid.uuid4().hex,
    )
    response = await transport.send_raw(
        resolved.info,
        "POST",
        files_url(resolved),
        data=payload,
        content_type=content_type,
    )
    _raise_for_upstream(response)
    file_id = (
        (response.body or {}).get("id") if isinstance(response.body, dict) else None
    )
    if not isinstance(file_id, str) or not file_id:
        raise BatchUpstreamError(502, "the upstream file upload returned no id")
    return file_id


async def _download(
    transport: Any,
    resolved: ResolvedBatchProvider,
    *,
    file_id: str | None = None,
    url: str | None = None,
) -> str:
    target = url or files_url(resolved, f"/{file_id}/content")
    response = await transport.send_raw(resolved.info, "GET", target)
    _raise_for_upstream(response)
    return response.raw_content.decode("utf-8", "replace")


__all__ = [
    "BATCH_TERMINAL_STATES",
    "BatchUpstreamError",
    "CrossFailure",
    "CrossSubmission",
    "CrossTarget",
    "cancel",
    "dedupe_key",
    "item_refs",
    "openai_client_format",
    "read_job",
    "read_results",
    "rekey_for_target",
    "rekey_results",
    "render_client_job",
    "render_client_results",
    "resolve_cross_target",
    "submit",
    "translate",
]
