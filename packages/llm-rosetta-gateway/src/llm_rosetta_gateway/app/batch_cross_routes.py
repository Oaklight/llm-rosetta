"""Cross-dialect batch handling for the gateway routes (#1509 B4).

The same three client surfaces B3 serves, but for a batch whose items route
to a provider that speaks a different dialect: the container is translated
before it is submitted, the upstream's job is read back into the IR, and the
answer is rendered in the client's own dialect.

The mapping row (``batch_client_jobs``) is what makes the later calls
possible: a client id the upstream has never seen is looked up there, and the
provider is *not* re-resolved by routing — the job stays where it was
submitted.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from llm_rosetta.api import (
    BatchItem,
    BatchJob,
    BatchReadError,
    BatchResultItem,
    ProviderType,
    batch_results_to_ir,
    batch_spec_for,
    batch_to_ir,
    job_from_provider,
)

from ..batch.files import ClientFileStore
from ..batch.store import (
    STATE_FINISHED,
    STATE_SUBMITTING,
    BatchClientJob,
    BatchClientJobStore,
)
from ..config import GatewayConfig
from ..proxy.batch_cross import (
    BatchUpstreamError,
    CrossTarget,
    cancel,
    dedupe_key,
    item_refs,
    openai_client_format,
    read_job,
    read_results,
    rekey_for_target,
    rekey_results,
    render_client_job,
    render_client_results,
    resolve_cross_target,
    submit,
    translate,
)

logger = logging.getLogger(__name__)

#: The wire format whose error envelope answers for each client surface.
_SURFACE_FORMAT: dict[str, ProviderType] = {
    "openai": "chat_completions",
    "anthropic": "messages",
    "google": "google_generate",
}

#: States after which a dialect serves results.
_TERMINAL = frozenset(
    {"completed", "partially_completed", "cancelled", "expired", "failed"}
)

#: A row with no upstream job yet renders as the dialect's "not started" word.
_PENDING_STATE = "validating"
#: A row whose submission outcome is unknown renders as terminal-failed.
_UNKNOWN_STATE = "failed"


class CrossRefusal(Exception):
    """A create that cannot become a client batch, with the answer to send."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class NoBatchState(Exception):
    """The app runs without persistence, so no batch mapping exists."""


def surface_format(surface: str) -> ProviderType:
    """The format whose error envelope answers for *surface*."""
    return _SURFACE_FORMAT[surface]


# ----------------------------------------------------------------------
# Stores
# ----------------------------------------------------------------------


def job_store(app: Any) -> BatchClientJobStore:
    """The mapping store on this app, built once."""
    store = getattr(app, "batch_job_store", None)
    if store is None:
        persistence = getattr(app, "persistence", None)
        if persistence is None:
            raise NoBatchState
        store = BatchClientJobStore(persistence)
        app.batch_job_store = store
    return store


def file_store(app: Any) -> ClientFileStore:
    """The client upload store on this app, built once."""
    store = getattr(app, "batch_file_store", None)
    if store is None:
        persistence = getattr(app, "persistence", None)
        if persistence is None:
            raise NoBatchState
        store = ClientFileStore(Path(persistence.db_path).parent / "batch_files")
        app.batch_file_store = store
    return store


async def reconcile_batch_jobs(app: Any) -> int:
    """Finish rows a previous process left mid-submission.

    Called once when the app is built: a ``submitting`` row is finished with
    ``retry_safe = 0`` and never resubmitted (the first submit may have
    reached the upstream).  A deployment without persistence runs nothing.

    Returns:
        How many rows were reconciled.
    """
    if getattr(app, "persistence", None) is None:
        return 0
    count = await job_store(app).reconcile_startup()
    if count:
        logger.info(
            "batch: %d job(s) were mid-submission at the last shutdown; "
            "finished without resubmitting",
            count,
        )
    return count


# ----------------------------------------------------------------------
# Reading the client's container
# ----------------------------------------------------------------------


def read_items(
    client_format: str, container: Any, *, model: str = ""
) -> list[BatchItem]:
    """Every item, or :class:`CrossRefusal` naming the first line that failed."""
    items: list[BatchItem] = []
    for entry in batch_to_ir(client_format, container, model=model):
        if not isinstance(entry, BatchReadError):
            items.append(entry)
            continue
        raise CrossRefusal(
            400,
            f"a batch line ({entry.client_ref or 'no id'}) cannot be read: "
            f"{entry.error['message']}",
        )
    if not items:
        raise CrossRefusal(400, "the batch carries no requests")
    return items


def batch_models(items: list[BatchItem], *, fallback: str = "") -> list[str]:
    """The distinct models the items name, in first-seen order."""
    seen: list[str] = []
    for item in items:
        model = item["request"].get("model") or fallback
        if model and model not in seen:
            seen.append(model)
    return seen


def target_or_refusal(
    config: GatewayConfig,
    *,
    client_format: str,
    models: list[str],
    explicit_provider: str | None,
) -> CrossTarget:
    outcome = resolve_cross_target(
        config,
        client_format=client_format,
        models=models,
        explicit_provider=explicit_provider,
    )
    if isinstance(outcome, CrossTarget):
        return outcome
    messages = {
        "same_dialect": "the batch resolves to a same-dialect provider",
        "unknown_model": "no configured model route for the batch's model",
        "multi_provider": (
            "the batch names models that route to different providers; a batch "
            "is submitted as one upstream job, so split it by provider"
        ),
        "unsupported": "the resolved provider declares no native batch surface",
        "unknown_provider": "?provider= names a provider with no native batch surface",
    }
    raise CrossRefusal(400, messages[outcome])


def explicit_provider(request: Any) -> str | None:
    values = request.query_params.get("provider")
    return values[0] if values else None


# ----------------------------------------------------------------------
# Create
# ----------------------------------------------------------------------


async def create_openai(request: Any, config: GatewayConfig) -> dict[str, Any] | None:
    """Create from an OpenAI-shaped ``POST /v1/batches``, or ``None`` for B3.

    ``None`` means the input file is not one of the gateway's — the upload was
    relayed upstream, so this is a same-dialect batch.
    """
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    input_file_id = body.get("input_file_id")
    if not isinstance(input_file_id, str) or not input_file_id.startswith("bclf_"):
        return None
    files = file_store(request.app)
    text = files.read(input_file_id).decode("utf-8")
    client_format = openai_client_format(body.get("endpoint"))
    items = read_items(client_format, text.splitlines())
    target = target_or_refusal(
        config,
        client_format=client_format,
        models=batch_models(items),
        explicit_provider=explicit_provider(request),
    )
    row, job = await _submit(
        request,
        target,
        items,
        client_format,
        input_file_id=input_file_id,
    )
    return _render(row, job)


async def create_inline(
    request: Any,
    config: GatewayConfig,
    *,
    client_format: str,
    container: dict[str, Any],
    model: str = "",
) -> dict[str, Any] | None:
    """Create from an inline client create (Anthropic or Gemini).

    ``None`` sends the request on to B3: the items resolve to a provider of
    the client's own format (the relay's case), to none at all (the relay
    answers that too, in its own surface's envelope), or the container is one
    this gateway cannot read well enough to decide — the relay still forwards
    it, and its own provider answers.
    """
    try:
        items = read_items(client_format, container, model=model)
    except CrossRefusal:
        return None
    outcome = resolve_cross_target(
        config,
        client_format=client_format,
        models=batch_models(items, fallback=model),
        explicit_provider=explicit_provider(request),
    )
    if not isinstance(outcome, CrossTarget):
        if outcome == "multi_provider":
            raise CrossRefusal(
                400,
                "the batch names models that route to different providers; "
                "split it by provider",
            )
        return None
    row, job = await _submit(request, outcome, items, client_format)
    return _render(row, job)


async def _submit(
    request: Any,
    target: CrossTarget,
    items: list[BatchItem],
    client_format: str,
    *,
    input_file_id: str | None = None,
) -> tuple[BatchClientJob, BatchJob]:
    store = job_store(request.app)
    model = target.upstream_model or items[0]["request"].get("model", "")
    container = translate(target, rekey_for_target(items, target, model))
    if not isinstance(container, (dict, list)):
        container = list(container)
    key = dedupe_key(
        client_format=client_format, target=target, container=container, model=model
    )
    row, created = await store.create(
        client_format=client_format,
        client_dialect=_client_dialect(client_format),
        provider=target.provider,
        upstream_format=target.format,
        upstream_dialect=target.dialect,
        model=model,
        dedupe_key=key,
        client_file_id=input_file_id,
        item_order=item_refs(items),
    )
    if not created:
        return row, _row_job(row)
    try:
        submitted = await submit(request.app.transport, target, container, model=model)
    except BatchUpstreamError as exc:
        await store.finish(row.client_batch_id, error=str(exc))
        raise
    except Exception as exc:  # noqa: BLE001 - a dead upstream ends the row too
        await store.finish(row.client_batch_id, error=str(exc))
        raise
    await store.record_submitted(row.client_batch_id, submitted.job["id"])
    refreshed = await store.get(row.client_batch_id)
    return (refreshed or row), submitted.job


def _client_dialect(client_format: str) -> str:
    spec = batch_spec_for("llm", client_format)
    return spec.dialect if spec is not None else ""


# ----------------------------------------------------------------------
# Poll, cancel, results
# ----------------------------------------------------------------------


async def get_job(request: Any, client_batch_id: str) -> dict[str, Any] | None:
    """The client's own job body, or ``None`` when the id is not ours."""
    store = job_store(request.app)
    row = await store.get(client_batch_id)
    if row is None:
        return None
    if row.state == STATE_SUBMITTING or not row.upstream_id:
        return _render(row, _row_job(row))
    target = _target_for(row, request.app.gateway_config)
    raw = await read_job(request.app.transport, target, row.upstream_id or "")
    job = job_from_provider(target.format, raw, dialect=target.dialect)
    results: list[BatchResultItem] | None = None
    if job["state"] in _TERMINAL:
        results = await _materialize_results(request, row, target, raw)
        if row.state != STATE_FINISHED:
            await store.finish(row.client_batch_id)
    return _render(row, job, results=results)


async def cancel_job(request: Any, client_batch_id: str) -> dict[str, Any] | None:
    """Cancel the upstream job and render its new state, or ``None``."""
    store = job_store(request.app)
    row = await store.get(client_batch_id)
    if row is None:
        return None
    if row.state == STATE_SUBMITTING or not row.upstream_id:
        return _render(row, _row_job(row))
    target = _target_for(row, request.app.gateway_config)
    raw = await cancel(request.app.transport, target, row.upstream_id)
    return _render(row, job_from_provider(target.format, raw, dialect=target.dialect))


async def results_body(request: Any, client_batch_id: str) -> str | None:
    """The client dialect's results as text, or ``None`` when the id is not ours."""
    store = job_store(request.app)
    row = await store.get(client_batch_id)
    if row is None:
        return None
    entries = _read_cached(request.app, row)
    if entries is None:
        if not row.upstream_id:
            raise CrossRefusal(
                409,
                "the batch has no upstream job: its submission outcome is unknown",
            )
        target = _target_for(row, request.app.gateway_config)
        raw = await read_job(request.app.transport, target, row.upstream_id or "")
        job = job_from_provider(target.format, raw, dialect=target.dialect)
        if job["state"] not in _TERMINAL:
            raise CrossRefusal(
                409, "the batch has not finished; results are not served yet"
            )
        entries = await _materialize_results(request, row, target, raw)
    container = render_client_results(row.client_format, entries)
    return _as_text(container)


def _target_for(row: BatchClientJob, config: GatewayConfig) -> CrossTarget:
    """The upstream a recorded row submits to, re-resolved by its own name."""
    outcome = resolve_cross_target(
        config,
        client_format=row.client_format,
        models=[row.model],
        explicit_provider=row.provider,
    )
    if not isinstance(outcome, CrossTarget):
        raise CrossRefusal(
            409, "the provider this batch was submitted to is no longer configured"
        )
    return outcome


def _row_job(row: BatchClientJob) -> BatchJob:
    """A synthesized envelope for a row with no upstream job to read."""
    state = _UNKNOWN_STATE if row.state == STATE_FINISHED else _PENDING_STATE
    return {"id": row.client_batch_id, "state": state, "mode": "native"}


# ----------------------------------------------------------------------
# Results cache
# ----------------------------------------------------------------------


def result_file_id(client_batch_id: str, kind: str) -> str:
    """The deterministic id of one of a batch's result files."""
    digest = hashlib.md5(f"{client_batch_id}:{kind}".encode()).hexdigest()
    return f"bclf_{digest}"


async def _materialize_results(
    request: Any,
    row: BatchClientJob,
    target: CrossTarget,
    raw: dict[str, Any],
) -> list[BatchResultItem]:
    """Convert the upstream's results once, keeping the client container."""
    cached = _read_cached(request.app, row)
    if cached is not None:
        return cached
    files = file_store(request.app)
    entries = await read_results(request.app.transport, target, raw)
    entries = rekey_results(
        entries, target_dialect=target.dialect, item_order=row.item_order
    )
    if row.client_format in ("chat_completions", "open_responses"):
        successes = [entry for entry in entries if entry.get("response") is not None]
        failures = [entry for entry in entries if entry.get("response") is None]
        for kind, subset in (("output", successes), ("error", failures)):
            text = _as_text(render_client_results(row.client_format, subset))
            files.put_as(
                result_file_id(row.client_batch_id, kind),
                text.encode("utf-8"),
                filename=f"{kind}.jsonl",
                purpose="batch_output",
            )
    else:
        text = _as_text(render_client_results(row.client_format, entries))
        files.put_as(
            result_file_id(row.client_batch_id, "all"),
            text.encode("utf-8"),
            filename="results.jsonl",
            purpose="batch_output",
        )
    return entries


def _read_cached(app: Any, row: BatchClientJob) -> list[BatchResultItem] | None:
    """This row's converted results, or ``None`` when they were never written."""
    files = file_store(app)
    if row.client_format in ("chat_completions", "open_responses"):
        texts: list[str] = []
        for kind in ("output", "error"):
            record = files.get(result_file_id(row.client_batch_id, kind))
            if record is not None:
                texts.append(files.read(record.file_id).decode("utf-8"))
        if not texts:
            return None
        return _parse_results(row.client_format, texts)
    record = files.get(result_file_id(row.client_batch_id, "all"))
    if record is None:
        return None
    return _parse_results(
        row.client_format, [files.read(record.file_id).decode("utf-8")]
    )


def _parse_results(client_format: str, texts: list[str]) -> list[BatchResultItem]:
    out: list[BatchResultItem] = []
    for text in texts:
        # Only the inline dialect stores a JSON object; every JSONL container
        # is line-per-entry, and one line of JSONL is also valid JSON — reading
        # it as an object would lose the line's meaning.
        container: Any = text.splitlines()
        if client_format == "google_generate":
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                container = parsed
        for entry in batch_results_to_ir(client_format, container):
            if not isinstance(entry, BatchReadError):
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


def _as_text(container: Any) -> str:
    """A client container as text: a JSON body, or one line per entry.

    A result writer returns a generator of line text (the file dialects) or a
    whole JSON object (the inline ones), so both arrive here.
    """
    if isinstance(container, str):
        return container if container.endswith("\n") else container + "\n"
    if isinstance(container, dict):
        return json.dumps(container) + "\n"
    return "".join(f"{line}\n" for line in container)


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------


def _render(
    row: BatchClientJob,
    job: BatchJob,
    *,
    results: list[BatchResultItem] | None = None,
) -> dict[str, Any]:
    handles: dict[str, Any] = {}
    if row.client_format in ("chat_completions", "open_responses"):
        handles["input_file_id"] = row.client_file_id
        if results is not None:
            handles["output_file_id"] = result_file_id(row.client_batch_id, "output")
            handles["error_file_id"] = result_file_id(row.client_batch_id, "error")
    if row.client_format == "google_generate" and results is not None:
        handles["results"] = results
    return render_client_job(
        row.client_format,
        client_batch_id=row.client_batch_id,
        job=job,
        **handles,
    )


__all__ = [
    "CrossRefusal",
    "NoBatchState",
    "batch_models",
    "cancel_job",
    "create_inline",
    "create_openai",
    "explicit_provider",
    "file_store",
    "get_job",
    "job_store",
    "read_items",
    "result_file_id",
    "results_body",
    "surface_format",
    "target_or_refusal",
]
