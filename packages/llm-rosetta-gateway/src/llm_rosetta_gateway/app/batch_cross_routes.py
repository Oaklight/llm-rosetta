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
import time
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

from llm_rosetta.api import (
    BatchItem,
    BatchItemCounts,
    BatchJob,
    BatchReadError,
    BatchResultItem,
    ProviderType,
    batch_results_to_ir,
    batch_spec_for,
    batch_to_ir,
    job_from_provider,
)

from ..batch.files import ClientFileStore, ResultTooLarge
from ..batch.items import BatchEmulatedItemStore
from ..batch.store import (
    MODE_EMULATED,
    STATE_FINISHED,
    STATE_SUBMITTING,
    BatchClientJob,
    BatchClientJobStore,
)
from ..config import GatewayConfig
from ..jobs.model import (
    JOB_CANCELLED,
    JOB_QUEUED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
    LANE_NETWORK,
    PRIORITY_INTERACTIVE,
)
from ..proxy.batch_cross import (
    BATCH_TERMINAL_STATES,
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
from ..proxy.batch_emulate import (
    EMULATE_KIND,
    job_state,
    line_bodies,
    normalized_counts,
    result_container,
    wire_bodies,
)
from ..proxy.batch_surfaces import ERROR_FORMAT, Surface, is_file_surface_format
from ..proxy.prepare import extract_model
from ..proxy.lifecycle import note_upstream_started

logger = logging.getLogger(__name__)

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


def surface_format(surface: Surface) -> ProviderType:
    """The format whose error envelope answers for *surface*."""
    return ERROR_FORMAT[surface]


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
    """The client upload/result store on this app, built once.

    ``batch.results.dir`` moves the store; an app whose config reload moved
    it gets a new store, so a reload cannot keep writing to the old path.
    """
    persistence = getattr(app, "persistence", None)
    if persistence is None:
        raise NoBatchState
    config = getattr(app, "gateway_config", None)
    settings = getattr(config, "batch", None)
    results = getattr(settings, "results", None)
    configured = getattr(results, "dir", None)
    root = (
        Path(configured)
        if configured
        else Path(persistence.db_path).parent / "batch_files"
    )
    store = getattr(app, "batch_file_store", None)
    if store is None or store.root != root:
        store = ClientFileStore(root)
        app.batch_file_store = store
    return store


def item_store(app: Any) -> BatchEmulatedItemStore:
    """The emulated-batch item store on this app, built once."""
    store = getattr(app, "batch_item_store", None)
    if store is None:
        persistence = getattr(app, "persistence", None)
        if persistence is None:
            raise NoBatchState
        store = BatchEmulatedItemStore(persistence)
        app.batch_item_store = store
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
    try:
        for entry in batch_to_ir(client_format, container, model=model):
            if not isinstance(entry, BatchReadError):
                items.append(entry)
                continue
            raise CrossRefusal(
                400,
                f"a batch line ({entry.client_ref or 'no id'}) cannot be read: "
                f"{entry.error['message']}",
            )
    except ValueError as exc:
        # A codec's container-level refusal (Gemini's "not a requests array",
        # an unknown dialect) is the client's body being wrong, not a gateway
        # fault.  Left uncaught it escapes the route as a 500.
        raise CrossRefusal(400, str(exc)) from exc
    if not items:
        raise CrossRefusal(400, "the batch carries no requests")
    return items


def batch_models(items: list[BatchItem], *, fallback: str = "") -> list[str]:
    """The distinct models the items name, in first-seen order."""
    seen: list[str] = []
    for item in items:
        model = extract_model("chat_completions", item["request"]) or fallback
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
    try:
        text = files.read(input_file_id).decode("utf-8")
    except FileNotFoundError as exc:
        raise CrossRefusal(404, f"no such file: {input_file_id}") from exc
    except UnicodeDecodeError as exc:
        raise CrossRefusal(
            400, f"the batch input file is not valid UTF-8: {exc.reason}"
        ) from exc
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
        bodies=line_bodies(text),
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
    row, job = await _submit(
        request,
        outcome,
        items,
        client_format,
        bodies=wire_bodies(client_format, container, model=model),
    )
    return _render(row, job)


async def _submit(
    request: Any,
    target: CrossTarget,
    items: list[BatchItem],
    client_format: str,
    *,
    input_file_id: str | None = None,
    bodies: list[dict[str, Any]] | None = None,
) -> tuple[BatchClientJob, BatchJob]:
    if target.dialect == "emulated":
        return await _submit_emulated(
            request,
            target,
            items,
            client_format,
            bodies=bodies or [],
            input_file_id=input_file_id,
        )
    store = job_store(request.app)
    model = (
        target.upstream_model
        or extract_model(cast(ProviderType, client_format), items[0]["request"])
        or ""
    )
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
        note_upstream_started()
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


async def _submit_emulated(
    request: Any,
    target: CrossTarget,
    items: list[BatchItem],
    client_format: str,
    *,
    bodies: list[dict[str, Any]],
    input_file_id: str | None,
) -> tuple[BatchClientJob, BatchJob]:
    """Record an emulated batch, its items, and the job that runs them.

    The row is written first, the item bodies next, and the jobs row last:
    a crash before the job exists leaves a ``submitting`` row, which startup
    reconciliation finishes as an unknown outcome rather than running the
    work twice.  A crash after it leaves a job the worker's own recovery
    requeues.
    """
    if len(bodies) != len(items):
        raise CrossRefusal(400, "a batch line could not be read as a request")
    limits = request.app.gateway_config.emulated_batch
    if len(items) > limits.max_items:
        raise CrossRefusal(
            400,
            f"an emulated batch carries at most {limits.max_items} requests "
            f"(this one has {len(items)}); emulation spends the interactive "
            "rate-limit pool",
        )
    size = sum(len(json.dumps(body, ensure_ascii=False)) for body in bodies)
    if size > limits.max_bytes:
        raise CrossRefusal(
            400,
            f"an emulated batch carries at most {limits.max_bytes} bytes "
            f"(this one has {size})",
        )
    model = (
        target.upstream_model
        or extract_model(cast(ProviderType, client_format), items[0]["request"])
        or ""
    )
    key = dedupe_key(
        client_format=client_format, target=target, container=bodies, model=model
    )
    store = job_store(request.app)
    expires = datetime.now(timezone.utc) + timedelta(seconds=limits.window_seconds)
    row, created = await store.create(
        client_format=client_format,
        client_dialect=_client_dialect(client_format),
        provider=target.provider,
        upstream_format=target.format,
        upstream_dialect="emulated",
        model=model,
        dedupe_key=key,
        client_file_id=input_file_id,
        item_order=item_refs(items),
        mode=MODE_EMULATED,
        expires_at=expires.isoformat(),
    )
    if not created:
        return row, await _emulated_job(request, row)
    await item_store(request.app).create_many(row.client_batch_id, items, bodies)
    jobs = getattr(request.app, "jobs", None)
    if jobs is None:
        await store.finish(
            row.client_batch_id,
            error="this deployment runs no background jobs",
            retry_safe=False,
        )
        raise CrossRefusal(503, "this deployment runs no background jobs")
    job = await jobs.enqueue(
        EMULATE_KIND,
        {"client_batch_id": row.client_batch_id, "mode": "emulated"},
        lane=LANE_NETWORK,
        priority=PRIORITY_INTERACTIVE,
        dedupe_key=f"batch:{row.client_batch_id}",
    )
    await store.record_job(row.client_batch_id, job.id)
    refreshed = await store.get(row.client_batch_id) or row
    return refreshed, await _emulated_job(request, refreshed)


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
    if row.mode == MODE_EMULATED:
        job = await _emulated_job(request, row)
        if job["state"] in BATCH_TERMINAL_STATES:
            materialized = await _materialize_emulated_checked(request, row)
            if row.state != STATE_FINISHED:
                await store.finish(row.client_batch_id)
            if materialized is not None:
                return _render(row, job, results=materialized)
            return _render(row, job, results_ready=True)
        return _render(row, job)
    if row.state == STATE_SUBMITTING or not row.upstream_id:
        return _render(row, _row_job(row))
    target = _target_for(row, request.app.gateway_config)
    note_upstream_started()
    raw = await read_job(request.app.transport, target, row.upstream_id or "")
    job = job_from_provider(target.format, raw, dialect=target.dialect)
    results: list[BatchResultItem] | None = None
    if job["state"] in BATCH_TERMINAL_STATES:
        results = await _materialize_results_checked(request, row, target, raw)
        if row.state != STATE_FINISHED:
            await store.finish(row.client_batch_id)
    return _render(row, job, results=results)


async def cancel_job(request: Any, client_batch_id: str) -> dict[str, Any] | None:
    """Cancel the upstream job and render its new state, or ``None``."""
    store = job_store(request.app)
    row = await store.get(client_batch_id)
    if row is None:
        return None
    if row.mode == MODE_EMULATED:
        jobs = getattr(request.app, "jobs", None)
        cancelled_now = False
        if jobs is not None and row.job_id:
            _found, status = await jobs.cancel(row.job_id)
            # A queued job is dropped outright, so no worker will mark its
            # items; a running one marks them at its own checkpoint.
            cancelled_now = status == JOB_CANCELLED
        if cancelled_now:
            from ..batch.items import ITEM_CANCELED

            await item_store(request.app).mark_remaining(client_batch_id, ITEM_CANCELED)
        refreshed = await store.get(client_batch_id) or row
        job = await _emulated_job(request, refreshed)
        if job["state"] in BATCH_TERMINAL_STATES:
            materialized = await _materialize_emulated_checked(request, refreshed)
            if refreshed.state != STATE_FINISHED:
                await store.finish(refreshed.client_batch_id)
            if materialized is not None:
                return _render(refreshed, job, results=materialized)
            return _render(refreshed, job, results_ready=True)
        return _render(refreshed, job)
    if row.state == STATE_SUBMITTING or not row.upstream_id:
        return _render(row, _row_job(row))
    target = _target_for(row, request.app.gateway_config)
    note_upstream_started()
    raw = await cancel(request.app.transport, target, row.upstream_id)
    return _render(row, job_from_provider(target.format, raw, dialect=target.dialect))


async def results_body(
    request: Any, client_batch_id: str
) -> str | AsyncIterator[bytes] | None:
    """The client dialect's results, or ``None`` when the id is not ours.

    A JSONL surface is served as a stream of the stored file's chunks so the
    whole container is never held in memory; the inline Gemini surface is a
    single JSON body.
    """
    store = job_store(request.app)
    row = await store.get(client_batch_id)
    if row is None:
        return None
    if row.mode == MODE_EMULATED:
        job = await _emulated_job(request, row)
        if job["state"] not in BATCH_TERMINAL_STATES:
            raise CrossRefusal(
                409, "the batch has not finished; results are not served yet"
            )
        materialized = await _materialize_emulated_checked(request, row)
        if materialized is not None:
            container = render_client_results(row.client_format, materialized)
            return _as_text(container)
        files = file_store(request.app)
        kind = "output" if is_file_surface_format(row.client_format) else "all"
        file_id = result_file_id(row.client_batch_id, kind)
        if files.get(file_id) is None:
            raise CrossRefusal(410, "the batch results have been purged")
        return files.aread_chunks(file_id)
    entries = _read_cached(request.app, row)
    if entries is None:
        if not row.upstream_id:
            raise CrossRefusal(
                409,
                "the batch has no upstream job: its submission outcome is unknown",
            )
        target = _target_for(row, request.app.gateway_config)
        note_upstream_started()
        raw = await read_job(request.app.transport, target, row.upstream_id or "")
        job = job_from_provider(target.format, raw, dialect=target.dialect)
        if job["state"] not in BATCH_TERMINAL_STATES:
            raise CrossRefusal(
                409, "the batch has not finished; results are not served yet"
            )
        entries = await _materialize_results_checked(request, row, target, raw)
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


async def _emulated_job(request: Any, row: BatchClientJob) -> BatchJob:
    """The envelope of a batch the gateway runs: its items' counts and state."""
    counts = await item_store(request.app).counts(row.client_batch_id)
    status = await _job_status(request.app, row)
    job: BatchJob = {
        "id": row.client_batch_id,
        "state": job_state(status, counts),
        "mode": "emulated",
        "counts": cast(BatchItemCounts, normalized_counts(counts)),
    }
    created = _epoch(row.created_at)
    if created is not None:
        job["created_at"] = created
    expires = _epoch(row.expires_at)
    if expires is not None:
        job["expires_at"] = expires
    return job


async def _job_status(app: Any, row: BatchClientJob) -> str:
    """The jobs row's status, or one derived from the row's own record."""
    jobs = getattr(app, "jobs", None)
    if jobs is not None and row.job_id:
        job = await jobs.store.get(row.job_id)
        if job is not None:
            return job.status
    if row.finished_at:
        return JOB_SUCCEEDED
    return JOB_QUEUED if row.state != STATE_SUBMITTING else JOB_RUNNING


def _epoch(value: str | None) -> int | None:
    """A stored ISO timestamp as Unix seconds."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


# ----------------------------------------------------------------------
# Results cache
# ----------------------------------------------------------------------


def result_file_id(client_batch_id: str, kind: str) -> str:
    """The deterministic id of one of a batch's result files."""
    digest = hashlib.md5(f"{client_batch_id}:{kind}".encode()).hexdigest()
    return f"bclf_{digest}"


def _result_expiry(app: Any, row: BatchClientJob) -> int | None:
    """Unix seconds a result file may be purged, from ``batch.results``."""
    config = getattr(app, "gateway_config", None)
    settings = getattr(getattr(config, "batch", None), "results", None)
    ttl_for = getattr(settings, "ttl_for", None)
    if ttl_for is None:
        return None
    return int(time.time()) + int(ttl_for(row.client_dialect)) * 86400


def _result_limit(app: Any) -> int | None:
    """The configured ceiling for one batch's result, or ``None``."""
    config = getattr(app, "gateway_config", None)
    settings = getattr(getattr(config, "batch", None), "results", None)
    limit = getattr(settings, "max_bytes", None)
    return int(limit) if isinstance(limit, int) and limit > 0 else None


class _ResultBudget:
    """Counts result bytes across the files of one batch."""

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.used = 0

    def take(self, size: int) -> None:
        self.used += size
        if self.limit is not None and self.used > self.limit:
            raise ResultTooLarge(self.limit)


def _item_succeeded(item: Any) -> bool:
    return item.state == "succeeded" and item.response is not None


def _item_lines(client_format: str, item: Any) -> Iterator[str]:
    """One stored item's lines in the client's own result dialect.

    The container is built one item at a time and read back through the
    dialect's codec, exactly as a native result line is, so there is no
    second renderer here.
    """
    entries = [
        entry
        for entry in batch_results_to_ir(
            client_format, result_container(client_format, [item])
        )
        if not isinstance(entry, BatchReadError)
    ]
    rendered = render_client_results(client_format, entries)
    if isinstance(rendered, str):
        yield rendered
    elif isinstance(rendered, dict):
        yield json.dumps(rendered)
    else:
        yield from rendered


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
    note_upstream_started()
    entries = await read_results(request.app.transport, target, raw)
    entries = rekey_results(
        entries, target_dialect=target.dialect, item_order=row.item_order
    )
    _write_result_files(request, row, entries)
    return entries


def _write_result_files(
    request: Any, row: BatchClientJob, entries: list[BatchResultItem]
) -> None:
    """Store the client containers under the row's deterministic file ids."""
    files = file_store(request.app)
    budget = _ResultBudget(_result_limit(request.app))
    expires_at = _result_expiry(request.app, row)
    if is_file_surface_format(row.client_format):
        successes = [entry for entry in entries if entry.get("response") is not None]
        failures = [entry for entry in entries if entry.get("response") is None]
        outputs: list[tuple[str, bytes]] = []
        for kind, subset in (("output", successes), ("error", failures)):
            encoded = _as_text(render_client_results(row.client_format, subset)).encode(
                "utf-8"
            )
            budget.take(len(encoded))
            outputs.append((kind, encoded))
        # Both files are checked before either is written, so a ceiling refusal
        # leaves no result a later download could serve.
        for kind, encoded in outputs:
            files.put_as(
                result_file_id(row.client_batch_id, kind),
                encoded,
                filename=f"{kind}.jsonl",
                purpose="batch_output",
                expires_at=expires_at,
            )
        return
    text = _as_text(render_client_results(row.client_format, entries))
    encoded = text.encode("utf-8")
    budget.take(len(encoded))
    files.put_as(
        result_file_id(row.client_batch_id, "all"),
        encoded,
        filename="results.jsonl",
        purpose="batch_output",
        expires_at=expires_at,
    )


async def _materialize_results_checked(
    request: Any,
    row: BatchClientJob,
    target: CrossTarget,
    raw: dict[str, Any],
) -> list[BatchResultItem]:
    """Materialize a converted batch, within the result ceiling."""
    try:
        return await _materialize_results(request, row, target, raw)
    except ResultTooLarge as exc:
        raise CrossRefusal(413, str(exc)) from exc


async def _materialize_emulated(
    request: Any, row: BatchClientJob
) -> list[BatchResultItem] | None:
    """Write an emulated batch's client containers, once, with a ceiling.

    The JSONL dialects are streamed item by item into their files and return
    ``None``; the inline Gemini dialect returns the IR results because its
    poll carries them, and is capped whole.
    """
    files = file_store(request.app)
    if row.client_format == "google_generate":
        cached = _read_cached(request.app, row)
        if cached is not None:
            return cached
        return await _materialize_gemini(request, row, files)
    await _materialize_jsonl(request, row, files)
    return None


async def _materialize_emulated_checked(
    request: Any, row: BatchClientJob
) -> list[BatchResultItem] | None:
    """Materialize, turning the result ceiling into the client's error."""
    try:
        return await _materialize_emulated(request, row)
    except ResultTooLarge as exc:
        raise CrossRefusal(413, str(exc)) from exc


async def _materialize_jsonl(
    request: Any, row: BatchClientJob, files: ClientFileStore
) -> None:
    """Stream one finished emulated batch into its JSONL result files."""
    batch_id = row.client_batch_id
    if is_file_surface_format(row.client_format):
        if (
            files.get(result_file_id(batch_id, "output")) is not None
            and files.get(result_file_id(batch_id, "error")) is not None
        ):
            return
    elif files.get(result_file_id(batch_id, "all")) is not None:
        return

    expires_at = _result_expiry(request.app, row)
    budget = _ResultBudget(_result_limit(request.app))
    items = item_store(request.app)

    if is_file_surface_format(row.client_format):
        output = files.pending(
            result_file_id(batch_id, "output"),
            filename="output.jsonl",
            purpose="batch_output",
            expires_at=expires_at,
        )
        error = files.pending(
            result_file_id(batch_id, "error"),
            filename="error.jsonl",
            purpose="batch_output",
            expires_at=expires_at,
        )
        try:
            async for item in items.iter_results(batch_id):
                target = output if _item_succeeded(item) else error
                for line in _item_lines(row.client_format, item):
                    budget.take(target.write_line(line))
            files.commit(output)
            files.commit(error)
        except BaseException:
            files.abort(output)
            files.abort(error)
            raise
        return

    whole = files.pending(
        result_file_id(batch_id, "all"),
        filename="results.jsonl",
        purpose="batch_output",
        expires_at=expires_at,
    )
    try:
        async for item in items.iter_results(batch_id):
            for line in _item_lines(row.client_format, item):
                budget.take(whole.write_line(line))
        files.commit(whole)
    except BaseException:
        files.abort(whole)
        raise


async def _materialize_gemini(
    request: Any, row: BatchClientJob, files: ClientFileStore
) -> list[BatchResultItem]:
    """Compose the inline Gemini container, within the result ceiling."""
    limit = _result_limit(request.app)
    used = 0
    inline: list[dict[str, Any]] = []
    async for item in item_store(request.app).iter_results(row.client_batch_id):
        entry = result_container("google_generate", [item])[0]
        used += len(json.dumps(entry, ensure_ascii=False))
        if limit is not None and used > limit:
            raise ResultTooLarge(limit)
        inline.append(entry)
    payload = json.dumps({"dest": {"inlinedResponses": inline}}, ensure_ascii=False)
    encoded = payload.encode("utf-8")
    if limit is not None and len(encoded) > limit:
        raise ResultTooLarge(limit)
    files.put_as(
        result_file_id(row.client_batch_id, "all"),
        encoded + b"\n",
        filename="results.jsonl",
        purpose="batch_output",
        expires_at=_result_expiry(request.app, row),
    )
    return _parse_results("google_generate", [payload + "\n"])


def _read_cached(app: Any, row: BatchClientJob) -> list[BatchResultItem] | None:
    """This row's converted results, or ``None`` when they were never written."""
    files = file_store(app)
    if is_file_surface_format(row.client_format):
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
    results_ready: bool = False,
) -> dict[str, Any]:
    handles: dict[str, Any] = {}
    if is_file_surface_format(row.client_format):
        handles["input_file_id"] = row.client_file_id
        if results is not None or results_ready:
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
