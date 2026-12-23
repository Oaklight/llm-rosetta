"""One instrumented request lifecycle for chat and typed routes.

Every proxy route — the five chat formats and the typed endpoints
(embedding, rerank, decision) — runs through :func:`instrumented_handler`.
It owns what is identical for all of them and easy to forget in one copy:
the request id, timing, the request-log/metrics record, deep profiling,
error dumps (queued until the log row exists, #964) and the circuit breaker.
A route supplies only its own work in ``handler`` and reports what it learned
about the route on the :class:`LifecycleContext`.

The context is also published on the ``gateway_lifecycle`` context variable for
the duration of the handler.  A typed pipeline resolves its provider itself, so
it calls :func:`begin_typed` after resolution to record the route and consult
the breaker, and :func:`finish_typed` to hand its usage to the ledger — all
without changing its public ``(request, config)`` signature.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from llm_rosetta_gateway._vendor.httpserver import Response, StreamingResponse
from llm_rosetta.api import ProviderType
from llm_rosetta_gateway.observability.error_dump import dump_error
from llm_rosetta_gateway.observability.sanitize import scrub_body_text
from llm_rosetta.contracts.usage import DEFAULT_MODEL_TYPE

from ..observability.logging import get_logger
from ..maintenance.dumps import DeferredDumpStore
from ..middleware.circuit_breaker import CircuitBreaker
from ..error_codes.envelopes import detect_api_format, format_error_response
from .errors import error_response_for_source, local_capacity_response
from ..transport.provider_info import clear_active_credential
from ..transport import (
    LaneAbandonedError,
    LaneRequestContext,
    LaneSaturatedError,
    use_lane_request_context,
)
from ..middleware.headers import get_request_id
from ..middleware.request_context import request_context_var
from ..ops.proxy import record_proxy_request
from ..routing.conversation import note_conversation
from .prepare import extract_model

if TYPE_CHECKING:
    from ..config import GatewayConfig

logger = get_logger()

_lifecycle_var: ContextVar[LifecycleContext | None] = ContextVar(
    "llm_rosetta_gateway_lifecycle", default=None
)

#: Maximum time to preserve a cancelled request's log row and dependent dumps.
#: Repeated cancellation is still swallowed while this bound is active.
_CANCEL_CLEANUP_TIMEOUT_S = 5.0


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


@dataclass
class LifecycleContext:
    """What the lifecycle and the route handler tell each other.

    The lifecycle fills the request-level fields; the handler updates the
    routing fields as it learns them and hands over its usage at the end.
    """

    config: GatewayConfig
    app: Any
    request_id: str
    entry_id: str
    model_type: str
    body: dict[str, Any] | None
    model: str = ""
    source_format: str = ""
    target_format: str = ""
    provider_name: str = ""
    is_stream: bool = False
    #: The upstream model the serving lane asks for, when it names one.  The
    #: client's own model is ``model``; one model name may route to several
    #: lanes (#1430), and this is what tells them apart in the log row.
    upstream_model: str | None = None
    status_code: int = 500
    error_detail: str | None = None
    usage: Mapping[str, Any] | None = None
    profile: dict[str, Any] | None = None
    dump_store: DeferredDumpStore | None = None
    body_failure: BodyFailure | None = None
    _breaker: CircuitBreaker | None = field(default=None, repr=False)
    _reserved_for: str | None = field(default=None, repr=False)
    _probe: object | None = field(default=None, repr=False)
    request_path: str = ""
    #: Request-level outcome.  This is distinct from the upstream attempt fact:
    #: a client can abandon a request after an upstream was already started.
    request_outcome: str = "normal"
    #: Whether any upstream attempt may have started.  New requests begin as
    #: ``unknown`` until a transport call is entered; this avoids attributing
    #: early local failures to a provider.  ``unknown`` never proves failure.
    upstream_attempt: str = "unknown"
    #: Current transport-call phase.  Entry is tentative; an actual outcome is
    #: folded into the request aggregate before another attempt can begin.
    _attempt_phase: str = field(default="idle", repr=False)
    #: Aggregate of earlier attempts, distinct from the current call.  ``none``
    #: means no earlier call; ``unknown`` conservatively preserves possible work.
    _prior_attempt: str = field(default="none", repr=False)
    #: Set when the request was refused by local lane capacity.
    local_capacity: bool = False
    #: Set when the caller's task was actually cancelled.  This does not prove
    #: that no upstream work started and is not itself a client disconnect reason.
    cancelled: bool = False
    _local_capacity_counted: bool = field(default=False, repr=False)

    def note_route(
        self,
        *,
        source_format: str | None = None,
        target_format: str | None = None,
        provider_name: str | None = None,
        upstream_model: str | None = None,
        model: str | None = None,
        is_stream: bool | None = None,
    ) -> None:
        """Record routing facts the handler has resolved.

        Recording a provider replaces its lane, including a missing upstream
        alias. Updates to other facts leave the lane unchanged.
        """
        if source_format is not None:
            self.source_format = source_format
        if target_format is not None:
            self.target_format = target_format
        if provider_name is not None:
            self.provider_name = provider_name
        if provider_name is not None or upstream_model is not None:
            self.upstream_model = upstream_model
        if model is not None:
            self.model = model
        if is_stream is not None:
            self.is_stream = is_stream

    def note_result(
        self,
        *,
        status_code: int | None = None,
        error_detail: str | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> None:
        """Record the outcome facts the lifecycle cannot derive itself."""
        if status_code is not None:
            self.status_code = status_code
        if error_detail is not None:
            self.error_detail = error_detail
        if usage is not None:
            self.usage = usage

    def reserve_attempt(self, provider: str) -> bool:
        """Acquire the selected provider's breaker once, before preparing its request."""
        breaker = self.config.circuit_breaker_registry.get_or_create(provider)
        allowed, probe = breaker.reserve()
        if not allowed:
            return False
        self._probe = probe
        self._breaker = breaker
        self._reserved_for = provider
        return True

    def start_attempt(self, provider: str) -> Response | None:
        """Use the reservation, or acquire one for a same-provider retry."""
        if self._attempt_phase in ("entered", "outcome"):
            self._fold_current_attempt(
                "started" if self._attempt_phase == "outcome" else "unknown"
            )
        if self._reserved_for != provider and not self.reserve_attempt(provider):
            return self.breaker_rejection(provider)
        self._reserved_for = None
        return None

    def cancel_unsent_attempt(self) -> None:
        """Release an admission when credential selection stopped the send."""
        if self._breaker is not None and self._probe is not None:
            self._breaker.release_unused_probe(self._probe)
        self._breaker = self._probe = self._reserved_for = None

    def _fold_current_attempt(self, outcome: str) -> None:
        """Fold the current call into the aggregate before starting another.

        ``outcome`` is ``started`` for an actual non-local result, ``unknown``
        when a call was entered but its result cannot be established, and
        ``not_started`` only for positive proof that no work began.
        """
        if outcome not in ("not_started", "started", "unknown"):
            outcome = "unknown"
        if self._prior_attempt == "started" or outcome == "started":
            self._prior_attempt = "started"
        elif self._prior_attempt == "unknown" or outcome == "unknown":
            self._prior_attempt = "unknown"
        else:
            self._prior_attempt = "not_started"
        self._attempt_phase = "idle"
        if self._prior_attempt == "started" or self.upstream_attempt == "started":
            # Direct assignment is supported for embedders/tests that set the
            # aggregate themselves; never downgrade positive evidence.
            self._prior_attempt = "started"
            self.upstream_attempt = "started"
        elif self._prior_attempt == "not_started":
            self.upstream_attempt = "not_started"
        else:
            self.upstream_attempt = "unknown"

    def note_local_capacity(
        self, facts: Mapping[str, Any], metrics: Any | None = None
    ) -> None:
        """Merge one local refusal without erasing earlier attempt evidence.

        The lane fact describes only the current call.  Earlier failover work
        remains sticky, while a tentative transport entry can still be proven
        ``not_started`` by the lane.  ``unknown`` remains conservative: it may
        follow process spawn and must not be reclassified as local-only.
        """
        self.local_capacity = True
        self.request_outcome = "local_capacity"
        attempt = facts.get("upstream_attempt", "unknown")
        if attempt not in ("not_started", "started", "unknown"):
            attempt = "unknown"
        self._fold_current_attempt(attempt)
        self._attempt_phase = "local_refused"
        self.profile = {
            **(self.profile or {}),
            "local_capacity": dict(facts),
            "request_outcome": self.request_outcome,
            "upstream_attempt": self.upstream_attempt,
        }
        if attempt == "not_started" and self._prior_attempt == "not_started":
            self.cancel_unsent_attempt()
        if metrics is not None and not self._local_capacity_counted:
            provider = str(facts.get("provider") or self.provider_name or "local")
            metrics.record_local_capacity(provider)
            self._local_capacity_counted = True

    def note_upstream_started(self) -> None:
        """Mark tentative entry into a transport call, not an upstream result.

        A following local ``not_started`` fact can still prove that no work
        began.  Before another call starts, an unresolved entry is folded as
        ``unknown`` so possible work is not silently discarded.
        """
        if self._attempt_phase in ("entered", "outcome"):
            self._fold_current_attempt(
                "started" if self._attempt_phase == "outcome" else "unknown"
            )
        self._attempt_phase = "entered"

    def note_abandoned(self) -> None:
        """Record host-observed abandonment, not task cancellation."""
        self.request_outcome = "abandoned"
        self.profile = {
            **(self.profile or {}),
            "request_outcome": self.request_outcome,
            "upstream_attempt": self.upstream_attempt,
        }

    def note_cancelled(self) -> None:
        """Record actual task cancellation, whatever initiated it."""
        self.cancelled = True
        self.request_outcome = "cancelled"
        self.profile = {
            **(self.profile or {}),
            "request_outcome": self.request_outcome,
            "upstream_attempt": self.upstream_attempt,
            "cancelled": True,
        }

    def note_upstream_outcome(self) -> None:
        """Record an actual non-local response from the current transport call."""
        if self._attempt_phase == "entered":
            self._fold_current_attempt("started")
            self._attempt_phase = "outcome"

    def note_attempt_fact(self, fact: str) -> None:
        """Record attempt evidence without settling route breaker admission.

        Auxiliary calls such as token preflight did not acquire the route's
        reservation.  They may prove work started, or preserve possible work as
        unknown, but must never release or settle that reservation.
        """
        if fact not in ("not_started", "started", "unknown"):
            fact = "unknown"
        if self._attempt_phase == "entered":
            self._fold_current_attempt(fact)
            self._attempt_phase = "outcome" if fact == "started" else "idle"

    def finish_attempt(self, status: int, *, outcome: bool = False) -> None:
        """Settle one admission using the upstream, not request, ledger.

        A local-capacity row never proves provider failure.  For an abandoned
        or cancelled attempt with no result, and for an unknown attempt, release
        the probe without recording success or failure.  Actual results keep
        their existing attribution.
        """
        if outcome or self.request_outcome == "normal":
            # A normal HTTP response is an actual route outcome, including a
            # typed route that returns its upstream's 502 without calling the
            # helper.  Cancellation/abandonment/local refusal is not promoted.
            self.note_upstream_outcome()
        elif self._attempt_phase == "entered":
            # Final cleanup is not evidence of an upstream response.  Preserve
            # possible work as unknown rather than promoting it to started.
            self._fold_current_attempt("unknown")
        breaker, self._breaker = self._breaker, None
        if breaker is None:
            return
        if self._reserved_for is not None:
            if self._probe is not None:
                breaker.release_unused_probe(self._probe)
                self._probe = None
            self._reserved_for = None
            return
        if (
            self.local_capacity
            or self.upstream_attempt in ("not_started", "unknown")
            or self.request_outcome in ("abandoned", "cancelled")
        ):
            if self._probe is not None:
                breaker.release_unused_probe(self._probe)
                self._probe = None
            return
        if status >= 500:
            breaker.record_failure()
        else:
            breaker.record_success()

    def breaker_rejection(self, provider: str, path: str | None = None) -> Response:
        """Return the original route-format 503 and its cooldown header."""
        remaining = self.config.circuit_breaker_registry.get_or_create(
            provider
        ).cooldown_remaining()
        rctx = request_context_var.get()
        api_format = (
            rctx.api_format
            if rctx and rctx.api_format
            else detect_api_format(path or self.request_path)
        )
        resp = format_error_response(
            api_format,
            503,
            (
                f"Provider '{provider}' is temporarily unavailable "
                f"(circuit breaker open, cooldown {remaining:.0f}s remaining)"
            ),
            error_type="service_unavailable",
            google_status="UNAVAILABLE",
            cors=True,
        )
        resp.headers["x-request-id"] = self.request_id
        resp.headers["Retry-After"] = str(max(1, int(remaining)))
        return resp


def current_lifecycle() -> LifecycleContext | None:
    """Return the lifecycle context for the current request, if any.

    ``None`` when a handler is called directly (tests, embedding the handler
    in another server) rather than through :func:`instrumented_handler`.
    """
    return _lifecycle_var.get()


# ---------------------------------------------------------------------------
# Typed-route helpers
# ---------------------------------------------------------------------------


def start_attempt(provider: str) -> Response | None:
    """Admit a transport send inside the instrumented request lifecycle."""
    clear_active_credential()
    ctx = current_lifecycle()
    return ctx.start_attempt(provider) if ctx is not None else None


def detach_stream_breaker() -> CircuitBreaker | None:
    """Hand the active attempt to the stream that outlives this handler."""
    ctx = current_lifecycle()
    if ctx is None:
        return None
    breaker, ctx._breaker = ctx._breaker, None
    return breaker


def finish_attempt(status: int) -> None:
    """Record a transport outcome before any other provider can be selected."""
    ctx = current_lifecycle()
    if ctx is not None:
        ctx.finish_attempt(status, outcome=True)


def note_attempt_fact(fact: str) -> None:
    """Record auxiliary attempt evidence without consuming breaker admission."""
    ctx = current_lifecycle()
    if ctx is not None:
        ctx.note_attempt_fact(fact)


def note_upstream_started() -> None:
    """Mark entry into a transport call for conservative quota accounting."""
    ctx = current_lifecycle()
    if ctx is not None:
        ctx.note_upstream_started()


def begin_typed(
    request: Any,
    *,
    source_format: str,
    target_format: str,
    provider_name: str,
    upstream_model: str | None = None,
) -> Response | None:
    """Record a typed route's resolved provider and apply the breaker.

    ``upstream_model`` is what the provider knows the model by, when the config
    declares one: the log row records it as the lane, so a renamed model is
    distinguishable from the name the client sent.

    Returns:
        The 503 response when the breaker is open, else ``None``.  A handler
        called outside the lifecycle (no context) is unaffected.
    """
    ctx = current_lifecycle()
    if ctx is None:
        return None
    ctx.note_route(
        source_format=source_format,
        target_format=target_format,
        provider_name=provider_name,
        upstream_model=upstream_model,
    )
    return ctx.start_attempt(provider_name)


async def finish_typed(
    request: Any,
    *,
    model: str,
    source_provider: str,
    target_provider: str,
    provider_name: str,
    status_code: int,
    duration_ms: float,
    error_detail: str | None,
    model_type: str,
    usage: Mapping[str, Any] | None,
) -> None:
    """Hand a typed handler's result to the one ledger writer.

    Through the lifecycle the result is attached to the context and written
    once, by the lifecycle, after the request-log row's id is known.  Called
    directly, the handler writes its own row as before.
    """
    ctx = current_lifecycle()
    if ctx is not None:
        ctx.note_result(status_code=status_code, error_detail=error_detail, usage=usage)
        return
    await record_proxy_request(
        request.app,
        model=model,
        source_provider=source_provider,
        target_provider=target_provider,
        provider_name=provider_name,
        is_stream=False,
        status_code=status_code,
        duration_ms=duration_ms,
        error_detail=error_detail,
        model_type=model_type,
        usage=usage,
    )


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------


def try_start_profiler(app: Any) -> Any | None:
    """Start a per-request deep profiler if profiling is enabled."""
    state = getattr(app, "profiler_state", None)
    if state is None or not state.should_profile():
        return None
    try:
        profiler = state.create_profiler()
        profiler.start()
        return profiler
    except Exception:
        # cProfile on Python 3.12+ raises ValueError when a second profiler
        # is started concurrently (tool-ID collision).  Restore the consumed
        # slot so the remaining count stays accurate.
        state.remaining += 1
        if not state.enabled:
            state.enabled = True
        state.release()
        return None


def try_stop_profiler(
    profiler: Any,
    app: Any,
    *,
    request_id: str,
    model: str,
    source: str,
    target: str,
    is_stream: bool,
    duration_ms: float,
) -> None:
    """Stop a running deep profiler and store the result."""
    if profiler is None:
        return
    state = getattr(app, "profiler_state", None)
    try:
        profiler.stop()
        if state is not None:
            state.store_result(
                profiler,
                request_id=request_id,
                model=model,
                source=source,
                target=target,
                is_stream=is_stream,
                duration_ms=duration_ms,
            )
    except Exception:
        logger.debug("Failed to store profiling result")
    finally:
        if state is not None:
            state.release()


def _stop_profiler(
    profiler: Any,
    ctx: LifecycleContext,
    response: Response | StreamingResponse | None,
    duration_ms: float,
) -> None:
    """Stop the profiler, or defer it to the end of a streamed response."""
    if profiler is None:
        return

    def _stop(is_stream: bool) -> None:
        try_stop_profiler(
            profiler,
            ctx.app,
            request_id=ctx.request_id,
            model=ctx.model,
            source=ctx.source_format,
            target=ctx.target_format,
            is_stream=is_stream,
            duration_ms=duration_ms,
        )

    if isinstance(response, StreamingResponse):
        # The body has not been sent yet: stop only when the generator ends.
        response.background = lambda: _stop(True)
        return
    _stop(ctx.is_stream)


# ---------------------------------------------------------------------------
# The lifecycle
# ---------------------------------------------------------------------------


async def instrumented_handler(
    request: Any,
    config: GatewayConfig,
    handler: Callable[[Any, GatewayConfig], Awaitable[Response | StreamingResponse]],
    *,
    source_format: str,
    model_type: str = DEFAULT_MODEL_TYPE,
    error_phase: str = "handler",
    error_format: ProviderType | None = None,
    provider_name: str = "",
) -> Response | StreamingResponse:
    """Run *handler* inside the shared instrumentation.

    Args:
        request: The incoming request.
        config: The served gateway config.
        handler: The route's own work, ``(request, config) -> Response``.
        source_format: The source format to record before the handler resolves
            the real one (the chat route's format, or the typed type's name).
        model_type: The ledger's model type (``llm``, ``embedding``, ...).
        error_phase: ``error_phase`` for an error dump of an unhandled
            exception.
        error_format: Format of the 500 response; defaults to the context's
            source format.
        provider_name: Provider to record before the handler resolves one.
    """
    app = request.app
    rctx = request_context_var.get()
    request_id = rctx.request_id if rctx else get_request_id(request)
    body, body_failure = _read_body(request)
    ctx = LifecycleContext(
        config=config,
        app=app,
        request_id=request_id,
        request_path=request.path,
        entry_id=uuid.uuid4().hex,
        model_type=model_type,
        body=body,
        body_failure=body_failure,
        model=_body_model(body, source_format),
        source_format=source_format,
        target_format=source_format,
        provider_name=provider_name,
    )
    ctx.dump_store = _deferred_dumps_for(
        getattr(app, "persistence", None) if config.error_dumps_enabled else None
    )
    request.state.log_entry_id = ctx.entry_id
    # Cleared here rather than left to the routing stage: the stage runs only
    # once a request has been converted, and a task that serves the next
    # request on the same connection must not inherit the last one's id.
    note_conversation(None)

    token = _lifecycle_var.set(ctx)
    profiler = try_start_profiler(app)
    t0 = time.monotonic()
    # The lane's queue (a CLI process slot) runs inside the handler, before
    # the response exists.  Lend it the request's own deadline and the
    # server's dispatch-time disconnect predicate, so a client that went
    # away stops waiting instead of holding a slot it will never use.
    timeout = float(getattr(config, "upstream_timeout", 0) or 0)
    lane_context = LaneRequestContext(
        deadline=(t0 + timeout) if timeout > 0 else None,
        is_disconnected=getattr(request.state, "is_disconnected", None),
    )
    lane_scope = use_lane_request_context(lane_context)
    lane_scope.__enter__()
    response: Response | StreamingResponse | None = None
    try:
        response = await handler(request, config)
        ctx.status_code = response.status_code
        if response.status_code >= 400:
            if ctx.body_failure is not None:
                await _record_body_failure(ctx)
            ctx.error_detail = ctx.error_detail or _response_error_text(response)
        response.headers["x-request-id"] = request_id
        logger.info("[%s] response status=%s", request_id, ctx.status_code)
        return response
    except LaneSaturatedError as exc:
        # A local process lane is full or its queue deadline expired.  The
        # error carries whether upstream work may have started; accounting
        # reads that fact rather than assuming every saturation is unsent.
        ctx.status_code = 503
        ctx.error_detail = str(exc)
        ctx.note_local_capacity(exc.as_profile(), getattr(app, "metrics", None))
        response = local_capacity_response(cast(ProviderType, ctx.source_format), exc)
        response.headers["x-request-id"] = request_id
        return response
    except LaneAbandonedError as exc:
        # The lane observed the host's disconnect predicate; this is not task
        # cancellation.  Answer instead of re-raising into the HTTP server.
        ctx.status_code = 499
        ctx.error_detail = str(exc)
        ctx.note_abandoned()
        response = error_response_for_source(
            cast(ProviderType, ctx.source_format),
            499,
            str(exc),
            error_code="client_abandoned",
        )
        response.headers["x-request-id"] = request_id
        return response
    except asyncio.CancelledError:
        # Cancellation can come from a client, shutdown, or an outer timeout.
        # It is not proof that no upstream work started.
        ctx.status_code = 499
        ctx.error_detail = "request cancelled"
        ctx.note_cancelled()
        raise
    except Exception as exc:
        ctx.request_outcome = "failed"
        return await _handle_unexpected(
            ctx, exc, error_format=error_format, error_phase=error_phase
        )
    finally:
        lane_scope.__exit__(None, None, None)
        _lifecycle_var.reset(token)
        duration_ms = (time.monotonic() - t0) * 1000
        _stop_profiler(profiler, ctx, response, duration_ms)
        ctx.finish_attempt(ctx.status_code)
        if ctx.cancelled:
            # A client that went away may cancel again while the log row is
            # written.  The row (and its dumps) must still land, so the
            # cleanup runs in its own task: each extra cancellation is
            # swallowed while that task is pending, and the original
            # cancellation propagates once the writes complete.
            task = asyncio.ensure_future(
                _write_final_records(ctx, app, duration_ms=duration_ms)
            )
            deadline = time.monotonic() + _CANCEL_CLEANUP_TIMEOUT_S
            while not task.done():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "[%s] cancellation cleanup exceeded %.1fs; continuing shutdown",
                        ctx.request_id,
                        _CANCEL_CLEANUP_TIMEOUT_S,
                    )
                    break
                try:
                    await asyncio.wait(
                        {task}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                    )
                except asyncio.CancelledError:
                    continue
            # The cleanup finished or reached its bound.  Re-raise the caller's
            # cancellation; an incomplete best-effort write must not strand shutdown.
            raise
        await _write_final_records(ctx, app, duration_ms=duration_ms)


async def _write_final_records(
    ctx: LifecycleContext,
    app: Any,
    *,
    duration_ms: float,
) -> None:
    """Write the request row, then the dumps that name it.

    Request-level and upstream-attempt facts are separate.  The profile keeps
    both so live metrics and a later rebuild classify the row identically.
    """
    profile = {
        **(ctx.profile or {}),
        "request_outcome": ctx.request_outcome,
        "upstream_attempt": ctx.upstream_attempt,
    }
    try:
        await record_proxy_request(
            app,
            model=ctx.model,
            source_provider=ctx.source_format,
            target_provider=ctx.target_format,
            provider_name=ctx.provider_name,
            is_stream=ctx.is_stream,
            status_code=ctx.status_code,
            duration_ms=duration_ms,
            error_detail=ctx.error_detail,
            model_type=ctx.model_type,
            upstream_model=ctx.upstream_model,
            profile=profile,
            usage=ctx.usage,
            entry_id_override=ctx.entry_id,
            request_id=ctx.request_id,
            count_metrics=ctx.upstream_attempt != "not_started",
        )
    finally:
        # The log row exists now, so dumps queued during handling can be
        # written with their request_log_id intact (#964).
        if ctx.dump_store is not None:
            await ctx.dump_store.flush()


async def _handle_unexpected(
    ctx: LifecycleContext,
    exc: BaseException,
    *,
    error_format: ProviderType | None,
    error_phase: str,
) -> Response:
    """Log, dump and answer an unhandled exception from a route handler."""
    from . import error_response_for_source

    ctx.status_code = 500
    ctx.error_detail = str(exc)
    logger.exception(
        "[%s] unhandled error in %s handler", ctx.request_id, ctx.model_type
    )
    await dump_error(
        ctx.dump_store,
        request_body=ctx.body,
        response_text=ctx.error_detail,
        model=ctx.model or None,
        source_provider=ctx.source_format or None,
        target_provider=ctx.target_format or None,
        provider_name=ctx.provider_name or None,
        status_code=500,
        error_phase=error_phase,
        request_log_id=ctx.entry_id,
    )
    error_source = error_format or cast(ProviderType, ctx.source_format)
    resp = error_response_for_source(
        error_source or "chat_completions",
        500,
        f"Internal server error: {exc}",
    )
    resp.headers["x-request-id"] = ctx.request_id
    return resp


@dataclass(frozen=True)
class BodyFailure:
    """Why a complete request body did not parse, and what the gateway received.

    The whole body is kept, like any other error dump's, so a body corrupted in
    the middle, which neither end shows, can be compared with what the client
    says it sent (#1217).  A body the server could not finish reading never gets
    here: that refusal is recorded from the read phase, with the byte count but
    not the bytes.
    """

    cause: str
    content_length: str | None
    content_type: str | None
    content_encoding: str | None
    transfer_encoding: str | None
    bytes_received: int
    sha256: str
    body: bytes

    def summary(self) -> str:
        """One line for ``request_log.error_detail``."""
        return (
            f"{self.cause} (Content-Length={self.content_length}, "
            f"Transfer-Encoding={self.transfer_encoding}, "
            f"received={self.bytes_received} bytes, "
            f"sha256={self.sha256[:16]}, "
            f"Content-Type={self.content_type}, "
            f"Content-Encoding={self.content_encoding})"
        )

    def dump_body(self, secrets: Iterable[str] = ()) -> dict[str, Any]:
        """The received body as an error dump's request body.

        The dump store holds JSON, so the bytes travel as text when they are
        valid UTF-8 and as base64 when they are not; a corrupted body is
        exactly the one that may not be, and replacing its bad bytes would
        erase the evidence.  Credentials are redacted either way, because the
        admin API serves a dump's body: a client that pastes a key into a
        request and breaks it must not leave the key behind.  What is caught
        is the value of a credential-named field, any of *secrets* (the keys
        the gateway holds) and the vendor-shaped strings; an unconfigured key
        of another shape under another name is not.  The digest is of the
        original bytes.
        """
        record: dict[str, Any] = {
            "cause": self.cause,
            "content_length": self.content_length,
            "content_type": self.content_type,
            "content_encoding": self.content_encoding,
            "transfer_encoding": self.transfer_encoding,
            "bytes_received": self.bytes_received,
            "sha256": self.sha256,
        }
        try:
            record["text"] = scrub_body_text(self.body.decode("utf-8"), secrets)
        except UnicodeDecodeError:
            # latin-1 maps every byte to one character and back, so the
            # patterns can be applied without disturbing the other bytes.
            scrubbed = scrub_body_text(self.body.decode("latin-1"), secrets)
            record["base64"] = base64.b64encode(scrubbed.encode("latin-1")).decode(
                "ascii"
            )
        return {"_unparsed_body": record}


def _describe_body_failure(request: Any, cause: str) -> BodyFailure:
    """Capture what *request* carried when its body failed to parse."""
    raw = request.body if isinstance(request.body, bytes) else b""
    headers = request.headers
    return BodyFailure(
        cause=cause,
        content_length=headers.get("content-length"),
        content_type=headers.get("content-type"),
        content_encoding=headers.get("content-encoding"),
        transfer_encoding=headers.get("transfer-encoding"),
        bytes_received=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        body=raw,
    )


def _read_body(request: Any) -> tuple[dict[str, Any] | None, BodyFailure | None]:
    """Parse the request body into ``(body, failure)``.

    Exactly one is ``None``: *failure* says why the body is not a JSON object,
    so the route's generic "Invalid JSON body" no longer has to stand alone.

    A ``stream_body`` route leaves ``request.body`` empty by contract (#1931);
    its handler reads ``body_stream()`` itself, so there is no snapshot to
    parse here and no failure to report.  A bodyless request is the same: an
    empty body carries nothing to describe, so a later 4xx (a batch list with
    no provider, a cancel of an unknown id) is reported as its own error, not
    as a "body parse" failure.
    """
    if getattr(request.state, "body_streamed", False) is True:
        return None, None
    raw = request.body
    if raw is None or (isinstance(raw, bytes) and not raw):
        return None, None
    try:
        body = request.json()
    except Exception as exc:
        return None, _describe_body_failure(request, f"{type(exc).__name__}: {exc}")
    if not isinstance(body, dict):
        return None, _describe_body_failure(
            request, f"JSON value is a {type(body).__name__}, not an object"
        )
    return body, None


async def _record_body_failure(ctx: LifecycleContext) -> None:
    """Name the parse failure in the log row, the container log and a dump."""
    failure = ctx.body_failure
    if failure is None:
        return
    ctx.error_detail = f"Invalid JSON body: {failure.summary()}"
    logger.warning("[%s] unreadable request body: %s", ctx.request_id, ctx.error_detail)
    await dump_error(
        ctx.dump_store,
        request_body=failure.dump_body(ctx.config.configured_secrets()),
        response_text=ctx.error_detail,
        source_provider=ctx.source_format or None,
        status_code=ctx.status_code,
        error_phase="body_parse",
        request_log_id=ctx.entry_id,
    )


def _body_model(body: dict[str, Any] | None, source_format: str) -> str:
    """Best-effort model name before the handler resolves the real one."""
    if body is None:
        return ""
    model = extract_model(cast(ProviderType, source_format), body)
    return model if isinstance(model, str) else ""


def _response_error_text(response: Response | StreamingResponse) -> str | None:
    """Decode an error response's body for the request log."""
    body_bytes = getattr(response, "body", None)
    if isinstance(body_bytes, bytes):
        return body_bytes.decode("utf-8", errors="replace")
    return None


def _deferred_dumps_for(persistence: Any | None) -> DeferredDumpStore | None:
    """Wrap *persistence* so dump writes wait for the request-log row (#964)."""
    if persistence is None:
        return None
    return DeferredDumpStore(persistence)
