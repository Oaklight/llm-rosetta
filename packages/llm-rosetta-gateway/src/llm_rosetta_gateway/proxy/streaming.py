"""The streaming path: event generator, terminal errors, usage write-back."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import Response, StreamingResponse

from llm_rosetta.api import ProviderType, SoftErrorPattern
from llm_rosetta.contracts.routing import ResolvedRoute

from llm_rosetta_gateway.observability.capture import CapturedRequest, CaptureState
from llm_rosetta.contracts.usage import usage_columns

from ..observability.logging import (
    get_logger,
    log_stream_summary,
)
from ..routing import (
    SelectionContext,
)
from ..transport import (
    MissingLaneTransport,
    ProviderInfo,
    TransportResolver,
    UpstreamConnectionError,
    UpstreamTransport,
    lane_missing_message,
)
from ..error_codes.matching import UpstreamStreamError
from ..transport.sse_format import (
    SSE_FORMATTERS,
    build_stream_error_events,
    format_sse_done,
)
from .errors import (
    RefusalAction,
    RefusalDecision,
    RefusalScope,
    _connection_error_response,
    _detect_stream_chunk_error,
    _first_token_timeout_response,
    _upstream_error_passthrough,
    DumpContext,
    connection_refusal_decision,
    decide_on_refusal,
    error_response_for_source,
)
from ..middleware.circuit_breaker import CircuitBreaker
from .lifecycle import detach_stream_breaker, finish_attempt, start_attempt
from .attempt import attempt_upstream
from .failover import (
    FailoverBudget,
    prepare_failover,
    record_failover,
)
from .metadata import (
    ProviderMetadataStore,
    _default_metadata_store,
)
from ..transport.mcp_exec import ExecPolicy
from ..transport.mcp_fetch import FetchPolicy
from .engine import serve_mcp_stream
from .tool_search_bridge import bridge_for
from .mcp_loop import declares_mcp, state_from_pipeline
from .prepare import (
    PreparedRequest,
    RequestRefused,
    _inject_stream_flags,
    prepare_request,
    with_required_headers,
)
from .preflight import (
    _run_preflight,
)

logger = get_logger()

#: What an in-band notice says when the converter refused a complete turn
#: (a terminal state the client's dialect cannot express): the upstream
#: finished, and blaming the stream would misdiagnose it.
_REFUSAL_MESSAGE = (
    "The upstream response ended in a state this endpoint cannot express: {reason}"
)


async def _write_back_stream_meta(
    request_log: Any,
    entry_id: str,
    profile: dict[str, Any],
    ttfb_ms: float | None,
) -> None:
    """Record what only the stream body knows, after the row already exists.

    Both writes are best-effort: a log that cannot take them must not turn a
    served response into a failed one.

    Args:
        request_log: The log the row went into.
        entry_id: The row to update.
        profile: Stream metrics to merge into the profile JSON.
        ttfb_ms: Milliseconds to the first chunk, or ``None`` if none came.
    """
    try:
        await request_log.update_profile(entry_id, profile)
    except Exception:
        logger.debug("Failed to write stream profile for %s", entry_id)
    # The column, not just the profile: the rate view reads it per row, and a
    # JSON lookup on every row would be a scan.
    try:
        await request_log.update_ttft(entry_id, ttfb_ms)
    except Exception:
        logger.debug("Failed to write ttft for %s", entry_id)


def _terminal_error_sse(
    source_provider: ProviderType,
    processor: Any,
    format_sse: Any,
    exc: BaseException,
) -> list[str]:
    """Build SSE text announcing that the upstream stream died mid-flight.

    Without this the socket simply closes and clients that wait for a
    terminal event (Codex waits for ``response.completed``) report a bare
    "stream closed before response.completed" with no upstream reason.

    Never raises: a failure to synthesize the notice must not replace the
    original exception, which carries the real diagnosis.

    Returns:
        SSE strings to yield, or an empty list if no notice applies.
    """
    # Unreachable while the caller catches Exception, since CancelledError
    # derives from BaseException. Kept so widening that clause later cannot
    # silently start writing to a client that has already hung up.
    if isinstance(exc, asyncio.CancelledError):
        return []

    try:
        ctx = getattr(processor, "source_context", None)
        if ctx is not None and ctx.is_ended:
            # Stream already reached its terminal event — the failure
            # happened during teardown, so a second one would corrupt it.
            return []

        response_id = getattr(ctx, "outbound_response_id", "") or ""
        status = 500
        message: str | None = None
        if getattr(exc, "reason", ""):
            # Not a gateway fault: the upstream produced a terminal state the
            # client's dialect has no finish reason for, so the JSON leg would
            # have answered 502.  Say the same in-band (#1237), carrying the id
            # the converter knew rather than the one the stream never learned.
            # The words for the status come from the shared classification
            # table, so this leg cannot drift from the JSON envelope.
            status = 502
            response_id = getattr(exc, "response_id", "") or response_id
            # The stream did not die: the turn arrived complete and the
            # gateway has no word for how it ended.  Saying "the upstream
            # stream ended before completion" would blame the wrong party.
            message = _REFUSAL_MESSAGE.format(reason=str(exc))

        events = build_stream_error_events(
            source_provider,
            str(exc) or exc.__class__.__name__,
            response_id=response_id,
            sequence_number=getattr(ctx, "next_sequence_number", None),
            status=status,
            message=message,
        )
        out = [format_sse(event) for event in events]
        if source_provider in (
            "chat_completions",
            "open_responses",
        ):
            out.append(format_sse_done())
        return out
    except Exception:
        logger.debug("Failed to build terminal error event", exc_info=True)
        return []


async def _write_back_stream_usage(
    processor: Any,
    entry_id: str | None,
    request_log: Any | None,
    metrics: Any | None,
    model: str,
    provider_name: str | None = None,
) -> None:
    """Extract accumulated token usage from the stream processor and persist it."""
    usage = getattr(processor, "get_accumulated_usage", lambda: None)()
    if not usage or not entry_id or request_log is None:
        return
    # The same normalization the non-streaming leg writes, so both legs fill a
    # row identically — the total included.
    columns = usage_columns(usage)
    if "input_tokens" not in columns and "output_tokens" not in columns:
        return
    try:
        await request_log.update_usage(entry_id, **columns)
    except Exception:
        logger.debug("Failed to write usage for %s", entry_id)
    if metrics is not None:
        metrics.record_usage(
            model=model,
            provider_name=provider_name,
            **columns,
        )


def _flush_and_finalize(
    processor: Any,
    format_sse: Any,
    source_provider: str,
    format_sse_done: Any,
) -> list[str]:
    """Flush deferred terminal events and append the SSE done sentinel."""
    tail = [format_sse(e) for e in processor.process_chunk(None)]
    if source_provider in ("chat_completions", "open_responses"):
        tail.append(format_sse_done())
    return tail


async def _close_quietly(stream: Any) -> None:
    """Close an abandoned upstream without letting the close replace the answer.

    A socket that went quiet is the one most likely to refuse a clean close;
    the 504 or the failover is the answer the client is owed either way.

    Args:
        stream: The upstream stream to release.
    """
    try:
        await stream.close()
    except Exception:  # noqa: BLE001 - the deadline's answer outranks the close
        logger.warning(
            "Closing the upstream after a deadline miss failed", exc_info=True
        )


async def _first_chunk_within_budget(
    *,
    budget_ms: int | None,
    stream: Any,
    sent_at: float,
) -> tuple[dict[str, Any] | None, AsyncIterator[dict[str, Any]], bool]:
    """Pull the upstream's first chunk, under the model's deadline if any.

    Args:
        budget_ms: The model's first-token budget, or ``None`` when it sets
            none.
        stream: The upstream stream the transport just opened.
        sent_at: ``time.perf_counter()`` taken before the request was sent; the
            budget is measured from there.

    Returns:
        ``(first_chunk, iterator, timed_out)``.  The iterator is the one the
        chunk was read from, so the caller continues where this stopped; an
        exhausted stream hands back ``None`` and is not a timeout.
    """
    iterator = stream.__aiter__()
    if budget_ms is None:
        return None, iterator, False
    remaining = budget_ms / 1000 - (time.perf_counter() - sent_at)
    try:
        chunk = await asyncio.wait_for(iterator.__anext__(), max(0.0, remaining))
    except asyncio.TimeoutError:
        return None, iterator, True
    except StopAsyncIteration:
        return None, iterator, False
    return chunk, iterator, False


@dataclass(frozen=True, slots=True)
class FirstTokenDeadline:
    """A lane that accepted the stream and sent nothing within the budget.

    Shaped like the refusal signals the failover path already takes: it only
    has to say, in words a request log can carry, why the request moved.
    """

    provider: str
    budget_ms: int

    @property
    def reason(self) -> str:
        """The words the profile records for this failure."""
        return f"no first token within {self.budget_ms} ms"


def _first_token_budget(selection: SelectionContext) -> int | None:
    """The model's first-token deadline in milliseconds, when it sets one.

    Args:
        selection: This request's routing context, which carries the model's
            block.

    Returns:
        The budget, or ``None`` when the model sets none.  A value the model
        does not set, or one the parser would have refused, never applies.
    """
    route = getattr(selection, "model_route", None)
    routing = getattr(route, "routing", None)
    budget = getattr(routing, "first_token_ms", None)
    return budget if isinstance(budget, int) and budget > 0 else None


async def _stream_chunks(
    stream: Any,
    chunk_iterator: AsyncIterator[dict[str, Any]] | None,
    first_chunk: dict[str, Any] | None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield the upstream's chunks, starting with the one the deadline pulled.

    The deadline path consumes the first chunk before the response exists;
    replaying it here keeps one place that sees every upstream event, so error
    detection, capture and the TTFB reading all still start at chunk one.

    Args:
        stream: The upstream stream, used when no iterator was handed over.
        chunk_iterator: The iterator the deadline already advanced, if any.
        first_chunk: The chunk that iterator produced, if any.

    Yields:
        The upstream's JSON chunks, in order.
    """
    if first_chunk is not None:
        yield first_chunk
    source = chunk_iterator if chunk_iterator is not None else stream
    async for item in source:
        yield item


def _lane_profile(stream: Any) -> dict[str, Any]:
    """Facts the transport alone knows, for the request-log profile.

    A lane that reports its own accounting (``claude_cli``'s native usage,
    cost and context window) exposes ``lane_profile()`` on its stream.  An
    HTTP stream has none, so the mapping is empty.  A failure to read it is
    a lost log fact, never a failed stream.

    Args:
        stream: The opened upstream stream.

    Returns:
        The lane's mapping, or an empty one.
    """
    reader = getattr(stream, "lane_profile", None)
    if not callable(reader):
        return {}
    try:
        return dict(reader())
    except Exception:  # noqa: BLE001 - a log fact must not fail a stream
        logger.debug("Failed to read lane profile", exc_info=True)
        return {}


async def _finish_stream_log(
    *,
    stream: Any,
    entry_id: str | None,
    request_log: Any | None,
    metrics: Any | None,
    processor: Any,
    reported_model: str,
    t0: float,
    chunk_count: int,
    ttfb_ms: float | None,
    stream_error: UpstreamStreamError | None,
    dump_ctx: DumpContext | None,
) -> None:
    """Write a finished stream's facts back to its request-log row.

    Best-effort: both write-backs already swallow their own failures, and a
    stream with no row has nothing to record.

    Args:
        stream: The upstream stream, read for its lane profile.
        entry_id: The row to update, if the request had one.
        request_log: The log holding the row.
        metrics: Optional metrics sink for the usage write-back.
        processor: The stream processor that accumulated the turn.
        reported_model: The model name to record.
        t0: When the stream generator started.
        chunk_count: Upstream chunks seen.
        ttfb_ms: Milliseconds to the first chunk, or ``None`` if none came.
        stream_error: The in-band error, or ``None`` when the turn completed.
        dump_ctx: The request's dump context, if any.
    """
    if not (entry_id and request_log is not None):
        return
    stream_profile: dict[str, Any] = {
        "stream_duration_ms": round((time.monotonic() - t0) * 1000, 2),
        "stream_chunks": chunk_count,
        "stream_complete": stream_error is None,
    }
    if ttfb_ms is not None:
        stream_profile["stream_ttfb_ms"] = ttfb_ms
    if stream_error is not None:
        stream_profile["stream_error"] = stream_error.message[:500]
    stream_profile.update(_lane_profile(stream))
    await _write_back_stream_meta(request_log, entry_id, stream_profile, ttfb_ms)
    await _write_back_stream_usage(
        processor,
        entry_id,
        request_log,
        metrics,
        reported_model,
        provider_name=dump_ctx.provider_name if dump_ctx else None,
    )


def _finish_stream_capture(
    *,
    capture_record: CapturedRequest | None,
    capture_state: CaptureState | None,
    stream: Any,
    upstream_chunks: list[dict[str, Any]] | None,
) -> None:
    """Hand a finished stream's upstream chunks to content capture.

    Args:
        capture_record: The record to complete, if capture is active.
        capture_state: The capture sink.
        stream: The upstream stream, read for its status code.
        upstream_chunks: The chunks accumulated for the record.
    """
    if capture_record is None or capture_state is None:
        return
    capture_record.upstream_response = upstream_chunks
    capture_record.status_code = getattr(stream, "status_code", 200)
    capture_state.record(capture_record)


@dataclass
class _StreamProgress:
    """What the event generator learns as it forwards a stream's chunks."""

    chunk_count: int = 0
    ttfb_ms: float | None = None
    stream_error: UpstreamStreamError | None = None


async def _forward_stream_chunks(
    *,
    source_provider: ProviderType,
    stream: Any,
    processor: Any,
    model: str,
    format_sse: Any,
    chunk_iterator: AsyncIterator[dict[str, Any]] | None,
    first_chunk: dict[str, Any] | None,
    t_stream_open: float,
    upstream_chunks: list[dict[str, Any]] | None,
    soft_error_patterns: tuple[SoftErrorPattern, ...],
    dump_ctx: DumpContext | None,
    entry_id: str | None,
    progress: _StreamProgress,
) -> AsyncIterator[str]:
    """Forward each upstream chunk as the client's SSE text.

    The first chunk also produces the time-to-first-byte reading, taken from
    the moment the upstream request was sent so it spans connect, headers and
    the chunk.  A detected in-band error ends the loop after its events.

    Args:
        source_provider: The client's dialect, used to build error events.
        stream: The opened upstream stream.
        processor: The stream processor that turns chunks into source events.
        model: The model name for error classification.
        format_sse: The source dialect's SSE formatter.
        chunk_iterator: The iterator the deadline already advanced, if any.
        first_chunk: The chunk that iterator produced, if any.
        t_stream_open: When the upstream request was sent.
        upstream_chunks: Where to accumulate chunks for capture, if enabled.
        soft_error_patterns: Error markers the route treats as failures.
        dump_ctx: The request's dump context, if any.
        entry_id: The request-log row, if any.
        progress: The counters and readings to update.

    Yields:
        SSE strings for the client.
    """
    async for chunk in _stream_chunks(stream, chunk_iterator, first_chunk):
        if progress.chunk_count == 0:
            progress.ttfb_ms = round((time.perf_counter() - t_stream_open) * 1000, 2)
        progress.chunk_count += 1
        if upstream_chunks is not None:
            upstream_chunks.append(chunk)

        progress.stream_error = await _detect_stream_chunk_error(
            chunk,
            soft_error_patterns=soft_error_patterns,
            stream_status=getattr(stream, "status_code", 200),
            model=model,
            dump_ctx=dump_ctx,
            entry_id=entry_id,
        )
        if progress.stream_error is not None:
            for event in build_stream_error_events(
                source_provider,
                progress.stream_error.message,
                code=progress.stream_error.code,
                request_id=progress.stream_error.request_id or "",
            ):
                yield format_sse(event)
            break

        for source_event in processor.process_chunk(chunk):
            yield format_sse(source_event)


async def _stream_event_generator(
    *,
    breaker: CircuitBreaker | None = None,
    source_provider: ProviderType,
    stream: Any,
    processor: Any,
    model: str,
    format_sse: Any,
    chunk_iterator: AsyncIterator[dict[str, Any]] | None = None,
    first_chunk: dict[str, Any] | None = None,
    started_at: float | None = None,
    reported_model: str | None = None,
    entry_id: str | None = None,
    request_log: Any | None = None,
    metrics: Any | None = None,
    capture_record: CapturedRequest | None = None,
    capture_state: CaptureState | None = None,
    dump_ctx: DumpContext | None = None,
    soft_error_patterns: tuple[SoftErrorPattern, ...] = (),
) -> AsyncIterator[str]:
    """Stream SSE events from an already-opened upstream stream.

    The caller (``handle_streaming``) is responsible for opening the upstream
    connection and checking for immediate errors *before* constructing the
    ``StreamingResponse``.  This ensures the HTTP status code sent to the
    client reflects the upstream status (e.g. 400 for token-limit errors)
    rather than always being 200.
    """
    reported_model = reported_model or model
    progress = _StreamProgress()
    t0 = time.monotonic()
    # The clock the first chunk is measured against: the moment the upstream
    # request was sent, so the reading spans connect, headers and the chunk,
    # the same way the deadline does.
    t_stream_open = started_at if started_at is not None else time.perf_counter()
    upstream_chunks: list[dict[str, Any]] | None = (
        [] if capture_record is not None else None
    )

    try:
        async with stream:
            async for sse_text in _forward_stream_chunks(
                source_provider=source_provider,
                stream=stream,
                processor=processor,
                model=model,
                format_sse=format_sse,
                chunk_iterator=chunk_iterator,
                first_chunk=first_chunk,
                t_stream_open=t_stream_open,
                upstream_chunks=upstream_chunks,
                soft_error_patterns=soft_error_patterns,
                dump_ctx=dump_ctx,
                entry_id=entry_id,
                progress=progress,
            ):
                yield sse_text

        # Flush any deferred terminal events and append the SSE [DONE]
        # sentinel for OpenAI-family formats.
        for sse_text in _flush_and_finalize(
            processor, format_sse, source_provider, format_sse_done
        ):
            yield sse_text

        log_stream_summary(
            model=model,
            duration_s=time.monotonic() - t0,
            chunk_count=progress.chunk_count,
        )
    except Exception as exc:
        progress.stream_error = UpstreamStreamError(message=str(exc))
        for sse_text in _terminal_error_sse(
            source_provider, processor, format_sse, exc
        ):
            yield sse_text
        raise
    finally:
        if breaker is not None:
            if progress.stream_error and (progress.stream_error.status or 502) >= 500:
                breaker.record_failure()
            else:
                breaker.record_success()
        await _finish_stream_log(
            stream=stream,
            entry_id=entry_id,
            request_log=request_log,
            metrics=metrics,
            processor=processor,
            reported_model=reported_model,
            t0=t0,
            chunk_count=progress.chunk_count,
            ttfb_ms=progress.ttfb_ms,
            stream_error=progress.stream_error,
            dump_ctx=dump_ctx,
        )
        _finish_stream_capture(
            capture_record=capture_record,
            capture_state=capture_state,
            stream=stream,
            upstream_chunks=upstream_chunks,
        )


async def _connection_failure_stream(
    config: Any | None,
    selection: SelectionContext,
    route: ResolvedRoute,
    body: dict[str, Any],
    *,
    provider_info: ProviderInfo,
    exc: UpstreamConnectionError,
    target_body: dict[str, Any],
    reported_model: str | None,
    transport: UpstreamTransport,
    resolver: TransportResolver | None,
    metadata_store: ProviderMetadataStore | None,
    extra_headers: dict[str, str] | None,
    entry_id: str | None,
    request_log: Any | None,
    metrics: Any | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    preflight_token_count: bool,
    profile: dict[str, Any],
    budget: FailoverBudget,
) -> tuple[Response | StreamingResponse, dict[str, Any]]:
    """Answer a stream whose upstream host could not be reached.

    The streaming form of :func:`proxy.engine._connection_failure`: another
    lane first, the 502 otherwise.  Nothing has been written to the client at
    this point, so the second answer is still honest.
    """
    failed_over = await _connection_failover_stream(
        config,
        selection,
        route,
        body,
        provider_info=provider_info,
        exc=exc,
        reported_model=reported_model,
        transport=transport,
        resolver=resolver,
        metadata_store=metadata_store,
        extra_headers=extra_headers,
        entry_id=entry_id,
        request_log=request_log,
        metrics=metrics,
        persistence=persistence,
        capture_state=capture_state,
        preflight_token_count=preflight_token_count,
        profile=profile,
        budget=budget,
    )
    if failed_over is not None:
        return failed_over
    return (
        await _connection_error_response(
            exc,
            body=body,
            target_body=target_body,
            route=route,
            provider_info=provider_info,
            persistence=persistence,
            entry_id=entry_id,
            extra_headers=extra_headers,
            capture_state=capture_state,
            error_phase="stream_header",
        ),
        profile,
    )


async def _connection_failover_stream(
    config: Any | None,
    selection: SelectionContext,
    route: ResolvedRoute,
    body: dict[str, Any],
    *,
    provider_info: ProviderInfo,
    exc: UpstreamConnectionError,
    reported_model: str | None,
    transport: UpstreamTransport,
    resolver: TransportResolver | None,
    metadata_store: ProviderMetadataStore | None,
    extra_headers: dict[str, str] | None,
    entry_id: str | None,
    request_log: Any | None,
    metrics: Any | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    preflight_token_count: bool,
    profile: dict[str, Any],
    budget: FailoverBudget,
) -> tuple[Response | StreamingResponse, dict[str, Any]] | None:
    """Try a stream the upstream host never answered on another lane.

    See :func:`proxy.engine._connection_failover`: one decision, kept out of a
    handler that already carries too many.
    """
    attempt = attempt_upstream(
        config,
        provider_info,
        route=route,
        model=selection.model,
        selection=selection,
    )
    return await _failover_stream(
        config,
        selection,
        route,
        body,
        reported_model=reported_model,
        decision=connection_refusal_decision(
            provider_info,
            exc,
            rate_limit=attempt.rate_limit,
            lane=attempt.lane,
        ),
        transport=transport,
        resolver=resolver,
        metadata_store=metadata_store,
        extra_headers=extra_headers,
        entry_id=entry_id,
        request_log=request_log,
        metrics=metrics,
        persistence=persistence,
        capture_state=capture_state,
        preflight_token_count=preflight_token_count,
        profile=profile,
        budget=budget,
    )


async def _failover_stream(
    config: Any | None,
    selection: SelectionContext,
    route: ResolvedRoute,
    body: dict[str, Any],
    *,
    reported_model: str | None,
    decision: Any,
    transport: UpstreamTransport,
    resolver: TransportResolver | None = None,
    metadata_store: ProviderMetadataStore | None,
    extra_headers: dict[str, str] | None,
    entry_id: str | None,
    request_log: Any | None,
    metrics: Any | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    preflight_token_count: bool,
    profile: dict[str, Any],
    budget: FailoverBudget,
) -> tuple[Response | StreamingResponse, dict[str, Any]] | None:
    """Serve this stream from another lane or provider, before the first event.

    Reached only while the upstream has refused and nothing has been written
    to the client, which is what makes the second answer honest.

    Returns:
        The attempt's response and this request's merged profile, or ``None``
        when there will not be one.
    """
    prepared = prepare_failover(
        config, selection, route, body, decision=decision, budget=budget
    )
    if prepared is None:
        return None
    new_route, new_pinfo, retry_body, next_budget = prepared
    sub_profile: dict[str, Any] = {}
    # The lane is resolved inside ``handle_streaming`` (``_lane_for_prepared``),
    # against the provider it was handed; resolving it here too would be the
    # same lookup twice, and the first could never be observed.
    try:
        response, sub_profile = await handle_streaming(
            new_route,
            new_pinfo,
            retry_body,
            reported_model=reported_model,
            transport=transport,
            resolver=resolver,
            metadata_store=metadata_store,
            extra_headers=extra_headers,
            entry_id=entry_id,
            request_log=request_log,
            metrics=metrics,
            persistence=persistence,
            capture_state=capture_state,
            preflight_token_count=preflight_token_count,
            selection=selection,
            config=config,
            _failover_budget=next_budget,
        )
    finally:
        # Same rule as the non-streaming path: whichever provider ran owns
        # the outcome, including a failure.
        record_failover(
            profile,
            route=route,
            new_route=new_route,
            decision=decision,
            sub_profile=sub_profile,
        )
    return response, profile


async def _prepare_or_serve_mcp(
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    *,
    store: ProviderMetadataStore,
    transport: UpstreamTransport,
    resolver: TransportResolver | None,
    extra_headers: dict[str, str] | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    entry_id: str | None,
    selection: SelectionContext,
    profile: dict[str, Any],
    config: Any | None,
) -> tuple[
    PreparedRequest | None, tuple[Response | StreamingResponse, dict[str, Any]] | None
]:
    """Prepare the request, or serve it from the MCP loop when it needs one.

    A client that declares an MCP server may need the loop (see
    ``serve_mcp_stream``); only such a request pays for the early look, and a
    request that turns out not to need it keeps what the look prepared.

    Returns:
        ``(prepared, None)`` for the ordinary path, or ``(None, served)`` when
        the loop answered.

    Raises:
        RequestRefused: The conversion refused the request.
    """

    bridge = bridge_for(route, body, config)

    async def prepare(*, quiet: bool = False) -> PreparedRequest:
        return await prepare_request(
            route,
            provider_info,
            body,
            metadata_store=store,
            persistence=persistence,
            entry_id=entry_id,
            selection=selection,
            profile=profile,
            config=config,
            quiet=quiet,
            tool_search_bridge=bridge,
        )

    if not declares_mcp(route.source_provider, body) and bridge is None:
        return await prepare(), None
    # The look is quiet: when the loop serves the request, its steps convert
    # and report for themselves, and an approval the gateway settles is not a
    # loss.  A request that keeps what the look prepared reports it here.
    prepared = await prepare(quiet=True)
    needs_loop = state_from_pipeline(
        prepared.pipeline, FetchPolicy(), ExecPolicy()
    ) is not None or (bridge is not None and bridge.synthetic_name)
    if not needs_loop:
        prepared.pipeline.warnings.start_logging()
        return prepared, None
    served = await serve_mcp_stream(
        route,
        provider_info,
        body,
        transport=transport,
        resolver=resolver,
        metadata_store=store,
        extra_headers=extra_headers,
        persistence=persistence,
        capture_state=capture_state,
        entry_id=entry_id,
        selection=selection,
        config=config,
        tool_search_bridge=bridge,
    )
    return None, served


def _lane_for_prepared(
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    transport: UpstreamTransport,
    resolver: TransportResolver | None,
) -> tuple[UpstreamTransport, Response | None]:
    """Resolve the lane for the prepared provider, or the 503 to return."""
    if resolver is None:
        return transport, None
    try:
        return resolver.for_provider(provider_info), None
    except MissingLaneTransport as exc:
        response = error_response_for_source(
            route.source_provider,
            503,
            lane_missing_message(exc.provider_name, exc.transport_key),
        )
        return transport, response


async def _preflight_tokens_for_stream(
    enabled: bool,
    route: ResolvedRoute,
    transport: UpstreamTransport,
    provider_info: ProviderInfo,
    target_body: dict[str, Any],
    model: str,
    extra_headers: dict[str, str] | None,
) -> int | None:
    """Count the converted input before streaming, when preflight is asked for."""
    if not enabled or route.source_provider == route.target_provider:
        return None
    return await _run_preflight(
        transport,
        provider_info,
        target_body,
        route.target_provider,
        model,
        extra_headers=extra_headers,
    )


def _note_preflight_usage(processor: Any, input_tokens: int | None) -> None:
    """Attach the preflight token count when the source stream can report it."""
    if input_tokens is not None:
        ctx = getattr(processor, "source_context", None)
        if ctx is not None:
            ctx.preflight_usage = {"prompt_tokens": input_tokens}


async def handle_streaming(  # noqa: C901
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    *,
    reported_model: str | None = None,
    transport: UpstreamTransport,
    resolver: TransportResolver | None = None,
    metadata_store: ProviderMetadataStore | None = None,
    extra_headers: dict[str, str] | None = None,
    entry_id: str | None = None,
    request_log: Any | None = None,
    metrics: Any | None = None,
    persistence: Any | None = None,
    capture_state: CaptureState | None = None,
    preflight_token_count: bool = False,
    selection: SelectionContext,
    config: Any | None = None,
    _failover_budget: FailoverBudget | None = None,
) -> tuple[Response | StreamingResponse, dict[str, Any]]:
    """Streaming proxy: convert -> forward -> stream-convert back -> SSE.

    ``config`` enables cross-provider failover on a quota refusal.  It can only
    happen here, before the ``StreamingResponse`` exists: once the first event
    is on the wire the answer cannot be retracted, so a mid-stream failure ends
    the client's stream with its code (see #1060).

    The model's ``first_token_ms`` is enforced at the same point: the first
    upstream chunk is pulled under that deadline, and a lane that misses it is
    closed before anything reaches the client, so the request can still move
    to another provider or answer ``504``.

    Opens the upstream connection *before* constructing the
    ``StreamingResponse`` so that immediate errors (4xx/5xx from the
    upstream) are returned with the correct HTTP status code instead of
    being buried inside an SSE event on an HTTP 200 response.

    Returns:
        A ``(response, profile)`` tuple.  The profile dict contains
        request-phase timing data.  Stream-phase metrics (TTFB,
        duration, chunks) are written back to the request log entry
        after the stream completes.
    """
    store = metadata_store or _default_metadata_store
    budget = _failover_budget or FailoverBudget()
    profile: dict[str, Any] = {}
    # model was already injected into body by app.py, and app.py rewrites it to
    # the upstream id before calling us.  ``reported_model`` carries the name
    # the client asked for, so usage is grouped under the model the user named
    # rather than under whatever the upstream calls it.
    try:
        prepared, served = await _prepare_or_serve_mcp(
            route,
            provider_info,
            body,
            store=store,
            transport=transport,
            resolver=resolver,
            extra_headers=extra_headers,
            persistence=persistence,
            capture_state=capture_state,
            entry_id=entry_id,
            selection=selection,
            profile=profile,
            config=config,
        )
    except RequestRefused as refused:
        return refused.response, refused.profile
    if served is not None:
        return served
    assert prepared is not None
    pipeline = prepared.pipeline
    target_body = prepared.target_body
    provider_info = prepared.provider_info
    model = prepared.model
    extra_headers = with_required_headers(extra_headers, pipeline)
    reported_model = reported_model or model

    # ``prepared.provider_info`` may be a copy with a rewritten upstream URL;
    # resolve its lane again so a failover to a different provider uses that
    # provider's transport, not the one that started this request.
    lane_transport, lane_error = _lane_for_prepared(
        route, provider_info, transport, resolver
    )
    if lane_error is not None:
        return lane_error, profile

    # Preflight: get exact input_tokens before streaming (opt-in)
    _preflight_input_tokens = await _preflight_tokens_for_stream(
        preflight_token_count,
        route,
        lane_transport,
        provider_info,
        target_body,
        model,
        extra_headers,
    )

    # Phase 3: Open upstream connection and check for immediate errors
    # *before* committing to a 200 StreamingResponse.
    # Wrapped in a retry loop: on 401 from a token_command provider,
    # reactively refresh the token and retry once.
    upstream_url = provider_info.upstream_url(model, stream=True)
    target_body = _inject_stream_flags(route.target_provider, target_body, stream=True)
    stream = None
    stream_error_text: str | None = None
    stream_error_code: int = 0
    attempt = attempt_upstream(
        config,
        provider_info,
        route=route,
        model=selection.model,
        selection=selection,
    )
    for _attempt in range(2):
        rejection = start_attempt(route.provider_name)
        if rejection is not None:
            return rejection, profile
        t_connect = time.perf_counter()
        try:
            stream = await lane_transport.send_streaming(
                provider_info,
                upstream_url,
                target_body,
                extra_headers=extra_headers,
            )
        except UpstreamConnectionError as exc:
            finish_attempt(502)
            profile["stream_connect_ms"] = round(
                (time.perf_counter() - t_connect) * 1000, 2
            )
            return await _connection_failure_stream(
                config,
                selection,
                route,
                body,
                provider_info=provider_info,
                exc=exc,
                target_body=target_body,
                reported_model=reported_model,
                transport=lane_transport,
                resolver=resolver,
                metadata_store=store,
                extra_headers=extra_headers,
                entry_id=entry_id,
                request_log=request_log,
                metrics=metrics,
                persistence=persistence,
                capture_state=capture_state,
                preflight_token_count=preflight_token_count,
                profile=profile,
                budget=budget,
            )

        profile["stream_connect_ms"] = round(
            (time.perf_counter() - t_connect) * 1000, 2
        )

        if not stream.is_error:
            from ..quota.service import clear_upstream_rate_limit

            clear_upstream_rate_limit(provider_info)
            attempt.served()
            stream_error_text = None
            break

        # Read and close the error stream before deciding on retry
        stream_error_text = await stream.read_error()
        stream_error_code = stream.status_code
        await stream.close()

        finish_attempt(stream_error_code)
        decision = await decide_on_refusal(
            provider_info,
            stream_error_code,
            stream_error_text,
            route.source_provider,
            rate_limit=attempt.rate_limit,
            lane=attempt.lane,
            error_class_rules=route.error_class_rules,
        )
        if decision.action is RefusalAction.RETURN:
            assert decision.response is not None
            return decision.response, profile
        if decision.action is RefusalAction.RETRY:
            continue
        # Nothing was written to the client yet, so another provider can still
        # answer — if this model opted in and has one.
        if decision.action is RefusalAction.FAILOVER:
            failed_over = await _failover_stream(
                config,
                selection,
                route,
                body,
                reported_model=reported_model,
                decision=decision,
                transport=lane_transport,
                resolver=resolver,
                metadata_store=store,
                extra_headers=extra_headers,
                entry_id=entry_id,
                request_log=request_log,
                metrics=metrics,
                persistence=persistence,
                capture_state=capture_state,
                preflight_token_count=preflight_token_count,
                profile=profile,
                budget=budget,
            )
            if failed_over is not None:
                return failed_over
        break

    # Application-level error — upstream returned a valid HTTP response with
    # a 4xx/5xx status.  Pass the original body through as-is so the client
    # SDK can parse the real error (e.g. "context_length_exceeded").
    # Note: streaming errors only provide the error as a decoded string
    # (via stream.read_error()), not separate raw bytes + parsed dict like
    # the non-streaming path.  We pass the string for both raw_content and
    # error_text; sanitize_upstream_error() accepts str | bytes.
    if stream_error_text is not None:
        return (
            await _upstream_error_passthrough(
                stream_error_code,
                stream_error_text,
                stream_error_text,
                None,
                body=body,
                target_body=target_body,
                route=route,
                provider_info=provider_info,
                persistence=persistence,
                entry_id=entry_id,
                extra_headers=extra_headers,
                capture_state=capture_state,
                error_phase="stream_header",
                is_streaming=True,
                tool_name_collisions=pipeline.tool_name_collisions,
                tool_name_map=pipeline.tool_name_map,
            ),
            profile,
        )

    assert stream is not None

    # A lane that returns headers and then goes quiet is as unusable as one
    # that refused.  The first chunk is pulled here, while nothing has been
    # written to the client, which is the only point at which another lane
    # can still answer.
    budget_ms = _first_token_budget(selection)
    first_chunk, chunk_iterator, timed_out = await _first_chunk_within_budget(
        budget_ms=budget_ms, stream=stream, sent_at=t_connect
    )
    if timed_out:
        assert budget_ms is not None  # only a budget can time out
        finish_attempt(504)
        profile["first_token_timeout_ms"] = budget_ms
        await _close_quietly(stream)
        logger.warning(
            "First-token deadline of %d ms missed on %s for model %s",
            budget_ms,
            route.provider_name,
            selection.model,
        )
        failed_over = await _failover_stream(
            config,
            selection,
            route,
            body,
            reported_model=reported_model,
            # A lane that accepted the stream and then went quiet is a
            # content-level failure: its siblings may still answer.
            decision=RefusalDecision(
                RefusalAction.FAILOVER,
                signal=FirstTokenDeadline(route.provider_name, budget_ms),
                scope=RefusalScope.LANE,
            ),
            transport=lane_transport,
            resolver=resolver,
            metadata_store=store,
            extra_headers=extra_headers,
            entry_id=entry_id,
            request_log=request_log,
            metrics=metrics,
            persistence=persistence,
            capture_state=capture_state,
            preflight_token_count=preflight_token_count,
            profile=profile,
            budget=budget,
        )
        if failed_over is not None:
            return failed_over
        return (
            await _first_token_timeout_response(
                body=body,
                target_body=target_body,
                route=route,
                provider_info=provider_info,
                persistence=persistence,
                entry_id=entry_id,
                capture_state=capture_state,
                budget_ms=budget_ms,
            ),
            profile,
        )

    # Phase 4: No error — create stream processor and return SSE response
    processor = pipeline.create_stream_processor(
        on_ir_event=store.cache_from_stream_event,
    )

    _note_preflight_usage(processor, _preflight_input_tokens)

    format_sse = SSE_FORMATTERS[route.source_provider]

    # Build a partial capture record if content capture is active.
    # The generator will fill in upstream_response and status_code
    # after the stream completes.
    _capture_record: CapturedRequest | None = None
    if capture_state is not None and capture_state.enabled:
        _capture_record = CapturedRequest(
            original_request=body,
            converted_body=target_body,
            request_id=(extra_headers.get("x-request-id", "") if extra_headers else ""),
            model=model,
            source_provider=route.source_provider,
            target_provider=route.target_provider,
            is_stream=True,
        )

    return (
        StreamingResponse(
            _stream_event_generator(
                breaker=detach_stream_breaker(),
                source_provider=route.source_provider,
                stream=stream,
                chunk_iterator=chunk_iterator,
                first_chunk=first_chunk,
                started_at=t_connect,
                processor=processor,
                model=model,
                reported_model=reported_model,
                format_sse=format_sse,
                entry_id=entry_id,
                request_log=request_log,
                metrics=metrics,
                capture_record=_capture_record,
                capture_state=capture_state,
                dump_ctx=DumpContext(
                    persistence=persistence,
                    request_body=body,
                    converted_body=target_body,
                    source_provider=route.source_provider,
                    target_provider=route.target_provider,
                    provider_name=route.provider_name,
                    upstream_url=str(provider_info.base_url),
                    tool_name_collisions=pipeline.tool_name_collisions,
                ),
                soft_error_patterns=route.soft_error_patterns,
            ),
            content_type="text/event-stream",
        ),
        profile,
    )
