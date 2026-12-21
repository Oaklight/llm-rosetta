"""The non-streaming request path; the stages it shares with streaming are in :mod:`.prepare`."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from llm_rosetta.api import (
    ConversionError,
    ConversionPipeline,
    UnrepresentableFinishReason,
)
from llm_rosetta.contracts.routing import ResolvedRoute

from llm_rosetta_gateway._vendor.httpserver import (
    JSONResponse,
    Response,
    StreamingResponse,
)
from llm_rosetta_gateway.observability.capture import CapturedRequest, CaptureState
from llm_rosetta_gateway.observability.error_dump import dump_error

from ..observability.logging import (
    get_logger,
    log_response,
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
from .errors import (
    RefusalAction,
    _connection_error_response,
    _detect_stream_chunk_error,
    _soft_error_response,
    _upstream_error_passthrough,
    connection_refusal_decision,
    decide_on_refusal,
    error_response_for_source,
    inference_error_response,
)
from .stream_reads import (
    buffered_chunks,
    close_quietly,
    open_stream,
    FirstEventExpired,
    missed_first_event,
)
from .lifecycle import finish_attempt, start_attempt
from .attempt import attempt_upstream
from .failover import (
    FailoverBudget,
    failover_candidates,
    failover_attempt,
)
from .fidelity import (
    _fidelity_check_and_dump,
)
from .metadata import (
    ProviderMetadataStore,
    metadata_store_or_default,
    route_scope,
)
from ..transport.mcp_exec import ExecPolicy
from ..transport.mcp_fetch import FetchPolicy
from .mcp_approval import ApprovalError, carries_approvals, release
from .mcp_loop import (
    BRIDGE_SERVER,
    Budget,
    McpRequestState,
    McpServer,
    adapter_for,
    run_loop,
    state_from_pipeline,
)
from .tool_search_bridge import adapter_with_bridge, bridge_for
from .prepare import (
    RequestRefused,
    _inject_stream_flags,
    prepare_request,
    with_required_headers,
)

logger = get_logger()


async def _connection_failure(
    config: Any | None,
    selection: SelectionContext,
    route: ResolvedRoute,
    body: dict[str, Any],
    *,
    provider_info: ProviderInfo,
    exc: UpstreamConnectionError,
    target_body: dict[str, Any],
    transport: UpstreamTransport,
    resolver: TransportResolver | None,
    metadata_store: ProviderMetadataStore | None,
    extra_headers: dict[str, str] | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    entry_id: str | None,
    profile: dict[str, Any],
    budget: FailoverBudget,
) -> tuple[Response, dict[str, Any]]:
    """Answer a request whose upstream host could not be reached.

    Another lane is tried first when the model opted in and has one left; the
    502 is what the client gets otherwise.  Split from the handler because it
    is one decision in a row of them, and the handler is the row.
    """
    failed_over = await _connection_failover(
        config,
        selection,
        route,
        body,
        provider_info=provider_info,
        exc=exc,
        transport=transport,
        resolver=resolver,
        metadata_store=metadata_store,
        extra_headers=extra_headers,
        persistence=persistence,
        capture_state=capture_state,
        entry_id=entry_id,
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
        ),
        profile,
    )


async def _connection_failover(
    config: Any | None,
    selection: SelectionContext,
    route: ResolvedRoute,
    body: dict[str, Any],
    *,
    provider_info: ProviderInfo,
    exc: UpstreamConnectionError,
    transport: UpstreamTransport,
    resolver: TransportResolver | None,
    metadata_store: ProviderMetadataStore | None,
    extra_headers: dict[str, str] | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    entry_id: str | None,
    profile: dict[str, Any],
    budget: FailoverBudget,
) -> tuple[Response, dict[str, Any]] | None:
    """Try a request the upstream host never answered on another lane.

    A transport failure carries no upstream status, so it earns the same
    treatment as any other capacity refusal: it is counted against the lane and
    offered to failover.  Split out of the handler because it is one decision,
    and the handler is where a dozen of them meet.

    Returns:
        The attempt's response and merged profile, or ``None`` when the model
        has not opted in or nothing else can serve.
    """
    attempt = attempt_upstream(
        config,
        provider_info,
        route=route,
        model=selection.model,
        selection=selection,
    )
    return await _failover_response(
        config,
        selection,
        route,
        body,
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
        persistence=persistence,
        capture_state=capture_state,
        entry_id=entry_id,
        profile=profile,
        budget=budget,
    )


async def _failover_response(
    config: Any | None,
    selection: SelectionContext,
    route: ResolvedRoute,
    body: dict[str, Any],
    *,
    decision: Any,
    transport: UpstreamTransport,
    resolver: TransportResolver | None = None,
    metadata_store: ProviderMetadataStore | None,
    extra_headers: dict[str, str] | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    entry_id: str | None,
    profile: dict[str, Any],
    budget: FailoverBudget,
) -> tuple[Response, dict[str, Any]] | None:
    """Serve the request from another lane or provider after a refusal.

    Returns:
        The attempt's response and this request's merged profile, or ``None``
        when there will not be one — failover is off for this model, the
        budget is spent, or nothing else can serve.  The caller then reports
        the upstream's own refusal.
    """
    for new_route, new_pinfo, retry_body, next_budget in failover_candidates(
        config, selection, route, body, decision=decision, budget=budget
    ):
        try:
            new_transport = (
                resolver.for_provider(new_pinfo) if resolver is not None else transport
            )
        except MissingLaneTransport as exc:
            response = error_response_for_source(
                new_route.source_provider,
                503,
                lane_missing_message(exc.provider_name, exc.transport_key),
            )
            return response, profile
        with failover_attempt(profile, route, new_route, decision) as details:
            response, sub_profile = await handle_non_streaming(
                new_route,
                new_pinfo,
                retry_body,
                transport=new_transport,
                resolver=resolver,
                metadata_store=metadata_store,
                extra_headers=extra_headers,
                persistence=persistence,
                capture_state=capture_state,
                entry_id=entry_id,
                selection=selection,
                config=config,
                _failover_budget=next_budget,
            )
            details.update(sub_profile)
            return response, profile
    return None


async def close_resources(
    *,
    transport: UpstreamTransport | None = None,
    metadata_store: ProviderMetadataStore | None = None,
) -> None:
    """Close transport and clear metadata store (called on app shutdown)."""
    if transport is not None:
        await transport.close()
    metadata_store_or_default(metadata_store).clear()


def _stream_envelope(route: ResolvedRoute) -> dict[str, Any]:
    """The echo fields a source dialect's stream will supply, as a body keeps them.

    The catalog names them per format (``FormatSpec.stream_echo_fields``), so
    the gateway does not have to know which dialect repeats which field: a
    Responses stream declares none and the envelope stays empty.  Only chat
    routes reach the stream-required bridge, so the model type is ``llm``.
    """
    from llm_rosetta.api import spec_for

    spec = spec_for("llm", route.source_provider)
    fields = spec.stream_echo_fields if spec is not None else ()
    return dict.fromkeys(fields)


def _gather_echo_fields(chunk: dict[str, Any], envelope: dict[str, Any]) -> None:
    """Keep the echo fields *chunk* states, once each.

    A Chat-compatible stream repeats them on every chunk, so the first chunk
    that states one settles it.  A field the stream never states stays absent
    rather than becoming a guess.
    """
    for key in envelope:
        if envelope[key] is None and chunk.get(key) is not None:
            envelope[key] = chunk[key]


async def _folded_response(
    pipeline: ConversionPipeline,
    ir_events: list[dict[str, Any]],
    *,
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    target_body: dict[str, Any],
    model: str,
    persistence: Any | None,
    entry_id: str | None,
    profile: dict[str, Any],
    envelope: dict[str, Any] | None = None,
) -> dict[str, Any] | Response:
    """Fold a stream-required upstream's events into the source client's body.

    Args:
        envelope: Response-level facts the source stream's chunks carried and
            no IR event does (``service_tier``, ``system_fingerprint``).

    Returns:
        The source-format response body, or the error ``Response`` to send
        when the source writer refuses the folded turn (a terminal state that
        dialect cannot express).  The dump is written here so the JSON bridge
        and the ordinary JSON path report a refusal the same way.
    """
    try:
        return pipeline.convert_stream_events(ir_events, response=envelope)
    except (ConversionError, UnrepresentableFinishReason) as exc:
        profile.update(pipeline.profile)
        await dump_error(
            persistence,
            request_body=body,
            response_text=str(exc),
            converted_body=target_body,
            model=model,
            source_provider=route.source_provider,
            target_provider=route.target_provider,
            provider_name=route.provider_name,
            status_code=502,
            error_phase="response",
            upstream_url=str(provider_info.base_url),
            request_log_id=entry_id,
        )
        return error_response_for_source(route.source_provider, 502, str(exc))


@dataclass
class _BufferedResponse:
    ir_events: list[dict[str, Any]]
    events: list[dict[str, Any]]
    envelope: dict[str, Any]
    usage: dict[str, Any] | None


async def _buffer_response(
    chunks: AsyncIterator[dict[str, Any]],
    *,
    pipeline: ConversionPipeline,
    route: ResolvedRoute,
    model: str,
    entry_id: str | None,
    stream: Any,
) -> _BufferedResponse | Response:
    """Keep one attempt's events private until its upstream stream completes."""
    ir_events: list[dict[str, Any]] = []
    processor = pipeline.create_stream_processor(on_ir_event=ir_events.append)
    events: list[dict[str, Any]] = []
    envelope = _stream_envelope(route)
    try:
        async for chunk in chunks:
            embedded = inference_error_response(
                route, chunk, getattr(stream, "retry_after", None)
            )
            if embedded is not None:
                return embedded
            stream_error = await _detect_stream_chunk_error(
                chunk,
                soft_error_patterns=route.soft_error_patterns,
                stream_status=stream.status_code,
                model=model,
                dump_ctx=None,
                entry_id=entry_id,
            )
            if stream_error is not None:
                return error_response_for_source(
                    route.source_provider, 502, stream_error.message
                )
            _gather_echo_fields(chunk, envelope)
            events.extend(processor.process_chunk(chunk))
    finally:
        await close_quietly(stream)
    try:
        events.extend(processor.process_chunk(None))
    except Exception:  # noqa: BLE001 - a flush failure is not a lost reply
        logger.debug("Stream flush failed during reassembly", exc_info=True)

    usage = getattr(processor, "get_accumulated_usage", lambda: None)()
    return _BufferedResponse(ir_events, events, envelope, usage)


async def _non_streaming_from_stream(  # noqa: C901 - one branch per refusal kind
    *,
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    pipeline: ConversionPipeline,
    target_body: dict[str, Any],
    body: dict[str, Any],
    model: str,
    transport: UpstreamTransport,
    resolver: TransportResolver | None = None,
    metadata_store: ProviderMetadataStore | None,
    extra_headers: dict[str, str] | None,
    persistence: Any | None,
    capture_state: CaptureState | None,
    entry_id: str | None,
    profile: dict[str, Any],
    selection: SelectionContext | None = None,
    config: Any | None = None,
    _failover_budget: FailoverBudget | None = None,
) -> tuple[Response, dict[str, Any]]:
    """Serve a non-streaming client from an upstream that only streams.

    A shim declares ``connection.stream_required`` when the vendor refuses
    ``stream: false``.  The request is sent as a stream, the IR events the
    processor produces are folded back into the response they describe, and
    that response is written in the client's own dialect and returned as
    ordinary JSON.

    The fold is format-agnostic, so one implementation serves every source
    format — Chat Completions, Messages, Responses, Google and Interactions
    alike.  It is the same response leg a JSON upstream's answer takes
    (:meth:`ConversionPipeline.convert_stream_events`), so a synthesized reply
    cannot disagree with a real one about the turn's content or its terminal
    reason.

    A refused attempt is classified exactly as on the other two paths: a 401
    a refresh can fix is retried, an in-band quota refusal demotes the
    credential, and a provider with nothing left hands the request to another
    one when the model opted in.  Nothing has reached the client here, so
    failover is always still possible.

    Args:
        selection: This request's routing state.  ``None`` disables failover,
            which is what a bare handler call (a test) gets.
        config: The live config; with *selection*, enables failover.
        _failover_budget: What a failover has already spent.  Set on a retry,
            so the next refusal only gets what is left of the budget.
    """
    budget = _failover_budget or FailoverBudget()
    target_body = _inject_stream_flags(route.target_provider, target_body, stream=True)
    upstream_url = provider_info.upstream_url(model, stream=True)
    stream = None
    error_text = ""
    attempt = attempt_upstream(
        config,
        provider_info,
        route=route,
        model=selection.model if selection else model,
        selection=selection,
    )
    for _attempt in range(2):
        rejection = start_attempt(route.provider_name)
        if rejection is not None:
            return rejection, profile
        try:
            stream, first_chunk, chunk_iterator, error_text = await open_stream(
                transport.send_streaming(
                    provider_info,
                    upstream_url,
                    target_body,
                    extra_headers=extra_headers,
                ),
                profile=profile,
                inference_error=route.inference_error,
                budget_ms=budget.first_event_ms,
                target_body=target_body,
            )
            if not stream.is_error:
                buffered = await _buffer_response(
                    buffered_chunks(stream, chunk_iterator, first_chunk),
                    pipeline=pipeline,
                    route=route,
                    model=model,
                    entry_id=entry_id,
                    stream=stream,
                )
                if isinstance(buffered, Response):
                    finish_attempt(buffered.status_code)
                    return buffered, profile
                break
        except FirstEventExpired as expired:
            assert selection is not None
            return await missed_first_event(
                _failover_response,
                expired,
                route,
                provider_info,
                body,
                config=config,
                selection=selection,
                profile=profile,
                budget=budget,
                transport=transport,
                resolver=resolver,
                metadata_store=metadata_store,
                extra_headers=extra_headers,
                entry_id=entry_id,
                persistence=persistence,
                capture_state=capture_state,
            )
        except UpstreamConnectionError as exc:
            finish_attempt(502)
            if selection is None:
                attempt.unreachable()
                return await _connection_error_response(
                    exc,
                    body=body,
                    target_body=target_body,
                    route=route,
                    provider_info=provider_info,
                    persistence=persistence,
                    entry_id=entry_id,
                    extra_headers=extra_headers,
                    capture_state=capture_state,
                ), profile
            return await _connection_failure(
                config,
                selection,
                route,
                body,
                provider_info=provider_info,
                exc=exc,
                target_body=target_body,
                transport=transport,
                resolver=resolver,
                metadata_store=metadata_store,
                extra_headers=extra_headers,
                persistence=persistence,
                capture_state=capture_state,
                entry_id=entry_id,
                profile=profile,
                budget=budget,
            )
        status = stream.status_code
        await close_quietly(stream)
        stream = None
        # The same decision the JSON and SSE paths take, so a 429 here is not
        # a dead end just because the client asked for one body.
        finish_attempt(status)
        decision = await decide_on_refusal(
            provider_info,
            status,
            error_text,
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
        if (
            decision.action is RefusalAction.FAILOVER
            and config is not None
            and selection is not None
        ):
            failed_over = await _failover_response(
                config,
                selection,
                route,
                body,
                decision=decision,
                transport=transport,
                resolver=resolver,
                metadata_store=metadata_store,
                extra_headers=extra_headers,
                persistence=persistence,
                capture_state=capture_state,
                entry_id=entry_id,
                profile=profile,
                budget=budget,
            )
            if failed_over is not None:
                return failed_over
        break
    if stream is None:
        return (
            await _upstream_error_passthrough(
                status,
                error_text,
                error_text,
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

    from ..quota.service import clear_upstream_rate_limit

    clear_upstream_rate_limit(provider_info)
    attempt.served()
    return await _finish_buffered_response(
        buffered,
        pipeline=pipeline,
        route=route,
        provider_info=provider_info,
        body=body,
        target_body=target_body,
        model=model,
        persistence=persistence,
        entry_id=entry_id,
        profile=profile,
        metadata_store=metadata_store,
        capture_state=capture_state,
        extra_headers=extra_headers,
    )


async def _finish_buffered_response(
    buffered: _BufferedResponse,
    *,
    pipeline: ConversionPipeline,
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    target_body: dict[str, Any],
    model: str,
    persistence: Any | None,
    entry_id: str | None,
    profile: dict[str, Any],
    metadata_store: ProviderMetadataStore | None,
    capture_state: CaptureState | None,
    extra_headers: dict[str, str] | None,
) -> tuple[Response, dict[str, Any]]:
    """Publish only the successful attempt’s folded events, metadata and usage."""
    # Publish metadata only from the attempt that produced a complete buffer.
    store = metadata_store_or_default(metadata_store)
    scope = route_scope(route, model)
    for event in buffered.ir_events:
        store.cache_from_stream_event(event, scope)

    # One reassembly for every source dialect: the IR events the processor
    # produced are folded back into the response they describe, and the
    # ordinary response leg writes that in the client's own format — the same
    # code a JSON upstream's answer takes, so a synthesized reply cannot
    # disagree with a real one.
    merged = await _folded_response(
        pipeline,
        buffered.ir_events,
        route=route,
        provider_info=provider_info,
        body=body,
        target_body=target_body,
        model=model,
        persistence=persistence,
        entry_id=entry_id,
        profile=profile,
        envelope=buffered.envelope,
    )
    if isinstance(merged, Response):
        return merged, profile
    if buffered.usage:
        profile["usage"] = buffered.usage
    if capture_state is not None:
        capture_state.record(
            CapturedRequest(
                original_request=body,
                converted_body=target_body,
                upstream_response=buffered.events,
                request_id=(
                    extra_headers.get("x-request-id", "") if extra_headers else ""
                ),
                model=model,
                source_provider=route.source_provider,
                target_provider=route.target_provider,
                is_stream=True,
                status_code=200,
            )
        )
    finish_attempt(200)
    return JSONResponse(merged), profile


def _note_mcp_state(
    sink: list[McpRequestState] | None, pipeline: Any, config: Any | None
) -> None:
    """Hand the MCP loop what this step's plan expanded, if it expanded anything."""
    if sink is None:
        return
    found = state_from_pipeline(
        pipeline,
        getattr(config, "mcp_fetch_policy", None) or FetchPolicy(),
        getattr(config, "mcp_exec_policy", None) or ExecPolicy(),
    )
    if found is not None:
        sink.append(found)


async def handle_non_streaming(
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    *,
    transport: UpstreamTransport,
    resolver: TransportResolver | None = None,
    metadata_store: ProviderMetadataStore | None = None,
    extra_headers: dict[str, str] | None = None,
    persistence: Any | None = None,
    capture_state: CaptureState | None = None,
    entry_id: str | None = None,
    selection: SelectionContext,
    config: Any | None = None,
    _failover_budget: FailoverBudget | None = None,
) -> tuple[Response, dict[str, Any]]:
    """Non-streaming proxy: convert -> forward -> convert back -> respond.

    A request that declares an MCP server the upstream cannot run is several
    upstream steps: the model calls the server's tools, the gateway runs the
    calls, and the model goes on (see :mod:`.mcp_loop`).  Every other request is
    one step, and costs nothing extra.

    Args:
        config: The live config, when the caller has one.  ``None`` disables
            cross-provider failover, which is what a bare handler call (a
            test, an embedder) gets.
        _failover_budget: What a failover has already spent.  Set on a retry
            so the retry budget cannot be exceeded.

    Returns:
        A ``(response, profile)`` tuple.  The profile dict contains
        per-phase timing data merged from the conversion pipeline and
        gateway-level measurements (upstream latency).
    """
    bridge = bridge_for(route, body, config)
    options: dict[str, Any] = {
        "transport": transport,
        "resolver": resolver,
        "metadata_store": metadata_store,
        "extra_headers": extra_headers,
        "persistence": persistence,
        "capture_state": capture_state,
        "entry_id": entry_id,
        "selection": selection,
        "config": config,
        "tool_search_bridge": bridge,
    }
    first, state, earlier, spent = await _start_mcp(
        route, provider_info, body, options, _failover_budget
    )
    if state is None:
        return first

    async def step(next_body: dict[str, Any]) -> tuple[Response, dict[str, Any]]:
        return await _non_streaming_step(
            route,
            provider_info,
            next_body,
            _failover_budget=_failover_budget.later_step()
            if _failover_budget
            else None,
            **options,
        )

    adapter = adapter_for(route.source_provider)
    if state.bridge is not None and adapter is not None:
        adapter = adapter_with_bridge(adapter, state.bridge)
    return await run_loop(
        first,
        body,
        state,
        step,
        earlier=earlier,
        budget=spent,
        adapter=adapter,
    )


async def _start_mcp(
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    options: dict[str, Any],
    failover_budget: FailoverBudget | None = None,
) -> tuple[
    tuple[Response, dict[str, Any]],
    McpRequestState | None,
    list[dict[str, Any]],
    Budget | None,
]:
    """Run the first upstream step of a request, after any approvals it carries.

    A client that answers an approval request sends the request and its answer
    back (decision record 7271795156, interception).  Before the first step the
    calls those answers release are run (or, if denied, answered with an
    error), and the step reads them as history.  Without approvals the first
    step is the request as it came.

    Returns:
        The first step's response, the loop's state (``None`` when there is no
        loop and the response is final), the items that already ran, and what
        they spent.
    """
    adapter = adapter_for(route.source_provider)
    if (
        adapter is not None
        and adapter.approvals
        and adapter.declares_mcp(body)
        and carries_approvals(body)
    ):
        looked, refused = await _look_at_mcp(route, provider_info, body, options)
        if refused is not None:
            return refused, None, [], None
        if looked is not None:
            try:
                earlier, spent = await release(body, looked)
            except ApprovalError as exc:
                refusal = error_response_for_source(
                    route.source_provider, 400, str(exc)
                )
                return (refusal, {}), None, [], None
            next_body = adapter.next_body(body, earlier, looked.listings)
            first = await _non_streaming_step(
                route,
                provider_info,
                next_body,
                _failover_budget=failover_budget,
                **options,
            )
            return first, looked, earlier, spent
    found: list[McpRequestState] = []
    first = await _non_streaming_step(
        route,
        provider_info,
        body,
        _failover_budget=failover_budget,
        _mcp_state=found,
        **options,
    )
    state = found[0] if found else None
    bridge = options.get("tool_search_bridge")
    if state is not None and bridge is not None:
        # The same loop runs both kinds of call: an expanded MCP server puts
        # the state here, and the bridge rides it.  Its pseudo server must be
        # in the state's server map or the executor refuses its calls.
        state.bridge = bridge
        state.servers[BRIDGE_SERVER] = McpServer(
            url="", tools=frozenset({bridge.synthetic_name})
        )
    elif state is None and bridge is not None and bridge.synthetic_name:
        # The search is a pseudo server with one tool, so the same loop runs
        # it; no MCP server is expanded (the bridge is off for such requests).
        state = McpRequestState(
            servers={
                BRIDGE_SERVER: McpServer(
                    url="", tools=frozenset({bridge.synthetic_name})
                )
            },
            bridge=bridge,
        )
    return first, state, [], None


async def _look_at_mcp(
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    options: dict[str, Any],
) -> tuple[McpRequestState | None, tuple[Response, dict[str, Any]] | None]:
    """Prepare the request only to learn its MCP state (servers, gates, bounds).

    Returns:
        ``(state, None)``; the state is ``None`` when no server is expanded
        (the target asks for approval itself).  ``(None, refusal)`` when the
        conversion refused the request.
    """
    profile: dict[str, Any] = {}
    try:
        prepared = await prepare_request(
            route,
            provider_info,
            body,
            metadata_store=metadata_store_or_default(options["metadata_store"]),
            persistence=options["persistence"],
            entry_id=options["entry_id"],
            selection=options["selection"],
            profile=profile,
            config=options["config"],
            quiet=True,
            tool_search_bridge=options.get("tool_search_bridge"),
        )
    except RequestRefused as refused:
        return None, (refused.response, refused.profile)
    found: list[McpRequestState] = []
    _note_mcp_state(found, prepared.pipeline, options["config"])
    return (found[0] if found else None), None


#: Seconds between the comments that keep a streaming client's connection warm
#: while the loop works.  The gateway's own server polls for a disconnect every
#: 30 s and sets no write idle timeout; a reverse proxy in front commonly waits
#: a minute, so ten seconds stays well under either.
MCP_KEEPALIVE_S = 10.0


async def serve_mcp_stream(
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    *,
    initial_budget: FailoverBudget,
    **options: Any,
) -> tuple[Response | StreamingResponse, dict[str, Any]]:
    """Serve a streaming client from the MCP loop: buffer the steps, replay the answer.

    The loop's steps are whole bodies (the model's words are not forwarded live
    across steps; the first version buffers and replays, #1862 comment
    7271795156).  The first step runs before anything is sent, so an upstream
    refusal still answers with its own status.  After that the connection is
    kept warm with SSE comments while the rest of the loop runs, and the finished
    response is written out as the events of a stream.  A client that goes away
    cancels the loop.

    ``options`` are the arguments of :func:`_non_streaming_step` that do not
    depend on the body.
    """
    from ..transport.sse_format import SSE_FORMATTERS
    from .mcp_replay import replayed

    non_streaming = json.loads(json.dumps(body))
    non_streaming["stream"] = False
    first, state, earlier, spent = await _start_mcp(
        route,
        provider_info,
        non_streaming,
        options,
        initial_budget,
    )
    response, profile = first
    if response.status_code != 200:
        return first

    async def step(next_body: dict[str, Any]) -> tuple[Response, dict[str, Any]]:
        return await _non_streaming_step(route, provider_info, next_body, **options)

    async def finish() -> tuple[Response, dict[str, Any]]:
        if state is None:
            return first
        adapter = adapter_for(route.source_provider)
        if state.bridge is not None and adapter is not None:
            adapter = adapter_with_bridge(adapter, state.bridge)
        return await run_loop(
            first,
            non_streaming,
            state,
            step,
            earlier=earlier,
            budget=spent,
            adapter=adapter,
        )

    task = asyncio.ensure_future(finish())
    format_sse = SSE_FORMATTERS[route.source_provider]

    async def events() -> AsyncIterator[str]:
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=MCP_KEEPALIVE_S)
                if done:
                    break
                yield ": keep-alive\n\n"
            final, final_profile = task.result()
            profile.update(final_profile)
            data = json.loads(bytes(final.body).decode("utf-8"))
            for event in replayed(route.source_provider, data):
                yield format_sse(event)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(events(), content_type="text/event-stream"), profile


async def _non_streaming_step(  # noqa: C901
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    *,
    transport: UpstreamTransport,
    resolver: TransportResolver | None = None,
    metadata_store: ProviderMetadataStore | None = None,
    extra_headers: dict[str, str] | None = None,
    persistence: Any | None = None,
    capture_state: CaptureState | None = None,
    entry_id: str | None = None,
    selection: SelectionContext,
    config: Any | None = None,
    _failover_budget: FailoverBudget | None = None,
    _mcp_state: list[McpRequestState] | None = None,
    tool_search_bridge: Any = None,
) -> tuple[Response, dict[str, Any]]:
    """One non-streaming step: convert -> forward -> convert back -> respond.

    ``_mcp_state`` receives the MCP loop's state when this request expands an
    MCP server (see :func:`handle_non_streaming`).

    Args:
        config: The live config, when the caller has one.  ``None`` disables
            cross-provider failover, which is what a bare handler call (a
            test, an embedder) gets.
        _failover_budget: What a failover has already spent.  Set on a retry
            so the retry budget cannot be exceeded.

    Returns:
        A ``(response, profile)`` tuple.  The profile dict contains
        per-phase timing data merged from the conversion pipeline and
        gateway-level measurements (upstream latency).
    """
    store = metadata_store_or_default(metadata_store)
    budget = _failover_budget or FailoverBudget()
    profile: dict[str, Any] = {}
    # model was already injected into body by app.py
    try:
        prepared = await prepare_request(
            route,
            provider_info,
            body,
            metadata_store=store,
            persistence=persistence,
            entry_id=entry_id,
            selection=selection,
            profile=profile,
            config=config,
            tool_search_bridge=tool_search_bridge,
        )
    except RequestRefused as refused:
        return refused.response, refused.profile
    pipeline = prepared.pipeline
    target_body = prepared.target_body
    provider_info = prepared.provider_info
    model = prepared.model
    extra_headers = with_required_headers(extra_headers, pipeline)
    _note_mcp_state(_mcp_state, pipeline, config)

    # ``is True`` rather than truthiness: a mock provider in a test would
    # otherwise present a truthy attribute and divert the request.
    if getattr(provider_info, "stream_required", False) is True:
        return await _non_streaming_from_stream(
            route=route,
            provider_info=provider_info,
            pipeline=pipeline,
            target_body=target_body,
            body=body,
            model=model,
            transport=transport,
            resolver=resolver,
            metadata_store=store,
            extra_headers=extra_headers,
            persistence=persistence,
            capture_state=capture_state,
            entry_id=entry_id,
            profile=profile,
            selection=selection,
            config=config,
            _failover_budget=_failover_budget,
        )

    # Phase 3: Forward to upstream via transport
    # Wrapped in a retry loop: on 401 from a token_command provider,
    # reactively refresh the token and retry once.
    upstream_url = provider_info.upstream_url(model)
    resp = None
    embedded = None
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
        t_upstream = time.perf_counter()
        try:
            resp = await transport.send(
                provider_info,
                upstream_url,
                target_body,
                extra_headers=extra_headers,
            )
        except UpstreamConnectionError as exc:
            finish_attempt(502)
            profile["upstream_ms"] = round((time.perf_counter() - t_upstream) * 1000, 2)
            return await _connection_failure(
                config,
                selection,
                route,
                body,
                provider_info=provider_info,
                exc=exc,
                target_body=target_body,
                transport=transport,
                resolver=resolver,
                metadata_store=store,
                extra_headers=extra_headers,
                persistence=persistence,
                capture_state=capture_state,
                entry_id=entry_id,
                profile=profile,
                budget=budget,
            )
        profile["upstream_ms"] = round((time.perf_counter() - t_upstream) * 1000, 2)

        embedded = (
            None
            if resp.is_error
            else inference_error_response(
                route, resp.body, getattr(resp, "retry_after", None)
            )
        )
        if not resp.is_error and embedded is None:
            from ..quota.service import clear_upstream_rate_limit

            clear_upstream_rate_limit(provider_info)
            attempt.served()
            break

        # One decision for a refused attempt: answer the client, retry the
        # same upstream, or hand the request to another provider.
        status = embedded.status_code if embedded else resp.status_code
        finish_attempt(status)
        decision = await decide_on_refusal(
            provider_info,
            status,
            embedded.body.decode() if embedded else resp.error_text,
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
        # Whether another lane or another provider may serve is the
        # decision's scope; whether this request may move at all is the
        # model's opt-in, and how often is the budget's.
        if decision.action is RefusalAction.FAILOVER:
            failed_over = await _failover_response(
                config,
                selection,
                route,
                body,
                decision=decision,
                transport=transport,
                resolver=resolver,
                metadata_store=store,
                extra_headers=extra_headers,
                persistence=persistence,
                capture_state=capture_state,
                entry_id=entry_id,
                profile=profile,
                budget=budget,
            )
            if failed_over is not None:
                return failed_over
        break

    if embedded is not None:
        return embedded, profile
    assert resp is not None
    if resp.meta:
        # What the transport alone knows (a CLI lane's native usage, cost and
        # context window).  Merged before the error branch so a refused turn
        # still records what the lane saw.
        profile.update(resp.meta)
    # Check for upstream errors (HTTP 4xx/5xx) or soft-errors (HTTP 200
    # with an error embedded in the body, e.g. Argo auth warnings).
    _err = (
        await _upstream_error_passthrough(
            resp.status_code,
            resp.error_text,
            resp.raw_content,
            resp.body,
            body=body,
            target_body=target_body,
            route=route,
            provider_info=provider_info,
            persistence=persistence,
            entry_id=entry_id,
            extra_headers=extra_headers,
            capture_state=capture_state,
            tool_name_collisions=pipeline.tool_name_collisions,
            tool_name_map=pipeline.tool_name_map,
        )
        if resp.is_error
        else await _soft_error_response(
            route,
            resp.body,
            body,
            target_body,
            provider_info=provider_info,
            persistence=persistence,
            entry_id=entry_id,
            extra_headers=extra_headers,
            capture_state=capture_state,
            tool_name_collisions=pipeline.tool_name_collisions,
            tool_name_map=pipeline.tool_name_map,
        )
    )
    if _err is not None:
        return _err, profile

    # Phase 4: Target response → Source response
    assert resp.body is not None
    log_response(resp.body, label="UPSTREAM RESPONSE")
    ir_usage: dict[str, Any] = {}

    def _capture_ir(ir_response: dict[str, Any]) -> None:
        store.cache_from_response(ir_response, route_scope(route, model))
        u = ir_response.get("usage")
        if u:
            ir_usage.update(u)

    try:
        source_response = pipeline.convert_response(resp.body, on_ir_ready=_capture_ir)
    except (ConversionError, UnrepresentableFinishReason) as exc:
        profile.update(pipeline.profile)
        # The turn ended in a terminal state the client's dialect has no
        # finish reason for.  Dump the payload the exception carries so an
        # operator can see *which* upstream response it was, and answer 502:
        # the upstream produced something this gateway cannot represent.
        detail = str(exc)
        reason = getattr(exc, "reason", "")
        if reason:
            detail = (
                f"{detail} (reason={reason!r}, "
                f"provider_metadata={getattr(exc, 'provider_metadata', {})!r})"
            )
        await dump_error(
            persistence,
            request_body=body,
            response_text=detail,
            converted_body=target_body,
            model=model,
            source_provider=route.source_provider,
            target_provider=route.target_provider,
            provider_name=route.provider_name,
            status_code=502,
            error_phase="response",
            upstream_url=str(provider_info.base_url),
            request_log_id=entry_id,
        )
        return error_response_for_source(route.source_provider, 502, str(exc)), profile

    # Merge response-phase timings from pipeline
    profile.update(pipeline.profile)
    await _fidelity_check_and_dump(
        route,
        resp.body,
        source_response,
        "response",
        profile,
        model,
        persistence,
        entry_id,
    )

    # Content capture (non-streaming): record all three stages
    if capture_state is not None:
        capture_state.record(
            CapturedRequest(
                original_request=body,
                converted_body=target_body,
                upstream_response=resp.body,
                request_id=(
                    extra_headers.get("x-request-id", "") if extra_headers else ""
                ),
                model=model,
                source_provider=route.source_provider,
                target_provider=route.target_provider,
                is_stream=False,
                status_code=resp.status_code,
            )
        )

    if ir_usage:
        profile["usage"] = ir_usage
    finish_attempt(200)
    return JSONResponse(source_response), profile
