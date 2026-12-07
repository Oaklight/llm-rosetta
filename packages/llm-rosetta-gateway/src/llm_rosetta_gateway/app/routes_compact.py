"""``POST /v1/responses/compact`` — context compaction, forwarded unchanged.

Compaction is the one Responses-family operation with no neutral form.  The
request is a subset of a Responses request, and the answer is an opaque,
encrypted ``compaction`` item that only the upstream which minted it can read
back: converting it would either mangle it or invent one.  So this route
forwards the body verbatim and relays the answer, marking both as unconverted
(``x-rosetta-conversion: passthrough``).

A target that does not speak the Responses API cannot serve it at all — there
is nothing to convert the request *to*, and no envelope to carry the item — so
the route answers 501 instead of forwarding a body the upstream would reject.

The upstream URL is derived from the target's own Responses endpoint (the
``/compact`` sibling of it) rather than from a second per-format path, so a
provider with a custom base path keeps working.
"""

from __future__ import annotations

import json
import time
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import (
    JSONResponse,
    Response,
    StreamingResponse,
)
from llm_rosetta.api import ProviderType

from ..config import GatewayConfig
from ..proxy.lifecycle import (
    begin_typed,
    current_lifecycle,
    finish_typed,
    instrumented_handler,
)
from ..observability.logging import get_logger
from ..middleware.auth import api_key_context_var
from ..middleware.headers import build_upstream_extra_headers, get_request_id
from ..proxy.attempt import UpstreamAttempt, attempt_upstream
from ..transport import UpstreamConnectionError, UpstreamTimeoutError

from .routes_llm import (
    _resolve_or_error,
    lane_transport_for,
    model_allowed,
    unknown_model_note,
)

logger = get_logger()

SOURCE_FORMAT: ProviderType = "open_responses"


def _transport_failure(
    request_id: str,
    exc: UpstreamConnectionError,
    attempt: UpstreamAttempt,
) -> tuple[int, str, Response]:
    """Count a missed connection on its lane, and build the answer to send.

    A host that does not answer is a capacity refusal like any other: it is
    recorded on the lane it was tried on, so the routing panel stops calling
    that lane available, and the panel's own ladder decides when it returns.
    This route relays the failure rather than retrying it.

    Returns:
        ``(status, detail, response)``, so the caller has one exit for the
        request ledger.
    """
    attempt.unreachable()
    if isinstance(exc, UpstreamTimeoutError):
        detail = f"Upstream timeout: {exc}"
        return 504, detail, _error(request_id, 504, detail, "upstream_error")
    detail = f"Upstream connection failed: {exc}"
    return 502, detail, _error(request_id, 502, detail, "upstream_error")


def _error(request_id: str, status: int, message: str, error_type: str) -> Response:
    """An error body in the Responses envelope, carrying the request id."""
    response = JSONResponse(
        {
            "error": {
                "message": message,
                "type": error_type,
                "code": None,
                "param": None,
            }
        },
        status_code=status,
    )
    response.headers["x-request-id"] = request_id
    return response


def _note_lane(ctx: Any, *, model: str, route: Any) -> None:
    """Record the lane for a request answered before the flow."""
    if ctx is None:
        return
    ctx.note_route(
        model=model,
        target_format=route.target_provider,
        provider_name=route.provider_name,
        upstream_model=route.upstream_model,
        is_stream=False,
    )


def _relay(resp: Any, request_id: str) -> Response:
    """Return the upstream answer as the client's, unchanged."""
    # The transport hands back the body, not its headers, so a relayed answer
    # gets a content type inferred from what it actually is: an error body the
    # transport could not parse as JSON (an HTML 502 from a proxy, say) is not
    # relabelled as JSON.
    content_type = "application/json"
    if resp.body is None:
        try:
            json.loads(resp.raw_content or b"")
        except ValueError:
            content_type = "text/plain; charset=utf-8"
    response = Response(
        body=resp.raw_content,
        status_code=resp.status_code,
        content_type=content_type,
    )
    response.headers["x-request-id"] = request_id
    response.headers["x-rosetta-conversion"] = "passthrough"
    return response


def _usage(body: dict[str, Any] | None) -> dict[str, Any]:
    """The counters a compaction answer reports, in IR usage shape.

    The route has no response conversion to produce IR usage, so the mapping
    the Responses reader applies to a normal answer is applied here instead.
    It is four fields, and the ledger reads IR names (``prompt_tokens`` /
    ``completion_tokens``): a relayed answer that recorded only its total
    would understate what the call cost.
    """
    usage = (body or {}).get("usage")
    if not isinstance(usage, dict):
        return {}
    converted: dict[str, Any] = {
        "prompt_tokens": usage.get("input_tokens") or 0,
        "completion_tokens": usage.get("output_tokens") or 0,
        "total_tokens": usage.get("total_tokens") or 0,
    }
    input_details = usage.get("input_tokens_details")
    if isinstance(input_details, dict) and "cached_tokens" in input_details:
        converted["cache_read_tokens"] = input_details["cached_tokens"]
    output_details = usage.get("output_tokens_details")
    if isinstance(output_details, dict) and "reasoning_tokens" in output_details:
        converted["reasoning_tokens"] = output_details["reasoning_tokens"]
    return converted


async def handle_responses_compact(request: Any, config: GatewayConfig) -> Response:
    """Serve one compaction request."""
    request_id = get_request_id(request)

    try:
        body = request.json()
    except Exception:
        return _error(request_id, 400, "Invalid JSON body", "invalid_request_error")
    if not isinstance(body, dict):
        return _error(request_id, 400, "Invalid JSON body", "invalid_request_error")

    model = body.get("model")
    if not model:
        return _error(
            request_id,
            400,
            "Missing 'model' in request body",
            "invalid_request_error",
        )

    key_ctx = api_key_context_var.get()
    # The same allowlist the chat route enforces: this route relays a
    # compaction upstream, so a model it may not call must not be compacted.
    if not model_allowed(key_ctx, model):
        return _error(
            request_id,
            403,
            f"This API key is not allowed to use model '{model}'",
            "permission_error",
        )

    try:
        selection = config.selection_context(model, SOURCE_FORMAT)
    except KeyError:
        # Same wording as the chat route's 404 (``_resolve_or_error``): the
        # model is resolved here rather than in ``config.resolve``.
        note = unknown_model_note(key_ctx, config)
        return _error(
            request_id,
            404,
            f"Unknown model: '{model}'{note}",
            "model_not_found",
        )
    selection.with_client(key_ctx.key_hash if key_ctx else None)
    # A model with rules needs the request in IR form before the chain runs;
    # one without them never pays for the extra read leg.
    from .routes_llm import _entry_capabilities, _model_rules, _rule_facts

    if _model_rules(config, model) or _entry_capabilities(config, model):
        from ..routing import required_capabilities

        facts = _rule_facts(SOURCE_FORMAT, body, request)
        selection.with_rule_facts(facts)
        selection.with_required_capabilities(required_capabilities(facts))

    resolved = _resolve_or_error(config, selection, request_id)
    if isinstance(resolved, Response):
        return resolved
    route, provider_info = resolved

    ctx = current_lifecycle()

    # The format check comes *before* the breaker is acquired: a 501 here is
    # this route refusing, not the provider failing, and the lifecycle counts
    # any 5xx that passed the breaker as a provider failure.  Charging two
    # refusals to a provider that never saw a request would open its breaker
    # and take its other endpoints out with it.
    if route.target_provider != SOURCE_FORMAT:
        if ctx is not None:
            ctx.note_route(
                model=model,
                target_format=route.target_provider,
                provider_name=route.provider_name,
                upstream_model=route.upstream_model,
                is_stream=False,
            )
        return _error(
            request_id,
            501,
            "context compaction needs an open_responses upstream; "
            f"provider '{route.provider_name}' speaks {route.target_provider}",
            "not_implemented",
        )

    rejection = begin_typed(
        request,
        source_format=SOURCE_FORMAT,
        target_format=route.target_provider,
        provider_name=route.provider_name,
        upstream_model=route.upstream_model,
    )
    if rejection is not None:
        return rejection

    upstream_model = route.upstream_model or model
    # The lane this attempt is counted under, the same key the chat proxy
    # uses: a transport failure is evidence about one lane.
    attempt = attempt_upstream(
        config, provider_info, route=route, model=model, selection=selection
    )
    upstream_body = dict(body)
    upstream_body["model"] = upstream_model

    # The `/compact` sibling of the target's own Responses endpoint.
    upstream_url = provider_info.upstream_url(upstream_model).rstrip("/") + "/compact"
    extra_headers = build_upstream_extra_headers(
        request, request_id, session_header=provider_info.session_header
    )

    _note_lane(ctx, model=model, route=route)

    started = time.monotonic()
    status_code = 500
    error_detail: str | None = None
    usage: dict[str, Any] = {}
    lane_transport = lane_transport_for(
        request, provider_info, SOURCE_FORMAT, request_id
    )
    if isinstance(lane_transport, Response):
        return lane_transport
    try:
        resp = await lane_transport.send(
            provider_info,
            upstream_url,
            upstream_body,
            extra_headers=extra_headers,
        )
        status_code = resp.status_code
        usage = _usage(resp.body)
        if resp.is_error:
            error_detail = resp.error_text
            logger.info(
                "[%s] compact upstream error %s: %s",
                request_id,
                status_code,
                (error_detail or "")[:200],
            )
        if not resp.is_error:
            attempt.served()
        return _relay(resp, request_id)
    except UpstreamConnectionError as exc:
        status_code, error_detail, response = _transport_failure(
            request_id, exc, attempt
        )
        return response
    finally:
        await finish_typed(
            request,
            model=model,
            source_provider=SOURCE_FORMAT,
            target_provider=route.target_provider,
            provider_name=route.provider_name,
            status_code=status_code,
            duration_ms=(time.monotonic() - started) * 1000,
            error_detail=error_detail,
            model_type="llm",
            usage=usage or None,
        )


async def route_responses_compact(request: Any) -> Response | StreamingResponse:
    """The router entry point: the same handler under the request lifecycle."""
    config = request.app.gateway_config
    assert config is not None

    async def _handle(request: Any, config: GatewayConfig) -> Response:
        return await handle_responses_compact(request, config)

    return await instrumented_handler(
        request,
        config,
        _handle,
        source_format=SOURCE_FORMAT,
        error_phase="conversion",
        error_format=SOURCE_FORMAT,
    )
