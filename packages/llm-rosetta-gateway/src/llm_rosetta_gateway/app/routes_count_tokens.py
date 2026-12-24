"""``POST /v1/messages/count_tokens`` — exact counting, delegated upstream.

The Anthropic Messages API defines a counting endpoint beside the completion
one, and clients written against it (Claude Code among them) call it before
sending a request.  There is no IR form of a token count, so the request is
forwarded unchanged — bar the model name — and the answer is relayed verbatim,
marked ``x-rosetta-conversion: passthrough``.

The body must not be massaged on the way: Anthropic's endpoint accepts exactly
the Messages request fields minus the generation-only ones, and rejects the
rest (``max_tokens: Extra inputs are not permitted``, probed live 2026-11-06).
Dropping those fields here would diverge from the contract the client is
coding against, so a body the upstream refuses is relayed with its own 400.

A target that does not speak Messages has no counting endpoint to delegate to
and nothing to convert a count into, so the route answers 501 rather than
forwarding a body the upstream would reject.  The upstream URL is the
``/count_tokens`` sibling of the target's own Messages endpoint, so a provider
with a custom base path or a per-model URL template keeps working.

The lane's transport may carry the ``count_tokens`` capability, which is where
a vendor's own counting endpoint lives.  A lane without it still forwards to
the Messages ``/count_tokens`` sibling when its target speaks Messages.  A
lane whose target is not Messages (an agent process, say) has no counting
endpoint to relay: it carries the same conversation, so the route answers a
local estimate instead of refusing every request; ``x-rosetta-token-count:
estimate`` marks the number as an approximation, because the gateway has no
tokenizer.
"""

from __future__ import annotations

import json
import time
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import (
    App,
    Response,
    StreamingResponse,
)
from llm_rosetta.api import ProviderType

from ..config import GatewayConfig
from ..error_codes.envelopes import client_route_paths
from ..proxy.lifecycle import (
    begin_typed,
    current_lifecycle,
    finish_typed,
    instrumented_handler,
    note_upstream_started,
)
from ..observability.logging import get_logger
from ..middleware.auth import api_key_context_var
from ..middleware.headers import build_upstream_extra_headers, get_request_id
from ..proxy import error_response_for_source, extract_model, relay_response
from ..proxy.errors import local_capacity_response, note_local_capacity_refusal
from ..proxy.attempt import UpstreamAttempt, attempt_upstream
from ..transport import (
    LaneSaturatedError,
    UpstreamConnectionError,
    UpstreamTimeoutError,
    provider_lane_key,
)

from .routes_llm import (
    _resolve_or_error,
    _unknown_model_response,
    lane_transport_for,
    model_allowed,
)

logger = get_logger()

SOURCE_FORMAT: ProviderType = "messages"

#: Client-facing route.  Registered beside ``/v1/responses/compact`` in the
#: app factory rather than in the format catalog: the catalog carries one
#: client route per ``(model_type, format)`` and the llm registration selects a
#: handler by ``source_format``, so a second route for ``messages`` cannot be
#: expressed there without breaking that invariant.
COUNT_TOKENS_PATH = "/v1/messages/count_tokens"


def register_messages_count_tokens(app: App) -> None:
    """Register both client spellings with the same lifecycle and counting policy."""
    for path in client_route_paths(COUNT_TOKENS_PATH):
        app.route(path, methods=["POST"])(route_messages_count_tokens)


def _transport_failure(
    request_id: str,
    exc: UpstreamConnectionError,
    attempt: UpstreamAttempt,
) -> tuple[int, str, Response]:
    """Count a missed connection on its lane, and build the answer to send.

    A host that does not answer is a capacity refusal like any other: it is
    recorded on the lane it was tried on, so the routing panel stops calling
    that lane available.  This route relays the failure rather than retrying
    it.

    Returns:
        ``(status, detail, response)``, so the caller has one exit for the
        request ledger.
    """
    attempt.unreachable()
    if isinstance(exc, UpstreamTimeoutError):
        detail = f"Upstream timeout: {exc}"
        return 504, detail, _error(request_id, 504, detail)
    detail = f"Upstream connection failed: {exc}"
    return 502, detail, _error(request_id, 502, detail)


def _error(request_id: str, status: int, message: str) -> Response:
    """An error body in the Messages envelope, carrying the request id."""
    response = error_response_for_source(SOURCE_FORMAT, status, message)
    response.headers["x-request-id"] = request_id
    return response


def _relay(resp: Any, request_id: str) -> Response:
    """Return the upstream answer as the client's, unchanged.

    The shared relay carries the bytes, the inferred content type and the
    passthrough marker; this route adds the one header only it reports.
    """
    response = relay_response(resp, request_id)
    if getattr(resp, "meta", None) and resp.meta.get("token_count") == "estimate":
        response.headers["x-rosetta-token-count"] = "estimate"
    return response


def _estimate_input_tokens(body: dict[str, Any]) -> int:
    """Estimate a Messages request's input size without a tokenizer."""
    from llm_rosetta.api import get_converter_class

    from ..routing.rules import estimate_input_tokens

    try:
        ir = get_converter_class("llm", SOURCE_FORMAT)().request_from_provider(body)
    except Exception:  # noqa: BLE001 - an estimate must not fail the request
        ir = None
    if ir is None:
        # A body the source converter refuses is still answerable roughly:
        # the caller asked for a count, not for validation.
        size = len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())
        return size // 4
    return estimate_input_tokens(ir)


def _estimated(request_id: str, body: dict[str, Any]) -> Response:
    """Answer with the local estimate, marked as one."""
    payload = json.dumps({"input_tokens": _estimate_input_tokens(body)}).encode()
    response = Response(body=payload, status_code=200, content_type="application/json")
    response.headers["x-request-id"] = request_id
    response.headers["x-rosetta-token-count"] = "estimate"
    return response


def _counting_lane(
    request: Any,
    provider_info: Any,
    route: Any,
    request_id: str,
    *,
    ctx: Any,
    model: str,
    body: dict[str, Any],
) -> tuple[Any, Any] | Response:
    """Resolve the lane and its counting capability, or answer early.

    A lane with its own ``count_tokens`` capability counts itself.  A lane
    without one forwards to the Messages ``/count_tokens`` sibling only when
    it is the HTTP lane: that sibling is a route on the vendor's HTTP host.
    Every other lane answers a local estimate.  A process lane especially must
    never take the forwarding branch — its ``send`` is a whole model turn, so
    the "count" would be a completion.  A lane the resolver cannot find
    answers the resolver's refusal.

    Returns:
        ``(transport, count_tokens)`` — ``count_tokens`` is the callable
        capability or ``None`` — or the early ``Response``.
    """
    lane = lane_transport_for(request, provider_info, SOURCE_FORMAT, request_id)
    if isinstance(lane, Response):
        return lane
    count_tokens = getattr(lane, "count_tokens", None)
    if not callable(count_tokens):
        key = provider_lane_key(provider_info)
        if key != "http" or route.target_provider != SOURCE_FORMAT:
            _note_lane(ctx, model=model, route=route)
            return _estimated(request_id, body)
    return lane, count_tokens


def _note_lane(ctx: Any, *, model: str, route: Any) -> None:
    """Record the lane for a refusal or an estimate answered before the flow."""
    if ctx is None:
        return
    ctx.note_route(
        model=model,
        target_format=route.target_provider,
        provider_name=route.provider_name,
        upstream_model=route.upstream_model,
        is_stream=False,
    )


async def handle_messages_count_tokens(  # noqa: C901 - refusal paths are explicit per route
    request: Any, config: GatewayConfig
) -> Response:
    """Serve one token-count request."""
    request_id = get_request_id(request)

    try:
        body = request.json()
    except Exception:
        return _error(request_id, 400, "Invalid JSON body")
    if not isinstance(body, dict):
        return _error(request_id, 400, "Invalid JSON body")

    model = extract_model(SOURCE_FORMAT, body)
    if not model:
        return _error(request_id, 400, "Missing 'model' in request body")

    key_ctx = api_key_context_var.get()
    # Counted tokens are read through a provider's key upstream, so the
    # allowlist applies here too — a model the key may not call is not counted.
    if not model_allowed(key_ctx, model):
        return _error(
            request_id, 403, f"This API key is not allowed to use model '{model}'"
        )

    try:
        selection = config.selection_context(model, SOURCE_FORMAT)
    except KeyError:
        # The chat route's own 404: same wording and same Messages envelope,
        # including ``not_found_error``.  The model is resolved here rather
        # than in ``config.resolve``, so this route asks for the refusal
        # directly instead of reaching it through ``_resolve_or_error``.
        return _unknown_model_response(config, SOURCE_FORMAT, model, request_id)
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

    lane_key = provider_lane_key(provider_info)
    # The format check is HTTP-only: the Messages ``/count_tokens`` endpoint
    # exists only on a Messages upstream.  A non-HTTP lane has no such
    # endpoint and counts on its own terms — or answers an estimate — so the
    # target format does not refuse it.
    if lane_key == "http" and route.target_provider != SOURCE_FORMAT:
        _note_lane(ctx, model=model, route=route)
        return _error(
            request_id,
            501,
            "token counting needs a messages upstream; "
            f"provider '{route.provider_name}' speaks {route.target_provider}",
        )

    counted = _counting_lane(
        request,
        provider_info,
        route,
        request_id,
        ctx=ctx,
        model=model,
        body=body,
    )
    if isinstance(counted, Response):
        return counted
    lane_transport, count_tokens = counted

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

    # The ``/count_tokens`` sibling of the target's own Messages endpoint.
    upstream_url = (
        provider_info.upstream_url(upstream_model).rstrip("/") + "/count_tokens"
    )
    extra_headers = build_upstream_extra_headers(
        request, request_id, session_header=provider_info.session_header
    )

    _note_lane(ctx, model=model, route=route)

    started = time.monotonic()
    status_code = 500
    error_detail: str | None = None
    try:
        note_upstream_started()
        if callable(count_tokens):
            resp = await count_tokens(
                provider_info,
                upstream_url,
                upstream_body,
                extra_headers=extra_headers,
            )
        else:
            resp = await lane_transport.send(
                provider_info,
                upstream_url,
                upstream_body,
                extra_headers=extra_headers,
            )
        status_code = resp.status_code
        if resp.is_error:
            error_detail = resp.error_text
            logger.info(
                "[%s] count_tokens upstream error %s: %s",
                request_id,
                status_code,
                (error_detail or "")[:200],
            )
        if not resp.is_error:
            attempt.served()
        return _relay(resp, request_id)
    except LaneSaturatedError as exc:
        # A local lane is full; nothing reached the upstream.
        note_local_capacity_refusal(ctx, request, exc)
        status_code = 503
        error_detail = str(exc)
        return local_capacity_response(SOURCE_FORMAT, exc)
    except UpstreamConnectionError as exc:
        status_code, error_detail, response = _transport_failure(
            request_id, exc, attempt
        )
        return response
    finally:
        # A count is not a completion: nothing was spent, so the ledger records
        # the request and its status but no usage.  A local capacity refusal
        # records neither: it is not an upstream outcome.
        if ctx is None or not ctx.local_capacity:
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
                usage=None,
            )


async def route_messages_count_tokens(request: Any) -> Response | StreamingResponse:
    """The router entry point: the same handler under the request lifecycle."""
    config = request.app.gateway_config
    assert config is not None

    async def _handle(request: Any, config: GatewayConfig) -> Response:
        return await handle_messages_count_tokens(request, config)

    return await instrumented_handler(
        request,
        config,
        _handle,
        source_format=SOURCE_FORMAT,
        error_phase="conversion",
        error_format=SOURCE_FORMAT,
    )
