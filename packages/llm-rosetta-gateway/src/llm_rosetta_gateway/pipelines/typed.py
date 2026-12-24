"""The shared request flow for the typed (non-LLM) model types.

Embedding, rerank and decision each own an IR conversion pipeline, but the
handler around it is the same shape: parse the body, resolve the provider,
convert the request, forward it, convert the response back, and record the
request in the usage ledger.  A model type supplies the hooks in
:class:`TypedHandler`; nothing else differs, so a newly registered type gets a
handler by filling one in rather than by copying 280 lines.

Requests rejected before the upstream call — bad JSON, an unknown model, a
failed request conversion — are recorded by the shared request lifecycle with
no token usage: nothing was billed.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta.api import ProviderType

from ..config import GatewayConfig, TypedRoute
from ..proxy.attempt import attempt_upstream
from ..proxy.lifecycle import (
    current_lifecycle,
    finish_attempt,
    finish_typed,
    note_upstream_started,
    start_attempt,
)
from ..proxy.relay import relay_response
from ..observability.logging import get_logger
from ..middleware.headers import build_upstream_extra_headers, get_request_id
from ..transport.provider_readiness import ProviderNotReady
from ..transport import (
    LaneSaturatedError,
    MissingLaneTransport,
    UpstreamConnectionError,
    UpstreamTimeoutError,
    UpstreamTransport,
    lane_missing_message,
    resolver_for_app,
)
from ..proxy.errors import (
    error_response_for_source,
    model_not_found_fields,
    note_local_capacity_refusal,
)
from ._fidelity import check_same_format_fidelity

logger = get_logger()


def detect_source_format(
    request: Any, body: dict[str, Any], config: GatewayConfig, type_name: str
) -> str:
    """The request's source format, from the type descriptor's detector.

    Falls back to the type's configured default (``default_<type>_format``)
    when the registry has no detector for it — a test double, or a type that
    has not declared one.
    """
    from ..model_types import get_model_type

    descriptor = get_model_type(type_name)
    if descriptor is not None and descriptor.detect_source_format is not None:
        return descriptor.detect_source_format(request, body, config)
    return getattr(config, f"default_{type_name}_format")


@dataclass(frozen=True)
class TypedHandler:
    """What one typed model type supplies to the shared request flow.

    Attributes:
        model_type: Registry category (``embeddings``, ``rerank``, …); it names
            the type in logs and in the usage ledger.
        build_pipeline: ``(source_format, target_format) -> pipeline``.
        resolve: ``(config, model) -> route``, or ``None`` when the model is
            not configured for this type.
        configured_models: The model names to list in the 404 message.
        response_usage: ``(format, body) -> usage dict`` for the ledger.
        not_found_label: The 404 message reads ``Unknown <label>: '…'``.
        prepare_body: Mutate the parsed body before conversion (e.g. rewrite
            ``model`` to the provider's upstream name).
        upstream_url: The upstream URL, computed after conversion — Google
            rewrites its path from the converted body.  Defaults to the
            connection's own URL.
        response_post: Final touch on the converted response (e.g. echo the
            client's model name).
        upstream_error: ``(format, body) -> message | None``: the vendor's own
            error, for an API that answers HTTP 200 and carries the verdict in
            the body (MiniMax).  ``None`` for a dialect whose status code is
            the verdict.
        connection_error_message: Wording of the 502 body.
        empty_body_is_passthrough: An empty upstream body becomes a
            passthrough response carrying ``x-rosetta-conversion``; rerank
            does this, embedding and decision return the raw body instead.
        log_conversion: Log the per-request line and any conversion warnings.
    """

    model_type: str
    build_pipeline: Callable[[str, str], Any]
    resolve: Callable[[GatewayConfig, str], TypedRoute | None]
    configured_models: Callable[[GatewayConfig], Iterable[str]]
    response_usage: Callable[[str, dict[str, Any] | None], dict[str, Any]]
    not_found_label: str = "model"
    #: The same resolver with the providers a request already failed over from
    #: left out.  ``None`` for a handler that cannot fail over.
    resolve_excluding: (
        Callable[[GatewayConfig, str, frozenset[str]], TypedRoute | None] | None
    ) = None
    prepare_body: Callable[[dict[str, Any], str, GatewayConfig], None] | None = None
    upstream_url: (
        Callable[[TypedRoute, dict[str, Any], str, GatewayConfig], str] | None
    ) = None
    response_post: Callable[[dict[str, Any], str], None] | None = None
    upstream_error: Callable[[str, dict[str, Any] | None], str | None] | None = None
    connection_error_message: str = "Upstream connection failed"
    empty_body_is_passthrough: bool = False
    log_conversion: bool = True


def _may_fail_over(
    config: GatewayConfig, handler: TypedHandler, model: str, status_code: int
) -> bool:
    """Whether a refusal from this attempt should try another provider.

    One retryable refusal, the same one chat fails over on: a 429.  The model
    must not have opted out with ``failover_on_error`` (failover is on by
    default) — a failover trades a warm upstream cache for a served request,
    which is a per-model choice — and the handler must have a resolver that
    can leave the refused provider out.
    """
    return (
        status_code == 429
        and handler.resolve_excluding is not None
        and model in getattr(config, "model_failover", {})
    )


def _inband_error(handler: TypedHandler, route: TypedRoute, resp: Any) -> str | None:
    """The vendor's own verdict in a 200 body, if the dialect carries one.

    Some vendors answer HTTP 200 and put the refusal in the body (MiniMax's
    ``base_resp.status_code``).  The target converter knows its own envelope;
    without this check the gateway would report an empty success for a request
    the vendor refused.
    """
    if handler.upstream_error is None:
        return None
    return handler.upstream_error(route.format, resp.body)


async def _credential_retry(
    resp: Any, route: TypedRoute, *, already_refreshed: bool
) -> bool:
    """Whether a refused attempt re-mints and retries the same provider.

    A 401 from a provider whose credential is minted means the ring's token
    expired early.  The chat route reacts through
    ``proxy.errors._handle_401``; a typed request never reaches that handler,
    so it reacts here.  The ring is the provider entry's own
    (:func:`~llm_rosetta_gateway.config.providers.share_credential`), so this mints
    through the one credential source, and :func:`force_refresh` debounces
    concurrent 401s.

    **Once per request**: *already_refreshed* makes a second refusal the
    answer, so a credential the upstream keeps rejecting cannot loop.

    A session-policy 401 is not an expiry: it needs a human sign-in, and
    re-minting cannot produce one, so it is reported rather than retried.

    Args:
        resp: The refused upstream response.
        route: The route that answered it.
        already_refreshed: Whether this request already re-minted once.

    Returns:
        ``True`` when a fresh credential was obtained and the caller should
        retry this provider once.
    """
    # A group's typed face shares its credential from the group entry, which
    # in turn shares from the channel that signs in: renew through the entry
    # that actually mints, and retry on this one.
    minting = route.provider_info.minting_owner()
    if resp.status_code != 401 or already_refreshed or not minting.mints_credential:
        return False

    from ..error_codes.matching import AuthErrorKind, classify_auth_error
    from ..transport.token_refresh import force_refresh

    if (
        classify_auth_error(401, resp.error_text or "")
        is AuthErrorKind.SESSION_POLICY_401
    ):
        logger.warning(
            "typed: provider '%s' needs an interactive sign-in; not retrying",
            route.provider_name,
        )
        return False
    if await force_refresh(minting):
        logger.info(
            "typed: retrying after a reactive credential refresh for '%s'",
            route.provider_name,
        )
        return True
    return False


def _converted_body(
    handler: TypedHandler,
    pipeline: Any,
    body: dict[str, Any],
    route: TypedRoute,
    source_format: ProviderType,
) -> tuple[Any, Response | None]:
    """Convert the request to the provider's dialect, or the error to send.

    A shim's defaults are passed only when it declares some: a pipeline that
    predates them (or a type whose shims declare none) keeps the one-argument
    call it has always had.
    """
    try:
        if route.params:
            return pipeline.convert_request(body, defaults=route.params), None
        return pipeline.convert_request(body), None
    except Exception as exc:
        logger.warning("%s: request conversion failed: %s", handler.model_type, exc)
        return None, _error(
            f"Request conversion failed: {exc}",
            "conversion_error",
            400,
            source_format=source_format,
        )


def _failover_target(
    config: GatewayConfig,
    handler: TypedHandler,
    model: str,
    route: TypedRoute,
    excluded: frozenset[str],
) -> TypedRoute | None:
    """The route to retry after a refusal, or ``None`` to report it.

    The refusal is counted against the lane that answered it — the same
    counter chat feeds, so a typed 429 sinks and eventually disables a provider
    like any other.  The refused provider is then left out of the re-resolution.
    """
    from ..quota.service import note_upstream_rate_limit

    note_upstream_rate_limit(route.provider_info)
    assert handler.resolve_excluding is not None
    try:
        return handler.resolve_excluding(
            config, model, excluded | {route.provider_name}
        )
    except ProviderNotReady:
        return None


async def _retry_action(
    resp: Any,
    route: TypedRoute,
    handler: TypedHandler,
    config: GatewayConfig,
    model: str,
    excluded: frozenset[str],
    *,
    refreshed: bool,
) -> tuple[TypedRoute, bool, frozenset[str]] | None:
    """The next attempt a refused response earns, or ``None`` to report it.

    Two refusals are retryable, and they spend different budgets:

    * a 401 from a provider that mints its credential — re-mint once and try
      the same provider again (``refreshed`` comes back ``True``);
    * a 429 with failover enabled — try the next eligible provider, leaving
      the one that refused out (``refreshed`` is unchanged).

    Returns:
        ``(route, refreshed, excluded)`` for the next attempt, or ``None`` when
        the refusal is the answer.
    """
    if await _credential_retry(resp, route, already_refreshed=refreshed):
        return route, True, excluded
    if _may_fail_over(config, handler, model, resp.status_code):
        next_route = _failover_target(config, handler, model, route, excluded)
        if next_route is not None:
            return next_route, refreshed, excluded | {route.provider_name}
    return None


#: The dialect of a refusal answered before the client's own can be named.  A
#: typed route serves every dialect of its paradigm on one path and detects the
#: format from the parsed body, so a body that will not parse has no dialect:
#: these refusals keep the OpenAI envelope they have always carried.
_PRE_PARSE_FORMAT: ProviderType = "chat_completions"


def _error(
    message: str,
    error_type: str,
    status_code: int,
    *,
    source_format: ProviderType = _PRE_PARSE_FORMAT,
    error_code: str | None = None,
    google_status: str | None = None,
) -> Response:
    """An error body in the client's dialect, through the shared builder.

    The handler names the failure; :func:`error_response_for_source` spells the
    envelope, so a typed route answers with the same shape the chat route does
    for the same dialect and class of failure.
    """
    return error_response_for_source(
        source_format,
        status_code,
        message,
        error_type=error_type,
        error_code=error_code,
        google_status=google_status,
    )


def _passthrough(response: Response) -> Response:
    """Mark *response* as forwarded unconverted."""
    response.headers["x-rosetta-conversion"] = "passthrough"
    return response


def _parse_and_resolve(
    request: Any, config: GatewayConfig, handler: TypedHandler
) -> tuple[dict[str, Any], str, ProviderType, TypedRoute] | Response:
    """Parse the body, name the client's dialect, and resolve the model.

    Returns:
        ``(body, model, source_format, route)``, or the refusal response.  A
        refusal raised before the body is readable carries the pre-parse
        dialect; every later one is answered in the client's own.
    """
    try:
        body: dict[str, Any] = request.json()
    except Exception:
        return _error("Invalid JSON body", "invalid_request_error", 400)

    if not isinstance(body, dict):
        return _error(
            "Request body must be a JSON object", "invalid_request_error", 400
        )

    model = body.get("model")
    if not isinstance(model, str) or not model:
        return _error("Missing 'model' in request body", "invalid_request_error", 400)

    # The dialect is readable now, so a refusal from here on is answered in
    # it — the same envelope the chat route uses for the same condition.
    source_format = cast(
        ProviderType, detect_source_format(request, body, config, handler.model_type)
    )

    try:
        route = handler.resolve(config, model)
    except ProviderNotReady as exc:
        # The typed pools go through the same selector as the chat route, so
        # "nothing can serve this" arrives in the same vocabulary.
        response = _error(
            str(exc), "server_error", exc.http_status(), source_format=source_format
        )
        retry_after = exc.retry_after_header()
        if retry_after is not None:
            response.headers["Retry-After"] = retry_after
        return response
    if route is None:
        configured = ", ".join(sorted(handler.configured_models(config)))
        fields = model_not_found_fields(source_format)
        return _error(
            f"Unknown {handler.not_found_label}: '{model}'. "
            f"Configured: {configured or '(none)'}",
            fields.pop("error_type"),
            404,
            source_format=source_format,
            **fields,
        )
    return body, model, source_format, route


def _converted_response(
    resp: Any,
    pipeline: Any,
    handler: TypedHandler,
    *,
    same_format: bool,
    source_format: str,
    target_format: str,
    model: str,
) -> Response | None:
    """Convert a successful upstream body, or ``None`` to pass it through.

    A conversion failure is not an error: the raw upstream body is returned to
    the client with ``x-rosetta-conversion: passthrough``, the same contract the
    chat routes use.
    """
    try:
        original_response = copy.deepcopy(resp.body) if same_format else None
        source_body = pipeline.convert_response(resp.body)
    except Exception as exc:
        logger.warning("%s: response conversion failed: %s", handler.model_type, exc)
        return None
    check_same_format_fidelity(
        handler.model_type,
        source_format,
        target_format,
        original_response,
        source_body,
        "response",
        model=model,
    )
    if handler.response_post is not None:
        handler.response_post(source_body, model)
    return JSONResponse(source_body, status_code=200)


def _prepare_body(
    handler: TypedHandler, body: dict[str, Any], model: str, config: GatewayConfig
) -> None:
    """Let the handler rewrite the body before conversion (e.g. the model name)."""
    if handler.prepare_body is not None:
        handler.prepare_body(body, model, config)


def _target_url(
    handler: TypedHandler,
    route: TypedRoute,
    target_body: dict[str, Any],
    upstream_model: str,
    config: GatewayConfig,
) -> str:
    """The upstream URL: the handler's own if it builds one, else the connection."""
    if handler.upstream_url is not None:
        return handler.upstream_url(route, target_body, upstream_model, config)
    return route.provider_info.upstream_url("")


def _success_response(
    handler: TypedHandler,
    pipeline: Any,
    resp: Any,
    *,
    same_format: bool,
    source_format: str,
    route: TypedRoute,
    model: str,
) -> Response:
    """The response for an upstream success: converted, or passed through.

    An empty body, or a conversion failure, is the raw upstream bytes with
    ``x-rosetta-conversion: passthrough`` — the same contract the chat routes
    use.  An empty body of a type that marks it as passthrough (rerank) keeps
    that marker too.
    """
    if resp.body is None:
        raw = Response(
            body=resp.raw_content, status_code=200, content_type="application/json"
        )
        return _passthrough(raw) if handler.empty_body_is_passthrough else raw

    converted = _converted_response(
        resp,
        pipeline,
        handler,
        same_format=same_format,
        source_format=source_format,
        target_format=route.format,
        model=model,
    )
    if converted is not None:
        return converted
    return _passthrough(
        Response(
            body=resp.raw_content, status_code=200, content_type="application/json"
        )
    )


def _upstream_model_name(
    body: dict[str, Any], model: str, config: GatewayConfig
) -> str:
    """Send the name the provider knows the model by, when it declares one.

    The rename belongs to the shared flow — every typed type can need it — and
    the returned name is what the upstream URL is built from, so a Google
    endpoint that carries the model in its path gets the provider's name too.
    """
    upstream_model = config.model_upstream_names.get(model)
    if upstream_model:
        body["model"] = upstream_model
    return body.get("model") or model


def _admit_route(
    config: GatewayConfig,
    handler: TypedHandler,
    route: TypedRoute,
    model: str,
    source_format: str,
    excluded: frozenset[str],
    request: Any,
) -> tuple[TypedRoute, frozenset[str], Response | None]:
    """Skip a breaker-denied provider using the typed pool's normal resolver."""
    ctx = current_lifecycle()
    if ctx is None:
        return route, excluded, None
    preferred = route
    rejection = None
    while not ctx.reserve_attempt(route.provider_name):
        excluded = excluded | {route.provider_name}
        target = None
        if handler.resolve_excluding is not None and model in config.model_failover:
            try:
                target = handler.resolve_excluding(config, model, excluded)
            except ProviderNotReady:
                pass
        if target is None:
            route = preferred
            rejection = ctx.breaker_rejection(preferred.provider_name, request.path)
            break
        route = target
    ctx.note_route(
        source_format=source_format,
        target_format=route.format,
        provider_name=route.provider_name,
        upstream_model=route.upstream_model,
    )
    return route, excluded, rejection


async def _attempt_typed_send(
    *,
    request: Any,
    config: GatewayConfig,
    handler: TypedHandler,
    route: TypedRoute,
    resolver: Any,
    request_id: str,
    source_format: ProviderType,
    model: str,
    body: dict[str, Any],
    upstream_model: str,
    pipeline: Any,
    same_format: bool,
    excluded: frozenset[str],
    refreshed: bool,
) -> tuple[Any, str, Any, bool, Any]:
    """Run one upstream attempt, returning (outcome, kind, payload, flag, state).

    ``kind`` is ``"response"`` for a finished response, ``"retry"`` when the
    caller should resolve again, and ``"error"`` for an error response.
    """
    source = source_format
    upstream_url = _target_url(handler, route, body, upstream_model, config)
    try:
        transport: UpstreamTransport = resolver.for_provider(route.provider_info)
    except MissingLaneTransport as exc:
        return (
            error_response_for_source(
                source,
                503,
                lane_missing_message(exc.provider_name, exc.transport_key),
            ),
            "response",
            None,
            False,
            (excluded, refreshed),
        )
    extra_headers = build_upstream_extra_headers(request, request_id)

    t0 = time.monotonic()
    status_code = 500
    error_detail: str | None = None
    usage: dict[str, Any] = {}
    retrying = False
    try:
        rejection = start_attempt(route.provider_name)
        if rejection is not None:
            return rejection, "response", None, False, (excluded, refreshed)
        note_upstream_started()
        try:
            resp = await transport.send(
                route.provider_info,
                upstream_url,
                body,
                extra_headers=extra_headers,
            )
        except LaneSaturatedError as exc:
            # The lane refused before any upstream send.  Mark the lifecycle
            # now: the finally below would otherwise record the initial 500
            # against the breaker and the request ledger.
            note_local_capacity_refusal(current_lifecycle(), request, exc)
            status_code = 503
            error_detail = str(exc)
            response = _error(
                str(exc),
                "local_capacity",
                503,
                source_format=source,
            )
            response.headers["Retry-After"] = exc.retry_after_header()
            response.headers["x-rosetta-local-capacity"] = exc.reason
            return (
                response,
                "response",
                None,
                False,
                (excluded, refreshed),
            )
        status_code = resp.status_code
        usage = handler.response_usage(route.format, resp.body)
        if resp.is_error:
            error_detail = resp.error_text
            retried = await _retry_action(
                resp,
                route,
                handler,
                config,
                model,
                excluded,
                refreshed=refreshed,
            )
            if retried is not None:
                new_route, refreshed, excluded = retried
                retrying = True
                return (
                    None,
                    "retry",
                    (new_route, error_detail),
                    True,
                    (excluded, refreshed),
                )
            return (
                relay_response(resp, request_id),
                "response",
                None,
                False,
                (
                    excluded,
                    refreshed,
                ),
            )
        inband_error = _inband_error(handler, route, resp)
        if inband_error:
            status_code = 502
            error_detail = inband_error
            return (
                _error(inband_error, "upstream_error", 502, source_format=source),
                "response",
                None,
                False,
                (excluded, refreshed),
            )
        attempt_upstream(config, route.provider_info, route=route, model=model).served()
        return (
            _success_response(
                handler,
                pipeline,
                resp,
                same_format=same_format,
                source_format=source,
                route=route,
                model=model,
            ),
            "response",
            None,
            False,
            (excluded, refreshed),
        )
    except UpstreamTimeoutError as exc:
        status_code = 504
        error_detail = f"Upstream timeout: {exc}"
        attempt_upstream(
            config, route.provider_info, route=route, model=model
        ).unreachable()
        return (
            _error(
                f"Upstream timeout: {exc}",
                "upstream_error",
                504,
                source_format=source,
            ),
            "response",
            None,
            False,
            (excluded, refreshed),
        )
    except UpstreamConnectionError as exc:
        status_code = 502
        error_detail = f"{handler.connection_error_message}: {exc}"
        attempt_upstream(
            config, route.provider_info, route=route, model=model
        ).unreachable()
        return (
            _error(
                error_detail,
                "upstream_error",
                502,
                source_format=source,
            ),
            "response",
            None,
            False,
            (excluded, refreshed),
        )
    finally:
        finish_attempt(status_code)
        duration_ms = (time.monotonic() - t0) * 1000
        if not retrying:
            if handler.log_conversion:
                logger.info(
                    "%s: %s → %s (%s→%s) %dms status=%d",
                    handler.model_type,
                    model,
                    route.provider_name,
                    source_format,
                    route.format,
                    duration_ms,
                    status_code,
                )
            ctx = current_lifecycle()
            if ctx is None or not ctx.local_capacity:
                await finish_typed(
                    request,
                    model=model,
                    source_provider=source_format,
                    target_provider=route.format,
                    provider_name=route.provider_name,
                    status_code=status_code,
                    duration_ms=duration_ms,
                    error_detail=error_detail,
                    model_type=handler.model_type,
                    usage=usage,
                )


async def handle_typed_request(
    request: Any, config: GatewayConfig, handler: TypedHandler
) -> Response:
    """Run one typed (non-LLM) request through the shared flow."""
    request_id = get_request_id(request)
    parsed = _parse_and_resolve(request, config, handler)
    if isinstance(parsed, Response):
        parsed.headers["x-request-id"] = request_id
        return parsed
    body, model, source_format, route = parsed

    logger.debug("%s: detected source format: %s", handler.model_type, source_format)
    resolver = resolver_for_app(request.app)
    excluded: frozenset[str] = frozenset()
    refreshed = False
    while True:
        route, excluded, rejection = _admit_route(
            config, handler, route, model, source_format, excluded, request
        )
        if rejection is not None:
            return rejection
        _prepare_body(handler, body, model, config)
        upstream_model = _upstream_model_name(body, model, config)
        pipeline = handler.build_pipeline(source_format, route.format)
        same_format = source_format == route.format
        original_body = copy.deepcopy(body) if same_format else None
        target_body, conversion_error = _converted_body(
            handler, pipeline, body, route, source_format
        )
        if conversion_error is not None:
            conversion_error.headers["x-request-id"] = request_id
            return conversion_error
        check_same_format_fidelity(
            handler.model_type,
            source_format,
            route.format,
            original_body,
            target_body,
            "request",
            model=model,
        )
        outcome, kind, payload, retrying, state = await _attempt_typed_send(
            request=request,
            config=config,
            handler=handler,
            route=route,
            resolver=resolver,
            request_id=request_id,
            source_format=source_format,
            model=model,
            body=target_body,
            upstream_model=upstream_model,
            pipeline=pipeline,
            same_format=same_format,
            excluded=excluded,
            refreshed=refreshed,
        )
        if kind == "retry":
            route, _error_detail = payload
            excluded, refreshed = state
            continue
        response = outcome
        response.headers["x-request-id"] = request_id
        return response


__all__ = ["TypedHandler", "detect_source_format", "handle_typed_request"]
