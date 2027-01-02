"""The chat routes: the shared proxy handler and the five format handlers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast


if TYPE_CHECKING:
    pass

from llm_rosetta_gateway._vendor.httpserver import (
    App,
    Response,
    StreamingResponse,
)
from llm_rosetta.api import ProviderType

from ..middleware.auth import (
    api_key_context_var,
)
from llm_rosetta.contracts.routing import ResolvedRoute

from ..config import GatewayConfig
from .google_versions import google_route_paths
from ..routing import SelectionContext, declared_session
from ..proxy.failover import admit_route
from ..proxy.prepare import google_model_name
from ..proxy.lifecycle import current_lifecycle, instrumented_handler
from ..transport import (
    MissingLaneTransport,
    ProviderInfo,
    TransportResolver,
    lane_missing_message,
    provider_lane_key,
    resolver_for_app,
)
from ..middleware.headers import (
    build_upstream_extra_headers,
    get_preflight_tokens_override,
)
from ..observability.logging import get_logger

from ..proxy import (
    ProviderMetadataStore,
    detect_stream_request,
    error_response_for_source,
    extract_model,
    handle_non_streaming,
    handle_streaming,
    model_not_found_fields,
)
from ..transport.provider_readiness import ProviderNotReady


logger = get_logger()


#: Header an admin test request uses to reach one provider of a multi-provider
#: model.  Honoured only on requests authenticated with the internal token, so
#: a client key cannot pick its own provider.
PINNED_PROVIDER_HEADER = "x-rosetta-provider-pin"

#: Presence marks the request as pinning one exact lane, not merely its
#: provider.  The upstream header alone cannot say "the lane with no
#: ``upstream_model``", because an absent value and an empty value look the
#: same; this flag makes the pair ``(provider, upstream-or-None)`` explicit.
LANE_PIN_HEADER = "x-rosetta-lane-pin"

#: The lane half of an internal pin: one upstream model of the pinned
#: provider.  Two lanes of one provider are distinct candidates, so a probe
#: that means "the eco lane" has to say so.
PINNED_UPSTREAM_HEADER = "x-rosetta-upstream-pin"

#: Header an admin capability probe uses to make one request with the
#: capability gate and the pipeline's strip passes turned off.  A probe has to
#: ask the upstream what it accepts; narrowing it by the entry's current
#: declaration would make the answer describe the config, not the model.
PROBE_CAPABILITY_HEADER = "x-rosetta-capability-probe"

#: Provider lane an unsaved-model capability probe targets.  The fetch drawer
#: probes a model before the operator saves it, so the model is not in the
#: routing table yet; these internal-only headers name the configured provider
#: and the upstream model to test, and the handler builds a one-lane selection
#: from them instead of looking the model up.  Ignored without the internal
#: token and the probe header.
PROBE_PROVIDER_HEADER = "x-rosetta-probe-provider"
PROBE_UPSTREAM_HEADER = "x-rosetta-probe-upstream"


def _internal(key_ctx: Any) -> bool:
    """Whether this request authenticated with the gateway's internal token.

    A key's *label* is a display string an operator can choose, so it must not
    grant internal powers: only the token minted at startup does that.
    """
    return bool(key_ctx is not None and getattr(key_ctx, "internal", False))


def _pinned_provider(request: Any, key_ctx: Any) -> str | None:
    """The provider this request must be served by, if the caller may pin one."""
    if not _internal(key_ctx):
        return None
    return request.headers.get(PINNED_PROVIDER_HEADER) or None


def _pinned_lane(request: Any, key_ctx: Any) -> tuple[str, str | None] | None:
    """The exact ``(provider, upstream)`` lane an internal pin names, if any.

    The upstream half may be ``None``: a lane that inherits the model-level
    ``upstream_model`` has no value of its own, and pinning only its provider
    would let the strategy choose a sibling.
    """
    if not _internal(key_ctx):
        return None
    if not request.headers.get(LANE_PIN_HEADER):
        return None
    provider = request.headers.get(PINNED_PROVIDER_HEADER) or None
    if not provider:
        return None
    return (provider, request.headers.get(PINNED_UPSTREAM_HEADER) or None)


def _probe_capability(request: Any, key_ctx: Any) -> str | None:
    """The capability an internal probe request is checking, if any.

    Honoured only for the internal token, the same condition the provider pin
    uses: a client key must not be able to turn capability enforcement off.
    """
    if not _internal(key_ctx):
        return None
    return request.headers.get(PROBE_CAPABILITY_HEADER) or None


def _probe_lane(request: Any, key_ctx: Any) -> tuple[str, str | None] | None:
    """The unsaved provider lane an internal capability probe targets, if any.

    Only an internal request that already carries the probe header may name
    a lane outside ``config.models``; a client cannot reach this path because
    ``_internal`` and ``_probe_capability`` both need the internal token.
    """
    if _probe_capability(request, key_ctx) is None:
        return None
    provider = request.headers.get(PROBE_PROVIDER_HEADER) or None
    if not provider:
        return None
    return (provider, request.headers.get(PROBE_UPSTREAM_HEADER) or None)


def _probe_selection(
    config: GatewayConfig,
    model: str,
    source_provider: ProviderType,
    lane: tuple[str, str | None],
) -> SelectionContext:
    """A one-lane selection context for probing an unsaved model."""
    from ..routing import ModelRoute, ProviderEntry

    provider, upstream = lane
    route = ModelRoute(
        providers=[ProviderEntry(name=provider, upstream_model=upstream)],
        route_id=f"capability-probe:{provider}:{upstream or ''}",
    )
    ctx = SelectionContext(model, str(source_provider))
    ctx.install_route(
        model_route=route,
        providers=config.providers,
        provider_types=config.provider_types,
        provider_shim_names=config.provider_shim_names,
        provider_account_tokens=config.provider_account_tokens,
        model_capabilities={},
    )
    ctx.with_pinned_provider(provider, (provider, upstream))
    ctx.with_capability_probe()
    return ctx


def _llm_selection(
    request: Any,
    config: GatewayConfig,
    model: str,
    source_provider: ProviderType,
    probe_capability: str | None,
    key_ctx: Any,
    request_id: str,
) -> SelectionContext | Response:
    """Pick the selection context for a chat request, or the refusal response."""
    probe_lane = _probe_lane(request, key_ctx) if probe_capability else None
    if probe_lane is not None:
        if probe_lane[0] not in config.providers:
            resp = error_response_for_source(
                source_provider,
                404,
                f"Unknown provider: '{probe_lane[0]}'",
            )
            resp.headers["x-request-id"] = request_id
            return resp
        return _probe_selection(config, model, source_provider, probe_lane)
    if model not in config.models:
        return _unknown_model_response(config, source_provider, model, request_id)
    return config.selection_context(
        model,
        source_provider,
        pinned_provider=_pinned_provider(request, key_ctx),
        pinned_lane=_pinned_lane(request, key_ctx),
        capability_probe=bool(probe_capability),
    )


def _unknown_model_response(
    config: GatewayConfig,
    source_provider: ProviderType,
    model: str,
    request_id: str,
) -> Response:
    """The 404 for a model the gateway does not serve, in the client's own format.

    Each wire has its own spelling for "no such model": OpenAI's formats carry
    ``code: model_not_found``, Anthropic's type is ``not_found_error`` and
    Google's status is ``NOT_FOUND``.
    """
    # The catalogue is only named to a key that may see it: a restricted key
    # gets the bare 404, the same set its listing shows.
    note = unknown_model_note(api_key_context_var.get(), config)
    resp = error_response_for_source(
        source_provider,
        404,
        f"Unknown model: '{model}'{note}",
        **model_not_found_fields(source_provider),
    )
    resp.headers["x-request-id"] = request_id
    return resp


def _resolve_or_error(
    config: GatewayConfig,
    selection: SelectionContext,
    request_id: str,
) -> tuple[ResolvedRoute, ProviderInfo] | Response:
    """Resolve the selection's model to route+provider, or a Response on failure."""
    source_provider = cast(ProviderType, selection.source_format)
    model = selection.model
    try:
        return config.resolve(selection)
    except ProviderNotReady as exc:
        # A capability mismatch will not heal by retrying: it is the request
        # that asks for something this route never serves.
        resp = error_response_for_source(source_provider, exc.http_status(), str(exc))
        resp.headers["x-request-id"] = request_id
        retry_after = exc.retry_after_header()
        if retry_after is not None:
            # A quota block has a known end, which is exactly what this header
            # is for; startup does not, so it keeps the short default.
            resp.headers["Retry-After"] = retry_after
        return resp
    except KeyError:
        return _unknown_model_response(config, source_provider, model, request_id)


async def _proxy_handler(
    request: Any,
    source_provider: ProviderType,
    model_override: str | None = None,
    force_stream: bool = False,
) -> Response | StreamingResponse:
    """Shared handler for all proxy endpoints."""
    config = request.app.gateway_config
    assert config is not None

    async def _handle(
        request: Any, config: GatewayConfig
    ) -> Response | StreamingResponse:
        return await _handle_llm(
            request, config, source_provider, model_override, force_stream
        )

    return await instrumented_handler(
        request,
        config,
        _handle,
        source_format=source_provider,
        error_phase="conversion",
        error_format=source_provider,
    )


def _model_rules(config: Any, model: str) -> tuple[Any, ...]:
    """A model's rules, or an empty tuple.

    Duck-typed: a test can hand the handler a config whose ``models`` is the
    raw document rather than the parsed table, and a model without a routing
    block has no rules either way.
    """
    route = getattr(config, "models", {}).get(model)
    return getattr(getattr(route, "routing", None), "rules", ())


def _missing_request_field(source: ProviderType, body: dict[str, Any]) -> str | None:
    if source == "chat_completions" and "messages" not in body:
        return "messages"
    # A stored prompt or an upstream conversation can provide the input.
    if source == "open_responses" and not any(
        key in body
        for key in (
            "input",
            "prompt",
            "previous_response_id",
            "conversation",
            "instructions",
        )
    ):
        return "input"
    return None


def _entry_capabilities(config: Any, model: str) -> bool:
    """Whether capability routing is active for *model*.

    True when any candidate declares its own capabilities, **or** when the
    model itself has declared capabilities in the config (an explicit
    per-model list, or a shim's ``default_capabilities``).  Either way the
    request's own needs must be computed, because the eligibility stage
    compares them against one of those sets (#1908).  A model with neither
    declaration is left alone, exactly as before.

    Duck-typed like :func:`_model_rules`: a model entry may be a bare name in
    a test's raw document, and it has no entries to read.
    """
    route = getattr(config, "models", {}).get(model)
    entries = getattr(route, "providers", None) or ()
    if any(getattr(entry, "capabilities", None) is not None for entry in entries):
        return True
    declared = getattr(config, "declared_capability_models", None)
    return isinstance(declared, (set, frozenset)) and model in declared


def _rule_facts(
    source_provider: str,
    body: dict[str, Any],
    request: Any,
    *,
    need_tokens: bool = True,
    session_key: str | None = None,
):
    """What the model's rules may read, from the source request in IR form.

    ``need_tokens`` says whether a rule reads the token estimate.  The estimate
    serializes the whole history, so the request path passes ``False`` for a
    model whose rules never read it (capability routing alone needs only the
    image, tool and reasoning facts).

    Rules read the IR, never the source body, so one rule means the same
    thing whichever dialect the client spoke.  The conversion here is the
    source→IR leg alone and runs only for a model that has rules; a model
    without them pays nothing.  A conversion failure is not fatal: the engine
    will report it properly a moment later, and a rule must not fail a request.

    Returns:
        The facts, and the pre-read the pipeline may adopt instead of reading
        the body again (``None`` when the body did not convert).
    """
    from llm_rosetta.api import preread_request

    from ..routing import facts_from_ir

    agents: list[str] = []
    explicit = request.headers.get("x-rosetta-agent")
    if explicit:
        agents.extend(part.strip() for part in explicit.split(",") if part.strip())
    user_agent = request.headers.get("user-agent")
    if user_agent:
        agents.append(user_agent)

    pre = preread_request(source_provider, body, session_key=session_key)
    facts = facts_from_ir(
        pre.ir if pre is not None else None,
        agents=tuple(agents),
        need_tokens=need_tokens,
    )
    return facts, pre


def model_allowed(kctx: Any, model: str) -> bool:
    """Whether the authenticated key may call *model*.

    ``None`` (no key context: open deployment or the internal token) and a
    context whose allowlist holds ``*`` are unrestricted.  An empty allowlist
    allows nothing: it is what a damaged record reads as, and widening a key
    on unreadable data would be the wrong direction for an authorization
    control.

    Args:
        kctx: The request's :class:`KeyContext`, or None.
        model: The model id the request names.

    Returns:
        True when the request may proceed.
    """
    if sees_every_model(kctx):
        return True
    allowed = getattr(kctx, "allowed_models", None) or ()
    return model in allowed


def unknown_model_note(kctx: Any, config: GatewayConfig) -> str:
    """The catalogue a 404 may name, or nothing for a key that may not see it.

    Args:
        kctx: The request's :class:`KeyContext`, or None.
        config: The gateway config, whose models are the catalogue.

    Returns:
        ``". Configured models: …"`` for an unscoped key, ``""`` otherwise.
    """
    if not sees_every_model(kctx):
        return ""
    return f". Configured models: {', '.join(sorted(config.models.keys()))}"


def sees_every_model(kctx: Any) -> bool:
    """Whether *kctx* is unscoped, so every model and the catalogue are its own.

    Args:
        kctx: The request's :class:`KeyContext`, or None.

    Returns:
        True for no key context, and for a key whose allowlist holds ``*``.
    """
    if kctx is None:
        return True
    allowed = getattr(kctx, "allowed_models", None)
    return allowed is None or "*" in allowed


def visible_models(kctx: Any, names: Any) -> list[str]:
    """The model names *kctx* may see, in the order given.

    A key scoped to one model has no reason to read the deployment's whole
    catalogue, so the listings answer with what the key can call.

    Args:
        kctx: The request's :class:`KeyContext`, or None.
        names: The model names the deployment serves.

    Returns:
        The names that survive the key's allowlist.
    """
    return [name for name in names if model_allowed(kctx, name)]


def missing_lane_response(
    provider_info: ProviderInfo,
    source_format: ProviderType,
    request_id: str,
) -> Response:
    """Build the 503 for a provider whose lane transport is not installed.

    Args:
        provider_info: The resolved provider, whose lane is missing.
        source_format: The client-facing format, for the error envelope.
        request_id: The request id to put on the refusal.

    Returns:
        The refusal response.
    """
    transport_key = provider_lane_key(provider_info)
    response = error_response_for_source(
        source_format,
        503,
        lane_missing_message(str(getattr(provider_info, "name", "")), transport_key),
    )
    response.headers["x-request-id"] = request_id
    return response


def lane_transport_for(
    request: Any,
    provider_info: ProviderInfo,
    source_format: ProviderType,
    request_id: str,
) -> Any | Response:
    """Return the transport that carries a provider's lane.

    ``app.transport`` is read at request time so a replaced attribute (an
    embedder's transport, a test's stub) is honoured.  A non-HTTP lane with no
    instance is a configuration/gateway mismatch, not an HTTP lane: falling
    back would dial the lane's placeholder host and report a DNS failure that
    says nothing about what is actually missing.

    Args:
        request: The request being served.
        provider_info: The resolved provider, whose ``transport_key`` names the
            lane.
        source_format: The client-facing format, for the error envelope.
        request_id: The request id to put on the refusal.

    Returns:
        The lane's transport, or a 503 :class:`Response` when the provider
        names a non-HTTP lane this gateway does not have.
    """
    try:
        return resolver_for_app(request.app).for_provider(provider_info)
    except MissingLaneTransport:
        return missing_lane_response(provider_info, source_format, request_id)


async def _handle_llm(
    request: Any,
    config: GatewayConfig,
    source_provider: ProviderType,
    model_override: str | None,
    force_stream: bool,
) -> Response | StreamingResponse:
    """The chat route's own work, run inside the shared lifecycle."""
    ctx = current_lifecycle()
    assert ctx is not None

    body = ctx.body
    if body is None:
        resp = error_response_for_source(source_provider, 400, "Invalid JSON body")
        resp.headers["x-request-id"] = ctx.request_id
        return resp

    # Determine model
    model = model_override or extract_model(source_provider, body)
    if not model:
        resp = error_response_for_source(
            source_provider, 400, "Missing 'model' in request body"
        )
        resp.headers["x-request-id"] = ctx.request_id
        return resp

    # If model came from URL (Google), inject it into body for the converter
    if model_override:
        body["model"] = model_override

    # Who the request is, read once and carried on the selection context:
    # provider selection needs it now, and the upstream credential and session
    # identity will need it again once the request has been converted.
    _kctx = api_key_context_var.get()
    probe_capability = _probe_capability(request, _kctx)
    # A key may name the models it can call; `*` is every model the gateway
    # serves.  Checked before the model lookup so the refusal does not depend
    # on the model existing — an unconfigured name is refused as surely as a
    # configured one it may not use.  The listings and the 404 note answer the
    # same allowlist, so the check is not the only place it applies.
    if not model_allowed(_kctx, model):
        resp = error_response_for_source(
            source_provider,
            403,
            f"This API key is not allowed to use model '{model}'",
        )
        resp.headers["x-request-id"] = ctx.request_id
        return resp
    selection = _llm_selection(
        request,
        config,
        model,
        source_provider,
        probe_capability,
        _kctx,
        ctx.request_id,
    )
    if isinstance(selection, Response):
        return selection
    missing = _missing_request_field(source_provider, body)
    if missing:
        return error_response_for_source(
            source_provider,
            400,
            f"Missing '{missing}' in request body",
            error_code="missing_required_parameter",
        )
    selection.with_client(_kctx.key_hash if _kctx else None)
    # The conversation identity is read from the request as the client sent
    # it: a carrier header, a body metadata field, or — failing both — the
    # opening.  Handing it over here keeps that read before conversion, where a
    # converter has not moved a cache mark.
    selection.with_source_request(request.headers, body)

    # A model with rules needs the request in IR form before the chain runs;
    # one without them never pays for the extra read leg.
    # The IR is built when a rule will read it, and also when a candidate
    # declares capabilities: the request's own needs (vision, tools,
    # reasoning) are what those declarations are compared against.
    if not probe_capability and (
        _model_rules(config, model) or _entry_capabilities(config, model)
    ):
        from ..routing import required_capabilities
        from ..routing.rules import reads_tokens

        facts, pre = _rule_facts(
            source_provider,
            body,
            request,
            need_tokens=reads_tokens(_model_rules(config, model)),
            session_key=declared_session(
                selection.headers,
                selection.source_body,
                client=selection.identity.client,
            ),
        )
        selection.with_preread(pre)
        selection.with_rule_facts(facts)
        selection.with_required_capabilities(required_capabilities(facts))

    # Resolve target provider via unified routing
    result = _resolve_or_error(config, selection, ctx.request_id)
    if isinstance(result, Response):
        return result
    admitted = admit_route(config, selection, result)
    if admitted is None:
        preferred = result[0]
        ctx.note_route(
            provider_name=preferred.provider_name,
            target_format=preferred.target_provider,
            upstream_model=preferred.upstream_model,
        )
        return ctx.breaker_rejection(preferred.provider_name)
    route, provider_info = admitted

    # Model alias: replace the model name in the request body with the
    # actual upstream identifier so the converter and upstream provider
    # both see the correct name.
    if route.upstream_model:
        body["model"] = route.upstream_model

    ctx.note_route(
        model=model,
        target_format=route.target_provider,
        provider_name=route.provider_name,
        upstream_model=route.upstream_model,
    )

    # Determine streaming
    is_stream = force_stream or detect_stream_request(source_provider, body)
    ctx.note_route(is_stream=is_stream)

    model_label = (
        f"{model} (upstream={route.upstream_model})" if route.upstream_model else model
    )
    logger.info(
        "[%s] %s -> %s | model=%s stream=%s",
        ctx.request_id,
        source_provider,
        route.target_provider,
        model_label,
        is_stream,
    )

    store: ProviderMetadataStore = request.app.metadata_store

    # Forward only explicitly supported client headers to upstream. For
    # providers that declare a per-conversation session header, a client-sent
    # value is preserved (docs recommend forwarding it verbatim); it overrides
    # the gateway-derived value in the transport.
    extra_headers = build_upstream_extra_headers(
        request, ctx.request_id, session_header=provider_info.session_header
    )

    # --- Metrics instrumentation ---
    if is_stream:
        metrics = getattr(request.app, "metrics", None)
        if metrics:
            metrics.active_streams += 1

    selection.with_key_affinity(
        config.provider_key_affinity.get(route.provider_name, True)
    )
    capture_state = getattr(request.app, "capture_state", None)

    # Which transport carries this lane: a provider that names one of the
    # app's extra transports gets it, everything else the HTTP transport.  The
    # resolver is passed on so failover resolves the lane of the provider it
    # moves to, rather than reusing the one that just refused.
    resolver: TransportResolver = resolver_for_app(request.app)
    try:
        lane_transport = resolver.for_provider(provider_info)
    except MissingLaneTransport:
        return missing_lane_response(provider_info, source_provider, ctx.request_id)

    if is_stream:
        preflight_override = get_preflight_tokens_override(request)
        preflight = (
            preflight_override
            if preflight_override is not None
            else route.preflight_token_count
        )

        response, profile = await handle_streaming(
            route,
            provider_info,
            body,
            reported_model=model,
            transport=lane_transport,
            resolver=resolver,
            metadata_store=store,
            extra_headers=extra_headers,
            entry_id=ctx.entry_id,
            request_log=getattr(request.app, "request_log", None),
            metrics=getattr(request.app, "metrics", None),
            persistence=ctx.dump_store,
            preflight_token_count=preflight,
            selection=selection,
            capture_state=capture_state,
            config=config,
        )
    else:
        response, profile = await handle_non_streaming(
            route,
            provider_info,
            body,
            transport=lane_transport,
            resolver=resolver,
            metadata_store=store,
            extra_headers=extra_headers,
            persistence=ctx.dump_store,
            entry_id=ctx.entry_id,
            selection=selection,
            capture_state=capture_state,
            config=config,
        )
    ctx.profile = profile
    return response


async def handle_chat_completion(request: Any) -> Response | StreamingResponse:
    return await _proxy_handler(request, source_provider="chat_completions")


async def handle_messages(request: Any) -> Response | StreamingResponse:
    return await _proxy_handler(request, source_provider="messages")


async def handle_open_responses(request: Any) -> Response | StreamingResponse:
    return await _proxy_handler(request, source_provider="open_responses")


async def handle_google_generate(
    request: Any, model_path: str = ""
) -> Response | StreamingResponse:
    resource, separator, action = model_path.rpartition(":")
    model = google_model_name(resource)
    if not separator or not model or not action:
        return error_response_for_source(
            "google_generate", 400, "Expected a model and action in the request path"
        )
    if action in ("generateContent", "streamGenerateContent"):
        return await _proxy_handler(
            request,
            source_provider="google_generate",
            model_override=model,
            force_stream=(
                action == "streamGenerateContent"
                or "sse" in request.query_params.get("alt", [])
            ),
        )
    elif action == "batchGenerateContent":
        # Same-dialect batch relay (#1509 B3): this shares the chat route's
        # path pattern and method, so it is dispatched here rather than
        # registered a second time; it gets the chat route's own
        # instrumented_handler wrapping, not batch_relay's convenience one
        # (routes_batch._wrap), which is for routes with no model in the URL.
        from .routes_batch import gemini_batch_create

        config = request.app.gateway_config
        assert config is not None

        async def _handle(request: Any, config: Any) -> Response:
            return await gemini_batch_create(request, config, model)

        return await instrumented_handler(
            request,
            config,
            _handle,
            source_format="google_generate",
            error_phase="relay",
            error_format="google_generate",
        )
    else:
        # No header here: the rejection recorder sets `x-request-id` from the
        # request context, and that is the id the request-log row carries.
        return error_response_for_source(
            "google_generate", 404, "Unknown Google GenAI method"
        )


async def handle_google_interactions(
    request: Any,
) -> Response | StreamingResponse:
    return await _proxy_handler(request, source_provider="google_interactions")


_LLM_ROUTE_HANDLERS: dict[str, Callable[..., Any]] = {
    "chat_completions": handle_chat_completion,
    "messages": handle_messages,
    "open_responses": handle_open_responses,
    "google_generate": handle_google_generate,
    "google_interactions": handle_google_interactions,
}


def _register_llm_routes(app: App) -> None:
    """Register the chat routes declared by the ``llm`` model type."""
    from ..model_types import get_model_type

    descriptor = get_model_type("llm")
    if descriptor is None:
        raise RuntimeError("the 'llm' model type is not registered")

    for spec in descriptor.routes:
        handler = _LLM_ROUTE_HANDLERS.get(spec.source_format or "")
        if handler is None:
            raise RuntimeError(
                f"llm route {spec.path!r} names unknown source format "
                f"{spec.source_format!r}"
            )
        route = _llm_route_handler(handler)
        # The Gemini lane accepts both API-version prefixes (#1936); every
        # other format's path is returned unchanged by the helper.
        for path in google_route_paths(spec.path):
            app.route(path, methods=spec.methods)(route)


def _llm_route_handler(handler: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt a chat handler to the router's ``(request, **path_params)`` call."""

    async def _route(request: Any, **path_params: Any) -> Response:
        return await handler(request, **path_params)

    return _route
