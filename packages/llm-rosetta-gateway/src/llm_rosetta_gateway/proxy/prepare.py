"""The request stages the streaming and the non-streaming paths share.

Both handlers start a request the same way: read the stream flag and the
model, build the conversion pipeline and convert the body (a conversion
failure is a 400 in the client's format), check same-format fidelity, and run
the routing stages that pick the conversation identity.  :func:`prepare_request`
does that once and hands either handler a :class:`PreparedRequest`, or raises
:class:`RequestRefused` with the response to send.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from llm_rosetta.api import (
    ConversionError,
    ConversionPipeline,
    ProviderType,
    get_shim,
    resolve_format,
)
from llm_rosetta.contracts.routing import ResolvedRoute

from llm_rosetta_gateway._vendor.httpserver import Response
from llm_rosetta_gateway.observability.error_dump import dump_error

from ..observability.logging import (
    log_converted_request,
    log_original_request,
)
from ..routing import (
    ConversationIdentity,
    ProviderKeyAffinity,
    RoutingChain,
    SelectionContext,
    SessionHeaderAffinity,
)
from ..routing.conversation import declared_session, note_conversation
from ..transport import (
    ProviderInfo,
)
from .errors import (
    error_response_for_source,
)
from ..transport.mcp_fetch import FetchPolicy
from .fidelity import (
    _fidelity_check_and_dump,
)
from .image_fetch import fetch_image
from .mcp_loop import serves_mcp
from .mcp_resolve import resolve_mcp_groups
from .metadata import (
    ProviderMetadataStore,
    route_scope,
)


def _inject_stream_flags(
    target_provider: ProviderType, body: dict[str, Any], *, stream: bool
) -> dict[str, Any]:
    """Inject provider-specific stream flags into an outbound request body.

    Returns the body unchanged when *stream* is False. When True, returns
    a shallow copy with stream flags set for the target provider.
    """
    if not stream:
        return body
    body = dict(body)
    if target_provider == "chat_completions":
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    elif target_provider in ("open_responses", "messages"):
        body["stream"] = True
    elif target_provider == "google_interactions":
        body["stream"] = True
    # Google (generateContent) streaming is signaled via URL, not body
    return body


def detect_stream_request(source_provider: ProviderType, body: dict[str, Any]) -> bool:
    """Detect if the incoming request asks for streaming."""
    if source_provider in (
        "chat_completions",
        "open_responses",
        "messages",
        "google_interactions",
    ):
        return bool(body.get("stream", False))
    # Google (generateContent) streaming is determined by the endpoint path, not the body
    return False


#: The Gemini lane's model path segment: ``/v1beta/models/<model>:verb``.
_MODEL_IN_PATH = re.compile(r"/v1(?:beta)?/models/([^/:]+)")


def extract_model(
    source_provider: ProviderType, body: Mapping[str, Any], path: str = ""
) -> str | None:
    """Extract the model name from a source-format request.

    Every chat dialect names its model in the body under ``"model"``.  The
    Gemini lane is the one dialect that puts it in the URL path instead
    (``/v1beta/models/<model>:generateContent``); its route copies the path
    segment into the body before conversion, and a caller that runs before
    routing (the rate limiter) passes *path* so the same rule answers both.
    This is the only place either rule is written.

    Args:
        source_provider: The request's source format.  Only
            ``google_generate`` reads its model from *path*.
        body: The parsed source-format request body.
        path: The request path, for the Gemini lane.

    Returns:
        The model name, or ``None`` when the request names none.
    """
    if source_provider == "google_generate":
        match = _MODEL_IN_PATH.search(path)
        if match:
            return match.group(1)
    model = body.get("model")
    return model if isinstance(model, str) else None


_REQUEST_STAGES = RoutingChain(
    [ConversationIdentity(), ProviderKeyAffinity(), SessionHeaderAffinity()]
)


def _apply_request_stages(ctx: SelectionContext) -> ProviderInfo:
    """Fill in the stage-2 decisions and return the transport config to use.

    The caller sets ``ctx.provider_info`` and ``ctx.ir_request`` first; what
    comes back is the transport config to send with.  The conversation id the
    first stage derived is published for the request log, which is written
    after the handler returns and has no other way to reach it.
    """
    _REQUEST_STAGES.run(ctx)
    note_conversation(ctx.identity.conversation)
    provider_info = ctx.provider_info
    assert provider_info is not None  # the caller sets it before running these
    return provider_info


async def _resolve_mcp(
    ir_request: dict[str, Any], route: ResolvedRoute, config: Any | None
) -> dict[str, list[dict[str, Any]]] | None:
    """Resolve the MCP servers a request declares; ``None`` when it declares none."""
    groups = ir_request.get("tool_groups") or {}
    if not any(g.get("source") is not None for g in groups.values()):
        return None
    shim = get_shim(route.shim_name) if route.shim_name else None
    takes_non_url = (
        resolve_format(route.target_provider) == "open_responses"
        and shim is not None
        and shim.tools.mcp != "none"
    )
    policy = getattr(config, "mcp_fetch_policy", None) or FetchPolicy()
    return await resolve_mcp_groups(
        ir_request, policy=policy, carries_non_url_origins=takes_non_url
    )


def with_required_headers(
    extra_headers: dict[str, str] | None, pipeline: ConversionPipeline
) -> dict[str, str] | None:
    """The request-scoped headers plus the tokens the written body asked for.

    A writer that emits a shape the upstream takes only under a header (the
    Anthropic connector's MCP blocks, under ``anthropic-beta``) asks for it
    while writing.  The tokens go on the request-scoped headers; the transport
    merges them with the provider's static value (see ``COMBINED_HEADERS``).
    A body that needs nothing returns the headers as they were.
    """
    required = pipeline.required_upstream_headers
    if not required:
        return extra_headers
    merged = dict(extra_headers or {})
    for name, tokens in required.items():
        merged[name] = ",".join(tokens)
    return merged


@dataclass
class PreparedRequest:
    """What both request handlers need before their transports diverge.

    Built by :func:`prepare_request`; the two handlers read it and then take
    their own path — one opens a JSON request, the other an SSE stream.
    """

    pipeline: ConversionPipeline
    target_body: dict[str, Any]
    provider_info: ProviderInfo
    model: str


class RequestRefused(Exception):
    """The prelude answered the request itself; the caller returns the response.

    A conversion failure is the source dialect's own ``400``, and it is
    decided in one place instead of once per handler.
    """

    def __init__(self, response: Response, profile: dict[str, Any]) -> None:
        super().__init__("the request was refused before it reached an upstream")
        self.response = response
        self.profile = profile


#: EXPERIMENT switch for the #1274 S3 prototype (off by default, not a config key).
_S3_PREFIX = os.environ.get("LLM_ROSETTA_S3_PREFIX") == "1"


async def prepare_request(
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    *,
    metadata_store: ProviderMetadataStore,
    persistence: Any | None,
    entry_id: str | None,
    selection: SelectionContext,
    profile: dict[str, Any],
    config: Any | None = None,
    quiet: bool = False,
    tool_search_bridge: Any = None,
) -> PreparedRequest:
    """Build the pipeline and the target body both handlers send.

    The steps here are the same whatever the response mode: build the
    pipeline, convert the request to the target dialect, report a conversion
    failure as the source's ``400``, record the request's fidelity, flatten
    the system message when the model asks for it, and run the request
    stages that pick the transport config.

    The body is already wire-ready when the conversion returns: every
    ``*_to_provider`` strips the internal ``_llm_rosetta_provider_metadata``
    carrier at the converter boundary (#941).  The gateway used to repeat
    that walk here; on a production-sized body it was a second full pass
    over the whole history that always found nothing (#1410).

    Args:
        route: The resolved route the request will take.
        provider_info: The provider's transport config, before the stages.
        body: The source-format request body.
        metadata_store: The provider metadata store the conversion writes to.
        persistence: Request-log persistence, for the failure dump.
        entry_id: The request-log entry this request is recorded under.
        selection: The routing context the request stages read and fill.
        profile: The per-request profile dict, updated in place.
        config: The live config, for the MCP fetch policy.  ``None`` means the
            default policy (public addresses only, nothing allowlisted).
        quiet: Do not log the conversion's losses.  Set for a look that only
            reads state; the step that follows reports them.

    Returns:
        The pipeline, the converted body, the provider info the stages chose,
        and the model the client named.

    Raises:
        RequestRefused: The conversion failed; ``response`` is the answer and
            ``profile`` is the dict to return with it.
    """
    model = extract_model(route.source_provider, body) or ""

    # The conversation as the client declared it, read before conversion: it
    # keys the per-session validation cursor inside the pipeline.  A request
    # that declared nothing gets no key — a content-derived id can name two
    # conversations at once (#1274 S2).
    session_key = declared_session(
        selection.headers,
        selection.source_body,
        client=selection.identity.client,
    )

    pipeline = ConversionPipeline(
        route.source_provider,
        route.target_provider,
        target_shim=route.shim_name,
        upstream_model=model,
        model_capabilities=route.model_capabilities,
        reasoning_config_override=route.reasoning_override,
        supports_custom_tools=route.supports_custom_tools,
        allow_permission_widening=route.allow_permission_widening,
        mcp_executor=serves_mcp(route.source_provider, body),
        log_warnings=not quiet,
        max_tool_description_length=route.max_tool_description_length,
        hoist_system_messages=route.hoist_system_messages,
        image_fetcher=fetch_image,
        session_key=session_key,
    )

    # Phase 1+2: Source → IR → Target
    try:
        if (
            _S3_PREFIX
            and session_key
            and route.source_provider == "messages"
            and route.target_provider == "chat_completions"
            and tool_search_bridge is None
            and not body.get("mcp_servers")
        ):
            # EXPERIMENT (#1274 S3): convert only what the session has not.
            from llm_rosetta.pipeline import prefix_cache as _pc

            def _run(part: dict[str, Any]) -> dict[str, Any]:
                nonlocal pipeline
                pipeline = ConversionPipeline(
                    route.source_provider,
                    route.target_provider,
                    target_shim=route.shim_name,
                    upstream_model=model,
                    model_capabilities=route.model_capabilities,
                    reasoning_config_override=route.reasoning_override,
                    supports_custom_tools=route.supports_custom_tools,
                    allow_permission_widening=route.allow_permission_widening,
                    mcp_executor=serves_mcp(route.source_provider, body),
                    log_warnings=not quiet,
                    max_tool_description_length=route.max_tool_description_length,
                    hoist_system_messages=route.hoist_system_messages,
                    image_fetcher=fetch_image,
                    session_key=session_key,
                )
                ir = pipeline.read_request(
                    part,
                    on_ir_ready=lambda i: metadata_store.inject_into_request(
                        i, route_scope(route, model)
                    ),
                )
                return pipeline.write_request(ir, mcp_listings=None)

            # A tool call's provider metadata is injected into the IR and the
            # Chat writer emits it (``extra_content``), so the cursor records
            # each call's entry (its creation time identifies it; an expired
            # entry reads as absent, as ``inject_into_request`` would evict it).
            scope = route_scope(route, model)

            def _resolver(ids: list[str]) -> list[Any]:
                entries = metadata_store._store  # EXPERIMENT: private access
                ttl = metadata_store._ttl
                now = time.monotonic()
                out: list[Any] = []
                for call_id in ids:
                    e = entries.get((scope, call_id))
                    out.append(
                        None if e is None or now - e.created > ttl else e.created
                    )
                return out

            target_body = _pc.convert_messages_request(
                body,
                session_key,
                _run,
                extra=repr((route.shim_name, route.model_capabilities, model)).encode(),
                resolver=_resolver,
            )
            ir_request = pipeline.ir_request
        else:
            ir_request = pipeline.read_request(
                body,
                on_ir_ready=lambda ir: metadata_store.inject_into_request(
                    ir, route_scope(route, model)
                ),
            )
            if tool_search_bridge is not None:
                tool_search_bridge.apply_request(ir_request)
            listings = await _resolve_mcp(ir_request, route, config)
            target_body = pipeline.write_request(ir_request, mcp_listings=listings)
            if tool_search_bridge is not None:
                # The corpus is the post-plan tool list: the client's tools plus
                # the members plan_mcp_groups expanded (plus intrinsic kinds).
                tool_search_bridge.augment_after_write(pipeline)
    except ConversionError as exc:
        await dump_error(
            persistence,
            request_body=body,
            response_text=str(exc),
            model=model,
            source_provider=route.source_provider,
            target_provider=route.target_provider,
            provider_name=route.provider_name,
            status_code=400,
            error_phase="conversion",
            upstream_url=str(provider_info.base_url),
            request_log_id=entry_id,
        )
        raise RequestRefused(
            error_response_for_source(route.source_provider, 400, str(exc)), profile
        ) from exc

    profile.update(pipeline.profile)
    # Fields the target required and the request did not name.  The converter
    # records them on its context; the request log carries them on the row, so
    # "the gateway added this" is visible after the fact (#1328).
    injected = pipeline.context.metadata.get("injected")
    if injected:
        profile["injected"] = dict(injected)

    await _fidelity_check_and_dump(
        route, body, target_body, "request", profile, model, persistence, entry_id
    )

    log_original_request(pipeline.ir_request)

    # Per-model system message flattening (gateway config override)
    if route.flatten_system:
        from llm_rosetta.api import flatten_system_content

        target_body = flatten_system_content()(target_body)

    log_converted_request(target_body)

    selection.with_provider_info(provider_info)
    selection.with_ir_request(pipeline.ir_request)
    provider_info = _apply_request_stages(selection)

    return PreparedRequest(
        pipeline=pipeline,
        target_body=target_body,
        provider_info=provider_info,
        model=model,
    )
