"""The conversion prefix cache in the request path (#1274 S3).

Off unless ``server.prefix_cache.enabled`` is true.  A long Messages
conversation re-sends its whole history every turn; with the cache on, the
part of the history this session already converted is reused and only the new
tail goes through the one-shot pipeline.  The core module
(``llm_rosetta.pipeline.prefix_cache``) proves the reuse byte for byte; this
module decides *when* it may be used and finishes the pieces of a request that a
tail-only pipeline run cannot supply.

What the gateway adds on top of the core:

* **Scope.**  Messages source, Chat Completions target, no server tool, no MCP,
  no tool-search bridge, a shim whose transforms each act on one message.
  Anything else, or a request with no *declared* session id (#1274 S1; no
  content-derived key), takes the ordinary path.
* **Isolation.**  A cursor belongs to ``(client, provider, session id)``; two
  clients that send the same session string never share one.
* **Context.**  The route's conversion options are folded into the cursor's
  fingerprint, so a changed model, capability, shim option or config misses.
  A config reload builds a new, empty cache.
* **Provider metadata.**  The output embeds the metadata store's thought
  signatures; a prefix is reused only up to the first call whose store entry
  changed (``ProviderMetadataStore.entry_stamps``).
* **Warnings.**  The prefix's conversion losses are stored with it and reported
  again into the request's own sink.
* **Routing and logs.**  The tail-only IR is completed with the head of the
  conversation (system instruction and first messages) for the routing stages
  that fingerprint it; the "original request" summary counts the whole history.
  Full-body logging (``log_bodies``) turns the cache off, so that log still
  shows the whole IR.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

from llm_rosetta.api import (
    ConversionPipeline,
    PrefixCache,
    convert_messages_with_prefix_cache,
    prefix_cache_refusal,
)
from llm_rosetta.contracts.routing import ResolvedRoute

from ..observability.logging import log_bodies_enabled
from .metadata import ProviderMetadataStore, route_scope

logger = logging.getLogger("llm-rosetta-gateway")

#: IR messages the routing stages fingerprint (``extract_prefix_from_ir``).
_HEAD_MESSAGES = 2


@dataclass
class PrefixConverted:
    """What a cached conversion hands back to :func:`prepare_request`."""

    pipeline: ConversionPipeline
    target_body: dict[str, Any]
    #: The IR the routing stages read: the tail's IR with the head restored.
    selection_ir: dict[str, Any]
    #: The IR the "original request" log summarises (whole-history count).
    log_ir: dict[str, Any]
    #: Wall time of the whole cached conversion (every segment), for the profile.
    conversion_ms: float = 0.0


def _session_name(
    client: str | None, route: ResolvedRoute, model: str, session_key: str
) -> str:
    """The cursor's key: one per client, provider, model and declared session."""
    return "\x00".join((client or "", route.provider_name, model, session_key))


def _route_options(route: ResolvedRoute, model: str) -> bytes:
    """Everything about the route that changes what a conversion writes."""
    return repr(
        (
            route.provider_name,
            route.shim_name,
            route.source_provider,
            route.target_provider,
            model,
            route.model_capabilities,
            route.reasoning_override,
            route.supports_custom_tools,
            route.allow_permission_widening,
            route.max_tool_description_length,
            route.hoist_system_messages,
        )
    ).encode()


def _convert(
    cache: PrefixCache,
    route: ResolvedRoute,
    body: dict[str, Any],
    model: str,
    session_key: str,
    client: str | None,
    metadata_store: ProviderMetadataStore,
    scope: tuple[str, str],
    run: Callable[[dict[str, Any]], dict[str, Any]],
    record: Callable[[], tuple[tuple[Any, ...], Any]],
    info: dict[str, Any],
) -> dict[str, Any]:
    return convert_messages_with_prefix_cache(
        body,
        _session_name(client, route, model, session_key),
        run,
        extra=_route_options(route, model),
        cache=cache,
        info=info,
        resolver=lambda ids: metadata_store.entry_stamps(scope, ids),
        record=record,
    )


def convert_with_prefix_cache(
    *,
    cache: PrefixCache | None,
    route: ResolvedRoute,
    body: dict[str, Any],
    model: str,
    session_key: str | None,
    client: str | None,
    tool_search_bridge: Any,
    metadata_store: ProviderMetadataStore,
    new_pipeline: Callable[[bool], ConversionPipeline],
    quiet: bool,
) -> PrefixConverted | None:
    """Convert *body* through the cache, or ``None`` to take the ordinary path.

    Args:
        cache: The config's store (``None``: the setting is off).
        route: The resolved route.
        body: The Messages request body.
        model: The model the client named.
        session_key: The declared session id; ``None`` refuses the cache.
        client: The authenticated client's key hash, when there is one.
        tool_search_bridge: The request's bridge, if any (refuses the cache).
        metadata_store: The provider metadata store the conversion reads.
        new_pipeline: Builds one fresh pipeline per conversion run.
        quiet: Whether losses are logged (a look that only reads state is quiet).

    Returns:
        The finished conversion, or ``None`` when the request is out of scope.
    """
    if cache is None or session_key is None or log_bodies_enabled():
        return None
    if tool_search_bridge is not None:
        cache.stats["refused"] += 1
        return None
    reason = prefix_cache_refusal(
        body,
        source=route.source_provider,
        target=route.target_provider,
        shim=route.shim_name,
    )
    if reason is not None:
        cache.stats["refused"] += 1
        return None

    scope = route_scope(route, model)
    last: list[ConversionPipeline] = []

    def run(part: dict[str, Any]) -> dict[str, Any]:
        # Quiet: the losses are logged once, below, in conversation order.
        pipeline = new_pipeline(False)
        ir = pipeline.read_request(
            part,
            on_ir_ready=lambda i: metadata_store.inject_into_request(i, scope),
        )
        out = pipeline.write_request(ir)
        last.append(pipeline)
        return out

    def record() -> tuple[tuple[Any, ...], Any]:
        pipeline = last[-1]
        ir = pipeline.ir_request
        head = {
            "system_instruction": ir.get("system_instruction"),
            "messages": list((ir.get("messages") or [])[:_HEAD_MESSAGES]),
        }
        return tuple(pipeline.warnings), head

    info: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        target_body = _convert(
            cache,
            route,
            body,
            model,
            session_key,
            client,
            metadata_store,
            scope,
            run,
            record,
            info,
        )
    except Exception:  # noqa: BLE001 - the ordinary path reports a real failure
        # A request must never fail because of the cache: convert it in full
        # (a genuine conversion error is raised again there, as it always was).
        cache.stats["error"] += 1
        logger.warning(
            "prefix cache: falling back to the full conversion", exc_info=True
        )
        return None
    pipeline = last[-1]
    # The prefix's losses come first, then the tail's, and each is logged once.
    sink = pipeline.warnings
    own = list(sink)
    sink.clear()
    sink.extend(info["replay"])
    sink.extend(own)
    if not quiet:
        sink.start_logging()
    tail_ir = pipeline.ir_request
    covered = info["covered"]
    selection_ir = tail_ir
    log_ir = tail_ir
    if covered:
        head = info["head"]
        if head is not None:
            selection_ir = {
                **tail_ir,
                "system_instruction": head["system_instruction"],
                "messages": head["messages"] + list(tail_ir.get("messages") or []),
            }
        total = covered + len(tail_ir.get("messages") or [])
        log_ir = {**tail_ir, "messages": [None] * total}
    elapsed = (time.perf_counter() - started) * 1000
    return PrefixConverted(
        pipeline, target_body, selection_ir, log_ir, round(elapsed, 2)
    )
