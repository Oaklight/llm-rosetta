"""The provider metadata cache and internal-metadata stripping."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


from llm_rosetta.api import strip_internal_metadata


from ..observability.logging import (
    get_logger,
)

logger = get_logger()


@dataclass
class _CacheEntry:
    """A single cached provider_metadata entry with creation timestamp."""

    data: dict[str, Any]
    created: float = field(default_factory=time.monotonic)


class ProviderMetadataStore:
    """Stores provider_metadata across request boundaries with TTL and bounds.

    Args:
        ttl: Time-to-live in seconds for each entry.  Defaults to 30 minutes.
        max_size: Maximum number of entries.  Oldest is evicted on overflow.
    """

    def __init__(self, *, ttl: float = 1800.0, max_size: int = 10_000) -> None:
        self._store: dict[tuple[tuple[str, str], str], _CacheEntry] = {}
        self._ttl = ttl
        self._max_size = max_size

    def _evict_expired(self) -> None:
        now = time.monotonic()
        # Entries are inserted in monotonic time order (an update removes and
        # re-inserts the key with a fresh timestamp), so iteration order ==
        # creation order.  Stop at the first non-expired entry instead of
        # scanning the entire store.
        expired = []
        for k, e in self._store.items():
            if now - e.created > self._ttl:
                expired.append(k)
            else:
                break
        for k in expired:
            del self._store[k]

    def _evict_oldest(self) -> None:
        if len(self._store) >= self._max_size:
            # dict preserves insertion order (Python 3.7+) and entries are
            # never refreshed, so the first key is always the oldest.
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]

    def _remember_call(
        self, call: dict[str, Any], scope: tuple[str, str], *, delta: bool = False
    ) -> None:
        call_id = call.get("tool_call_id")
        metadata = call.get("provider_metadata")
        if not call_id or not isinstance(metadata, dict) or not metadata:
            return
        key = (scope, call_id)
        previous = self._store.pop(key, None)
        if metadata:
            data = dict(previous.data) if previous and delta else {}
            data.update(metadata)
            self._evict_oldest()
            self._store[key] = _CacheEntry(data=data)

    def cache_from_response(
        self, ir_response: dict[str, Any], scope: tuple[str, str] = ("", "")
    ) -> None:
        """Extract and cache provider_metadata from tool calls in an IR response."""
        self._evict_expired()
        for choice in ir_response.get("choices", []):
            msg = choice.get("message", {})
            for part in msg.get("content", []):
                if part.get("type") == "tool_call":
                    self._remember_call(part, scope)

    def cache_from_stream_event(
        self, ir_event: dict[str, Any], scope: tuple[str, str] = ("", "")
    ) -> None:
        """A signature can arrive on the opening event or a later fragment."""
        kind = ir_event.get("type")
        if kind == "tool_call_start" or (
            kind == "tool_call_delta" and ir_event.get("provider_metadata")
        ):
            self._evict_expired()
            self._remember_call(ir_event, scope, delta=kind == "tool_call_delta")

    def inject_into_request(
        self, ir_request: dict[str, Any], scope: tuple[str, str] = ("", "")
    ) -> None:
        """Inject cached provider_metadata into tool call parts in an IR request.

        Clients send the full conversation history on every request, so the
        same tool_call_id may appear in multiple requests.  Entries are kept
        alive (not popped) for subsequent turns.
        """
        self._evict_expired()
        logger.debug(
            "inject: store has %d entries: %s",
            len(self._store),
            list(self._store.keys()),
        )
        for msg in ir_request.get("messages", []):
            for part in msg.get("content", []):
                if part.get("type") == "tool_call":
                    tool_call_id = part.get("tool_call_id")
                    entry = self._store.get((scope, tool_call_id))
                    if entry is not None:
                        part["provider_metadata"] = entry.data
                        continue
                    # Chat history does not name the issuing model. Accept an
                    # explicit signature on a cold cache, but never replay one
                    # we know was issued on another route for this call.
                    google = (part.get("provider_metadata") or {}).get("google") or {}
                    signature = google.get("thought_signature")
                    if signature and any(
                        call_id == tool_call_id
                        and (cached.data.get("google") or {}).get("thought_signature")
                        == signature
                        for (_, call_id), cached in self._store.items()
                    ):
                        google.pop("thought_signature")

    def entry_stamps(self, scope: tuple[str, str], call_ids: list[str]) -> list[Any]:
        """A comparable stamp per call id; it changes when the injection would.

        :meth:`inject_into_request` puts the cached entry on a tool call, or,
        when there is none for this route, drops a signature that another route
        issued for the same call.  A caller that keeps converted output
        compares these stamps to see whether any call would now be written
        differently.  Two equal stamps mean the same injection.

        Args:
            scope: The route scope the entries are keyed by.
            call_ids: Tool-call ids, in the order they appear in the history.

        Returns:
            One stamp per id: ``("entry", created)`` for a live entry of this
            scope, ``("other", signatures)`` when only other routes know the
            call, ``None`` when nothing does.
        """
        self._evict_expired()
        others: dict[str, frozenset[Any]] | None = None
        stamps: list[Any] = []
        for call_id in call_ids:
            entry = self._store.get((scope, call_id))
            if entry is not None:
                stamps.append(("entry", entry.created))
                continue
            if others is None:
                grouped: dict[str, set[Any]] = {}
                for (_, other_id), cached in self._store.items():
                    sig = (cached.data.get("google") or {}).get("thought_signature")
                    if sig:
                        grouped.setdefault(other_id, set()).add(sig)
                others = {k: frozenset(v) for k, v in grouped.items()}
            known = others.get(call_id)
            stamps.append(("other", known) if known else None)
        return stamps

    def clear(self) -> None:
        """Remove all entries."""
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


_default_metadata_store = ProviderMetadataStore()


def metadata_store_or_default(
    metadata_store: ProviderMetadataStore | None,
) -> ProviderMetadataStore:
    """Return *metadata_store*, or the process default when it is ``None``.

    The store defines ``__len__``, so an empty store is falsy; callers must
    test ``is None`` rather than using ``or``.
    """
    return metadata_store if metadata_store is not None else _default_metadata_store


def route_scope(route: Any, model: str) -> tuple[str, str]:
    """Scope cached provider metadata to the provider and upstream model."""
    return (route.provider_name, route.upstream_model or model)


def _strip_internal_metadata(obj: dict | list) -> None:
    """Remove ``_llm_rosetta_provider_metadata`` from an outbound body, in place.

    Thin wrapper over
    :func:`llm_rosetta.converters.base.helpers.strip_internal_metadata`, kept
    as a utility for callers that post-process a body.

    The proxy itself no longer calls it: the converters strip the carrier from
    their ``*_to_provider`` output at the conversion boundary (#941), and the
    extra walk here was a full pass over a production-sized history for
    nothing (#1410).  A body that reaches the transport is wire-ready.
    """
    strip_internal_metadata(obj)
