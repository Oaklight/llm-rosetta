"""What the model listings advertise, over the three sources of a limit.

A model's context window and output cap come from, in order:

1. the config — the model entry's own key, or ``model_defaults``;
2. the vendor's own models listing, read once per provider and cached;
3. the shim's ``model_limits`` table, for a vendor that publishes nothing.

A model served by several providers takes the smallest value over its lanes
and is left out when any lane has none, so a listing never promises a limit
one lane cannot honour (#1890).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from typing import Any

from ..config.model_limits import (
    LIMIT_FIELDS,
    lane_upstream,
    resolve_advertised,
)
from ..observability.logging import get_logger
from ..transport import (
    MissingLaneTransport,
    TransportResolver,
    provider_lane_key,
)
from ..transport.http.model_limits import (
    fetch_model_limits,
    normalize_limits,
)
from ..transport.url import origin_of

logger = get_logger()

#: How long a provider's models listing is trusted.  A model catalogue changes
#: rarely, and a listing endpoint is on the path of every client start-up.
DEFAULT_TTL_SECONDS = 300.0

#: Provider (config name, origin) → (expiry on the monotonic clock, limits).
#: Process-wide: the catalogue is a fact about the upstream, not about a
#: request.  A failed read is never stored, so the next call asks again.
_cache: dict[tuple[str, str], tuple[float, dict[str, dict[str, int]]]] = {}
_locks: dict[tuple[str, str], asyncio.Lock] = {}


def reset_cache() -> None:
    """Forget every cached listing (tests, and a configuration reload)."""
    _cache.clear()
    _locks.clear()


async def _cached(
    key: tuple[str, str],
    fetch: Callable[[], Coroutine[Any, Any, dict[str, dict[str, int]] | None]],
) -> dict[str, dict[str, int]] | None:
    """*fetch*'s value, from the cache while it is fresh.

    Two callers that miss at once share one request: the second waits on the
    first's lock and then reads what it stored.
    """
    now = time.monotonic()
    hit = _cache.get(key)
    if hit is not None and hit[0] > now:
        return hit[1]
    lock = _locks.setdefault(key, asyncio.Lock())
    async with lock:
        hit = _cache.get(key)
        if hit is not None and hit[0] > time.monotonic():
            return hit[1]
        value = await fetch()
        if value is not None:
            _cache[key] = (time.monotonic() + DEFAULT_TTL_SECONDS, value)
        return value


async def _transport_limits(
    resolver: TransportResolver, info: Any, path: str
) -> dict[str, dict[str, int]] | None:
    """One provider's listing through the transport that serves its lane.

    A lane without the optional model-listing capability declares no limits;
    that is not an error, because the config and the shim may still carry
    them.
    """
    try:
        transport = resolver.for_provider(info)
    except MissingLaneTransport:
        return None
    list_models = getattr(transport, "list_models", None)
    if not callable(list_models):
        return None
    try:
        response = await list_models(info, path, timeout=10.0)
    except Exception as exc:  # noqa: BLE001 - a missing listing is "no data"
        logger.debug("models listing for %s failed: %s", info.name, exc)
        return None
    if response.status_code >= 400 or response.body is None:
        return None
    return normalize_limits(response.body) or None


async def _provider_limits(
    config: Any, provider_name: str, resolver: TransportResolver | None = None
) -> dict[str, dict[str, int]] | None:
    """One provider's models listing, as limits by upstream model id."""
    info = config.providers.get(provider_name)
    path = config.provider_models_paths.get(provider_name)
    if info is None or not path:
        return None
    if resolver is not None:
        lane = provider_lane_key(info)
        # HTTP keeps the origin in the key, as the HTTP-only path always did:
        # a base-URL change invalidates the entry even within the cache TTL.
        scope = origin_of(info.base_url) if lane == "http" else str(lane)
        key = (info.config_name, scope)
        return await _cached(key, lambda: _transport_limits(resolver, info, path))
    key = (info.config_name, origin_of(info.base_url))
    return await _cached(key, lambda: fetch_model_limits(info, path))


def _shim_limits(config: Any, provider_name: str) -> dict[str, Any] | None:
    """The ``model_limits`` table the provider's shim declares, if any."""
    from llm_rosetta.api import get_shim

    shim_name = config.provider_shim_names.get(provider_name)
    shim = get_shim(shim_name) if shim_name else None
    return getattr(shim, "model_limits", None)


def _needs_reading(
    config: Any, names: list[str], field_maps: dict[str, dict[str, int]]
):
    """The providers whose listing must be read for *names*."""
    needed: dict[str, None] = {}
    for name in names:
        route = config.models.get(name)
        if route is None:
            continue
        if all(name in field_maps[field] for field in LIMIT_FIELDS):
            continue
        for lane in route.providers:
            needed.setdefault(lane.name, None)
    return list(needed)


async def advertised_limits(
    config: Any,
    names: list[str],
    resolver: TransportResolver | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """The limits the listing advertises for *names*.

    Args:
        config: The served gateway configuration.
        names: The model names the listing will show.
        resolver: The app's lane resolver.  When present, each provider's
            listing is read through its own transport, so a non-HTTP lane can
            supply limits too.  ``None`` keeps the HTTP-only fallback for
            callers that have no app.

    Returns:
        ``(context_windows, max_output_tokens)``; a model absent from a map
        advertises no limit of that kind.
    """
    explicit = {
        "context_window": config.model_context_windows,
        "max_output_tokens": config.model_max_output_tokens,
    }
    providers = _needs_reading(config, names, explicit)
    if providers:
        readings = await asyncio.gather(
            *(_provider_limits(config, provider, resolver) for provider in providers)
        )
    else:
        readings = []
    upstream = {
        provider: limits
        for provider, limits in zip(providers, readings)
        if limits is not None
    }
    shim_limits = {provider: _shim_limits(config, provider) for provider in providers}
    resolved = resolve_advertised(
        config.models,
        explicit,
        config.model_upstream_names,
        upstream,
        shim_limits,
    )
    return resolved["context_window"], resolved["max_output_tokens"]


def lanes_of(route: Any) -> list[str]:
    """The provider names one model's lanes name."""
    return [lane.name for lane in route.providers]


__all__ = ["advertised_limits", "reset_cache", "lanes_of", "lane_upstream"]
