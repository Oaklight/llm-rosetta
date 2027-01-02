"""What the model listings advertise for a model, over the measured source.

Mirrors :mod:`~.models_limits`: a provider's models listing is read once
through the serving transport, cached process-wide in
:mod:`~llm_rosetta_gateway.config.model_capabilities` for five minutes, and
read synchronously by the route resolver.  A vendor that publishes no input
modality yields no reading, so the model keeps the shim/format fallback.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..config.model_capabilities import (
    cache_key,
    cached_reading,
    record,
)
from ..config.model_limits import lane_upstream
from ..observability.logging import get_logger
from ..transport import (
    MissingLaneTransport,
    TransportResolver,
)
from ..transport.http.model_capabilities import (
    fetch_model_capabilities,
    normalize_capabilities,
)

logger = get_logger()

#: Cache key → lock; two callers that miss at once share one request.
_locks: dict[tuple[str, str], asyncio.Lock] = {}


async def _transport_capabilities(
    resolver: TransportResolver, info: Any, path: str
) -> dict[str, frozenset[str]] | None:
    """One provider's listing through the transport that serves its lane."""
    try:
        transport = resolver.for_provider(info)
    except (MissingLaneTransport, RuntimeError):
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
    return normalize_capabilities(response.body)


async def _provider_capabilities(
    config: Any, provider_name: str, resolver: TransportResolver | None = None
) -> dict[str, frozenset[str]] | None:
    """One provider's listing reading, from the cache or the vendor."""
    info = config.providers.get(provider_name)
    path = config.provider_models_paths.get(provider_name)
    if info is None or not path:
        return None
    reading = cached_reading(provider_name, info)
    if reading is not None:
        return reading
    lock = _locks.setdefault(cache_key(provider_name, info), asyncio.Lock())
    async with lock:
        reading = cached_reading(provider_name, info)
        if reading is not None:
            return reading
        if resolver is not None:
            reading = await _transport_capabilities(resolver, info, path)
        else:
            reading = await fetch_model_capabilities(info, path)
        record(provider_name, info, reading)
        return reading


async def advertised_capabilities(
    config: Any,
    names: list[str],
    resolver: TransportResolver | None = None,
) -> dict[str, frozenset[str]]:
    """The measured capabilities the listing uses for *names*.

    Only a model whose first lane's vendor listing published an input
    modality appears in the result.

    Args:
        config: The served gateway configuration.
        names: The model names the listing will show.
        resolver: The app's lane resolver, or ``None`` for the HTTP-only
            fallback.

    Returns:
        Model name → measured capabilities.
    """
    readings: dict[str, dict[str, frozenset[str]] | None] = {}
    measured: dict[str, frozenset[str]] = {}
    for name in names:
        route = config.models.get(name)
        if route is None or not route.providers:
            continue
        lane = route.providers[0]
        provider = lane.name
        if provider not in readings:
            readings[provider] = await _provider_capabilities(
                config, provider, resolver
            )
        reading = readings[provider]
        if not reading:
            continue
        upstream = lane_upstream(lane, config.model_upstream_names.get(name) or name)
        found = reading.get(upstream)
        if found is not None:
            measured[name] = found
    return measured


async def prefetch_capabilities(
    config: Any, resolver: TransportResolver | None = None
) -> None:
    """Read every routed provider's listing once, in the background.

    A vendor listing is a fact routing and enforcement can use before a
    client happens to request ``/models``.  Failures are left uncached, so
    the next listing call or a later reload tries again.
    """
    providers: dict[str, None] = {}
    for route in getattr(config, "models", {}).values():
        if route.providers:
            providers.setdefault(route.providers[0].name, None)
    for provider in providers:
        try:
            await _provider_capabilities(config, provider, resolver)
        except Exception as exc:  # noqa: BLE001 - prefetch must not crash
            logger.debug("capability prefetch for %s failed: %s", provider, exc)


__all__ = [
    "advertised_capabilities",
    "prefetch_capabilities",
]
