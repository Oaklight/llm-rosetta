"""``server.prefix_cache``: the conversion prefix cache setting (#1274 S3).

Off unless enabled.  The cache itself lives in ``llm_rosetta``; the request path
that uses it is ``proxy/prefix_conversion.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm_rosetta.api import PrefixCache

#: ``server.prefix_cache`` defaults (the setting is off unless enabled).
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_IDLE_TTL_S = 1800.0


@dataclass(frozen=True)
class PrefixCacheSettings:
    """``server.prefix_cache``: whether the cache runs, and how much it may hold."""

    enabled: bool = False
    max_bytes: int = DEFAULT_MAX_BYTES
    idle_ttl_s: float = DEFAULT_IDLE_TTL_S


def parse_prefix_cache_settings(value: Any) -> PrefixCacheSettings:
    """Read ``server.prefix_cache`` (an object, or a bare boolean).

    Raises:
        ValueError: A key has the wrong type or a non-positive limit.
    """
    if value is None:
        return PrefixCacheSettings()
    if isinstance(value, bool):
        return PrefixCacheSettings(enabled=value)
    if not isinstance(value, dict):
        raise ValueError("config: server.prefix_cache must be an object or a boolean")
    unknown = set(value) - {"enabled", "max_bytes", "idle_ttl"}
    if unknown:
        raise ValueError(
            f"config: server.prefix_cache has unknown keys {sorted(unknown)}"
        )
    enabled = value.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("config: server.prefix_cache.enabled must be true or false")
    max_bytes = value.get("max_bytes", DEFAULT_MAX_BYTES)
    ttl = value.get("idle_ttl", DEFAULT_IDLE_TTL_S)
    for name, item in (("max_bytes", max_bytes), ("idle_ttl", ttl)):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or item <= 0:
            raise ValueError(
                f"config: server.prefix_cache.{name} must be a positive number"
            )
    return PrefixCacheSettings(enabled, int(max_bytes), float(ttl))


def build_prefix_cache(settings: PrefixCacheSettings) -> PrefixCache | None:
    """The store a config serves with, or ``None`` when the setting is off."""
    if not settings.enabled:
        return None
    return PrefixCache(settings.max_bytes, settings.idle_ttl_s)
