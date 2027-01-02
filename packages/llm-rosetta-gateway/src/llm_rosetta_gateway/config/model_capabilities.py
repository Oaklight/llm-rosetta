"""Capabilities measured from an upstream vendor's own models listing.

The gateway resolves a model's capabilities from, highest priority first:

1. the model entry's explicit ``capabilities:`` (or the shim's
   ``default_capabilities``, which the config parser records as declared);
2. the vendor's own models listing, when it publishes input modalities
   (DeepSeek, Volcengine, Anthropic, a Rosetta gateway) — read once per
   provider and cached here;
3. the wire format's baseline (``resolve_capabilities``).

A listing measurement covers the input modality only, so it adjusts the
``vision`` capability on top of tier 3 and leaves the other capabilities
(tools, reasoning) as the shim or format stated them.  A vendor that publishes
no modality yields no reading, and the model falls through to tier 3.
"""

from __future__ import annotations

import fnmatch
import time
from collections.abc import Iterable, Mapping

from ..transport.resolver import provider_lane_key
from ..transport.url import origin_of

__all__ = [
    "DEFAULT_TTL_SECONDS",
    "MODEL_FAMILY_CAPABILITIES",
    "VENDOR_CAPABILITY_DEFAULTS",
    "apply_measured",
    "cache_key",
    "cached_reading",
    "lookup",
    "record",
    "reset_cache",
    "vendor_capabilities",
]

#: Vendor spellings a provider, shim or provider type may carry, folded onto
#: one vendor key.
_VENDOR_ALIASES: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "google": "google",
    "gemini": "google",
    "xai": "xai",
    "grok": "xai",
    "deepseek": "deepseek",
    "minimax": "minimax",
    "cohere": "cohere",
}

#: What the vendor's current chat line-up is assumed capable of, when no
#: explicit ``capabilities:``, no vendor listing measurement and no shim
#: ``default_capabilities`` says otherwise (reviewed 2027-01-02):
#:
#: * OpenAI, Anthropic, Google and xAI (grok) ship multimodal chat models
#:   that call tools and reason — all four capabilities;
#: * MiniMax is multimodal from M3 onward (MiniMax-M3, 2026-06-01, was its
#:   first multimodal M-series model), so the vendor default is all four with
#:   the text-only M1/M2 families listed as exceptions;
#: * DeepSeek is text-first per model: ``deepseek-flash`` (V4.1-Flash, and
#:   the V4-Flash-Vision-Exp line before it) accepts images, while
#:   ``deepseek-v4-pro`` is text-only — the vendor default omits vision and
#:   the vision families are listed below;
#: * Cohere is text-first: tool calling and reasoning are standard, image
#:   input is not.
VENDOR_CAPABILITY_DEFAULTS: dict[str, tuple[str, ...]] = {
    "openai": ("text", "vision", "tools", "reasoning"),
    "anthropic": ("text", "vision", "tools", "reasoning"),
    "google": ("text", "vision", "tools", "reasoning"),
    "xai": ("text", "vision", "tools", "reasoning"),
    "minimax": ("text", "vision", "tools", "reasoning"),
    "deepseek": ("text", "tools", "reasoning"),
    "cohere": ("text", "tools", "reasoning"),
}

#: Model families that depart from their vendor's default.  Patterns match
#: the upstream model id (``fnmatch``), first match wins; a model not matched
#: takes its vendor default.  Only families whose capability differs from the
#: current line-up belong here.
MODEL_FAMILY_CAPABILITIES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "openai": (
        ("text-*", ("text",)),
        ("gpt-3.5*", ("text", "tools")),
        ("o1-mini*", ("text", "tools", "reasoning")),
        ("o1-preview*", ("text", "tools", "reasoning")),
    ),
    "anthropic": (
        ("claude-1*", ("text",)),
        ("claude-2*", ("text",)),
        ("claude-instant*", ("text",)),
    ),
    "minimax": (
        ("minimax-m1*", ("text", "tools", "reasoning")),
        ("minimax-m2*", ("text", "tools", "reasoning")),
        ("abab*", ("text", "tools")),
    ),
    "deepseek": (
        ("deepseek-flash*", ("text", "vision", "tools", "reasoning")),
        ("deepseek-*-vision*", ("text", "vision", "tools", "reasoning")),
    ),
    "xai": (
        ("grok-1*", ("text", "tools")),
        ("grok-2", ("text", "tools")),
        ("grok-2-1212", ("text", "tools")),
        ("grok-beta", ("text", "tools")),
    ),
    "cohere": (("aya-vision*", ("text", "vision", "tools", "reasoning")),),
}

#: How long a provider's models listing is trusted, the same window the
#: advertised token limits use (``app.models_limits``).
DEFAULT_TTL_SECONDS = 300.0

#: Provider (config name, lane scope) → (expiry on the monotonic clock, reading).
#: Process-wide: the listing is a fact about the upstream, not about a
#: request.  A successful listing that measured nothing is stored as ``{}`` so
#: the next caller does not ask again; a failed read is never stored.
_cache: dict[tuple[str, str], tuple[float, dict[str, frozenset[str]]]] = {}


def reset_cache() -> None:
    """Forget every cached reading (tests, and a configuration reload)."""
    _cache.clear()


def cache_key(provider_name: str, info: object) -> tuple[str, str]:
    """The cache key of one provider lane: its name and origin (or lane)."""
    lane = provider_lane_key(info)
    base_url = getattr(info, "base_url", "") or ""
    scope = origin_of(base_url) if lane == "http" else str(lane)
    return (provider_name, scope)


def record(
    provider_name: str,
    info: object,
    reading: Mapping[str, frozenset[str]] | None,
) -> None:
    """Store one provider's listing reading (*None* means the read failed)."""
    if reading is None:
        return
    _cache[cache_key(provider_name, info)] = (
        time.monotonic() + DEFAULT_TTL_SECONDS,
        dict(reading),
    )


def cached_reading(
    provider_name: str, info: object
) -> dict[str, frozenset[str]] | None:
    """The fresh reading for *provider_name*, or ``None`` when stale/absent."""
    hit = _cache.get(cache_key(provider_name, info))
    if hit is None or hit[0] <= time.monotonic():
        return None
    return hit[1]


def lookup(provider_name: str, info: object, model_id: str) -> frozenset[str] | None:
    """The measured capabilities of one upstream model, or ``None``."""
    reading = cached_reading(provider_name, info)
    if reading is None:
        return None
    return reading.get(model_id)


def _vendor_key(
    shim_name: str | None,
    provider_type: str | None,
    provider_name: str | None,
) -> str | None:
    """The vendor a provider belongs to, or ``None`` when unknown.

    A vendor shim is named ``<vendor>--<format>``; a bare base format names
    no vendor.  The provider type and then the operator's provider name are
    tried as exact vendor spellings as a fallback.
    """
    for candidate in (shim_name, provider_type, provider_name):
        if not isinstance(candidate, str) or not candidate:
            continue
        prefix = candidate.split("--", 1)[0].strip().lower()
        vendor = _VENDOR_ALIASES.get(prefix)
        if vendor is not None:
            return vendor
    return None


def vendor_capabilities(
    *,
    shim_name: str | None,
    provider_type: str | None,
    provider_name: str | None,
    model: str,
) -> tuple[str, ...] | None:
    """The built-in capabilities for *model* of the provider's vendor.

    Args:
        shim_name: The provider's shim name (``<vendor>--<format>``), if any.
        provider_type: The provider's wire format name, if any.
        provider_name: The operator's provider key, if any.
        model: The upstream model id (or the configured name when it has no
            separate upstream id).

    Returns:
        The capability names for a known vendor/family, or ``None`` when the
        vendor is unknown and the format baseline applies.
    """
    vendor = _vendor_key(shim_name, provider_type, provider_name)
    if vendor is None:
        return None
    for pattern, capabilities in MODEL_FAMILY_CAPABILITIES.get(vendor, ()):
        if fnmatch.fnmatchcase(model.lower(), pattern):
            return capabilities
    return VENDOR_CAPABILITY_DEFAULTS.get(vendor)


def apply_measured(base: Iterable[str], measured: frozenset[str]) -> list[str]:
    """*base* capabilities with ``vision`` set from a listing measurement.

    The measured set says whether the vendor's listing reported an image
    input; every other capability stays as the shim or format resolved it.
    The list keeps a stable order: ``text`` first, then ``vision`` when
    present, then the rest in *base*'s order.

    Args:
        base: Capabilities resolved from the shim or the format baseline.
        measured: The capabilities the vendor listing reported for the model.

    Returns:
        The adjusted capability list.
    """
    ordered = [cap for cap in base if cap != "vision"]
    if "vision" in measured:
        if "text" in ordered:
            ordered.insert(ordered.index("text") + 1, "vision")
        else:
            ordered.insert(0, "vision")
    return ordered
