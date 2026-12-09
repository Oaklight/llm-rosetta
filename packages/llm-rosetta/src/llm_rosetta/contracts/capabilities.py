"""Resolving a model's capabilities in one place.

Before this module, three call sites each read "no capabilities declared"
their own way: the pipeline's enforcement passes treat ``None`` as
"unknown, so allow everything" (``pipeline/enforcement.py``), the gateway's
routing treats an entry's ``capabilities is None`` as "eligible for
anything" (``llm_rosetta_gateway/routing/eligibility.py``), and the
library's own entry point never resolves anything at all (``convert()``
passes no capabilities, so the pipeline sees the same ``None``).  #990 and
#1862 settled that an undeclared or unknown capability is the same as no
capability *for a specific model* — but a library caller that named no
model at all has nothing to be "undeclared" about, so it falls back to
what the wire *format* itself can express
(:data:`LLM_FORMAT_BASELINE_CAPABILITIES`), never to zero.  See #1908.
"""

from __future__ import annotations

from collections.abc import Iterable

from llm_rosetta.contracts.shim import ProviderShim
from llm_rosetta.ir.model import ResolvedCapabilities

__all__ = ["resolve_capabilities"]

#: What a chat wire *format* can express, independent of any model or shim.
#: Measured against each converter's own content/message ops, not guessed:
#: every format listed here renders an image part, a reasoning part and a
#: tool call/definition in its own dialect
#: (``converters/llm/<format>/content_ops.py`` and ``message_ops.py``).
#: This is the default a library caller with no specific model gets — "the
#: format itself can carry this field" — never a model-level claim;
#: :func:`resolve_capabilities` falls back to it only when neither an
#: explicit list nor a shim's own ``default_capabilities`` says otherwise.
#:
#: Lives here, not in ``formats.catalog``: ``formats/__init__.py`` imports
#: ``contracts.usage.semantics`` to register the catalog's usage shapes, so the
#: reverse import would close a cycle.  ``acp`` is deliberately absent — a
#: frozen, upstream-only lane this epic does not extend — and a missing key
#: reads as "no baseline", same as always.  The literal is pinned by
#: ``tests/test_capability_baseline.py``: every set is checked against the
#: methods of the converter it names, and the key set against the catalog's
#: serveable chat formats, so neither can drift unnoticed.
LLM_FORMAT_BASELINE_CAPABILITIES: dict[str, frozenset[str]] = {
    "chat_completions": frozenset({"text", "vision", "tools", "reasoning"}),
    "messages": frozenset({"text", "vision", "tools", "reasoning"}),
    "open_responses": frozenset({"text", "vision", "tools", "reasoning"}),
    "google_generate": frozenset({"text", "vision", "tools", "reasoning"}),
    "google_interactions": frozenset({"text", "vision", "tools", "reasoning"}),
}


def resolve_capabilities(
    *,
    declared: Iterable[str] | None = None,
    shim: ProviderShim | None = None,
    format: str | None = None,
) -> ResolvedCapabilities:
    """Resolve what a model can do, from an explicit list, a shim, or a format.

    Priority, highest first:

    1. *declared* — an explicit capability list, empty included.  A caller
       that knows a model has no capabilities says so with ``[]``, not by
       omitting the argument; this is the only way to get an empty result.
    2. *shim*'s own :attr:`ProviderShim.default_capabilities`, when it
       declared one.  A shim that exists but left the field at its default
       (every built-in shim, measured 2026-12-01: 0/30) is "said nothing",
       not "said zero" — it falls through to the next step rather than
       resolving to empty.
    3. *format*'s baseline (:data:`LLM_FORMAT_BASELINE_CAPABILITIES`) —
       what the wire format itself can carry, when neither of the above
       named a model-specific answer.  A library caller that gave no model
       at all is not "unknown about a model" (#990/#1862's rule), it simply
       named no model, so nothing the format can already express is
       stripped by default.
    4. Empty, when none of the above apply.

    Args:
        declared: An explicit capability list for this model, when the
            caller has one (e.g. the gateway's per-model config entry).
            ``None`` means the caller has none to give, not "unknown".
        shim: The target's :class:`ProviderShim`, whose
            ``default_capabilities`` apply when it declared one.
        format: The target's wire format, for the baseline fallback.
            ``None`` skips it.

    Returns:
        The resolved capabilities.  Never carries ``None``.
    """
    if declared is not None:
        return ResolvedCapabilities(frozenset(declared))
    if shim is not None and shim.default_capabilities:
        return ResolvedCapabilities(frozenset(shim.default_capabilities))
    if format is not None and format in LLM_FORMAT_BASELINE_CAPABILITIES:
        return ResolvedCapabilities(LLM_FORMAT_BASELINE_CAPABILITIES[format])
    return ResolvedCapabilities()
