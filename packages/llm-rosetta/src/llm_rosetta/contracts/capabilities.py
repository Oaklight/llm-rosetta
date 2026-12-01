"""Resolving a model's capabilities in one place.

Before this module, three call sites each read "no capabilities declared"
their own way: the pipeline's enforcement passes treat ``None`` as
"unknown, so allow everything" (``pipeline/enforcement.py``), the gateway's
routing treats an entry's ``capabilities is None`` as "eligible for
anything" (``llm_rosetta_gateway/routing/eligibility.py``), and the
library's own entry point never resolves anything at all (``convert()``
passes no capabilities, so the pipeline sees the same ``None``).  #990 and
#1862 settled that an undeclared or unknown capability is the same as no
capability; this is the one function that applies that rule, so a caller
cannot reintroduce the three-way disagreement by resolving it inline again.

This PR only adds the type and the function; nothing calls it yet, so there
is no behavior change.  The call sites above migrate to it one at a time —
see issue #1908.
"""

from __future__ import annotations

from collections.abc import Iterable

from llm_rosetta.contracts.shim import ProviderShim
from llm_rosetta.ir.model import ResolvedCapabilities

__all__ = ["resolve_capabilities"]


def resolve_capabilities(
    *,
    declared: Iterable[str] | None = None,
    shim: ProviderShim | None = None,
) -> ResolvedCapabilities:
    """Resolve what a model can do, from an explicit list and/or a shim.

    An explicit *declared* list wins outright, empty included — a caller
    that knows a model has no capabilities says so with ``[]``, not by
    omitting the argument.  With no *declared* list, *shim* fills in:
    :attr:`ProviderShim.default_capabilities` when a shim is given, nothing
    otherwise.  There is no state for "unknown": every path through this
    function returns a :class:`ResolvedCapabilities`, and the default is
    empty, per the settled #990/#1862 rule.

    Args:
        declared: An explicit capability list for this model, when the
            caller has one (e.g. the gateway's per-model config entry).
            ``None`` means the caller has none to give, not "unknown".
        shim: The target's :class:`ProviderShim`, whose
            ``default_capabilities`` apply when *declared* is ``None``.

    Returns:
        The resolved capabilities.  Never carries ``None``.
    """
    if declared is not None:
        return ResolvedCapabilities(frozenset(declared))
    if shim is not None:
        return ResolvedCapabilities(frozenset(shim.default_capabilities))
    return ResolvedCapabilities()
