"""The capabilities a model has, fully resolved — never ``None``.

An undeclared or unknown capability is the same as no capability; there is
no third "unknown" state (#990, #1862, decision record 7271795156).  This
type carries that rule in its shape: there is nothing for "nobody resolved
this yet" to leak through as — only the empty set, meaning no capabilities.

Lives in ``ir.model`` (not ``contracts``) so ``ir.passes`` can read it
without depending on the shim/contract layer, the same reason
``ConversionContext`` lives in ``ir.context`` rather than
``converters.base``.  The resolver that builds one from a shim's declared
defaults and a request's explicit override lives in
``contracts.capabilities``, because it needs :class:`ProviderShim`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ResolvedCapabilities:
    """An immutable set of capability names (``"vision"``, ``"reasoning"``, ...).

    Attributes:
        items: The resolved capability names.  Empty, never ``None``.
    """

    items: frozenset[str] = frozenset()

    def __contains__(self, name: object) -> bool:
        return name in self.items

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return bool(self.items)

    def has_all(self, required: Iterable[str]) -> bool:
        """Whether every capability in *required* is present.

        Args:
            required: Capability names the caller needs all of.

        Returns:
            ``True`` when *required* is empty or every name in it is in
            :attr:`items`.
        """
        return frozenset(required) <= self.items
