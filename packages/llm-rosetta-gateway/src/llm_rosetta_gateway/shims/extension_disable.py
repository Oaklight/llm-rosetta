"""Switch an installed extension off without removing it (#1923).

Core discovers and loads an extension from a folder or an entry point, so a
gateway cannot stop the import.  It can keep the extension out of every table
a request reads: the shim registry here, and the transport table through
``app.extension_state``.  The disabled set is the config declaration
``extensions.disabled``, so it survives a restart with the document.

``shims.disabled`` stays as it is; the two compose.  A shim is off when its
name is in ``shims.disabled`` or its extension's id is in
``extensions.disabled``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

logger = logging.getLogger("llm-rosetta-gateway")

#: The extension ids the config in force switches off.
_DISABLED: frozenset[str] = frozenset()


def apply_disabled_extensions(ids: Iterable[str]) -> list[str]:
    """Make *ids* the disabled set and drop the shims they registered.

    Only the shim registry is touched here: this layer may not import the
    transport table.  ``app.extension_state.apply_extension_disable`` runs
    both steps and is what every caller uses.

    Enabling needs the loader to run again: a reload with ``force_shims=True``
    re-registers the extension's shims before this function runs with the id
    removed.  Calling this alone never registers anything.

    Args:
        ids: The extension ids to keep out of the shim registry.

    Returns:
        The shim names that were dropped.
    """
    global _DISABLED
    _DISABLED = frozenset(ids)

    from llm_rosetta.api import get_shim, list_extensions, unregister_shim

    dropped: list[str] = []
    for item in list_extensions():
        if item.id not in _DISABLED or not item.shims:
            continue
        for name in item.shims:
            if get_shim(name) is None:
                continue
            unregister_shim(name)
            dropped.append(name)
    if dropped:
        logger.info(
            "Extension disable: dropped %d shim(s) for %s",
            len(dropped),
            ", ".join(sorted(_DISABLED)),
        )
    return dropped
