"""Apply the extension switches to every table a request reads (#1923).

``extensions.disabled`` is one config record with two effects: the extension's
shims leave the shim registry and its transports leave the transport table.
The shim layer may not import the transport layer, so the combined step lives
in the app layer, above both, and every caller (the app factory, the CLI and
the admin's config reload) uses it.
"""

from __future__ import annotations

from collections.abc import Iterable


def apply_extension_disable(ids: Iterable[str]) -> list[str]:
    """Make *ids* the disabled set and drop what they registered.

    Args:
        ids: The extension ids the config in force switches off.

    Returns:
        The shim names that were dropped from the registry.
    """
    from ..shims.extension_disable import apply_disabled_extensions
    from ..transport.registry import set_disabled_extensions

    disabled = frozenset(ids)
    dropped = apply_disabled_extensions(disabled)
    set_disabled_extensions(disabled)
    return dropped
