"""Admission rules for exposing the gateway listener.

An exposed listener reaches the admin panel as well as the API, so exposure is
refused unless the admin password is strong and the API requires
authentication.  The same rules guard startup and every admin-panel action.
"""

from __future__ import annotations

from typing import Any

#: Minimum length of the admin password required to enable exposure.
MIN_PASSWORD_LENGTH = 12


def password_strength_error(password: Any) -> str | None:
    """Return why *password* is not strong enough, or ``None`` when it is.

    A strong password is at least :data:`MIN_PASSWORD_LENGTH` characters and
    contains a lowercase letter, an uppercase letter, a digit and a symbol
    (any non-alphanumeric character).

    Args:
        password: The configured admin password.

    Returns:
        One sentence naming the missing property, or ``None``.
    """
    if not isinstance(password, str) or not password:
        return (
            "connectivity exposure requires server.admin_password to be set with "
            f"a strong password (at least {MIN_PASSWORD_LENGTH} characters, with "
            "uppercase, lowercase, digit and symbol)"
        )
    missing: list[str] = []
    if len(password) < MIN_PASSWORD_LENGTH:
        missing.append(f"at least {MIN_PASSWORD_LENGTH} characters")
    if not any(character.islower() for character in password):
        missing.append("a lowercase letter")
    if not any(character.isupper() for character in password):
        missing.append("an uppercase letter")
    if not any(character.isdigit() for character in password):
        missing.append("a digit")
    if not any(character.isalnum() is False for character in password):
        missing.append("a symbol")
    if missing:
        return (
            "connectivity exposure requires a strong server.admin_password "
            "(missing " + ", ".join(missing) + ")"
        )
    return None


def exposure_refusal(
    *,
    admin_password: Any,
    open_on_no_keys: bool,
    has_api_keys: bool,
    socket: str | None = None,
    port: int | None = None,
) -> str | None:
    """Return the reason exposure cannot be enabled, or ``None`` when allowed.

    Args:
        admin_password: The configured admin password.
        open_on_no_keys: Whether anonymous API requests are allowed without keys.
        has_api_keys: Whether the API key store holds at least one key.
        socket: Unix socket path, when one is configured.
        port: TCP port the server listens on.

    Returns:
        One sentence for the operator, or ``None`` when exposure is allowed.
    """
    if socket:
        return (
            "connectivity exposure requires a TCP listener; it cannot expose "
            "a Unix domain socket"
        )
    if port is not None and (not isinstance(port, int) or not 1 <= port <= 65535):
        return (
            "connectivity exposure requires a fixed TCP port; port 0 is not supported"
        )
    password_error = password_strength_error(admin_password)
    if password_error is not None:
        return password_error
    if open_on_no_keys and not has_api_keys:
        return (
            "connectivity exposure requires API authentication; configure an "
            "API key in the key store or disable server.open_on_no_keys"
        )
    return None


__all__ = ["MIN_PASSWORD_LENGTH", "exposure_refusal", "password_strength_error"]
