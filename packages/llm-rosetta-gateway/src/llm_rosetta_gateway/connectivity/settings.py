"""Read connectivity settings from the config document and CLI arguments.

The configuration file stores the section as::

    connectivity:
      provider: cloudflare_auth
      fallback: false
      options:
        token_file: /path/to/tunnel-token
        hostname: llm.example.com

Command-line flags override the file.  Provider-specific option keys live
under ``options`` so a new provider adds its own keys without changing this
module.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .models import ConnectivityConfig
from .service import public_origin, public_url

#: Top-level configuration section that holds connectivity settings.
CONNECTIVITY_SECTION = "connectivity"

#: Keys accepted inside the section.
_SECTION_KEYS = frozenset({"provider", "fallback", "options"})

#: CLI argument name -> canonical provider option name.
_ARG_OPTION_MAP: dict[str, str] = {
    "cf_token": "token",
    "cf_token_file": "token_file",
    "cf_hostname": "hostname",
    "cloudflared_bin": "binary",
    "cf_timeout": "timeout",
    "cf_proxy": "proxy",
    "cf_ssh_jump": "ssh_jump",
    "cf_ssh_port": "ssh_port",
    "cf_ssh_key": "ssh_key",
    "cf_ssh_timeout": "ssh_timeout",
    "public_origin": "public_origin",
}


def parse_connectivity_section(section: Any) -> ConnectivityConfig | None:
    """Validate the ``connectivity`` section of a config document.

    Args:
        section: The raw ``connectivity`` value, or ``None`` when absent.

    Returns:
        The parsed :class:`ConnectivityConfig`, or ``None`` when exposure is
        disabled (absent or ``provider: none``).

    Raises:
        ValueError: If the section is not a mapping, has an unknown key, or
            has a field with the wrong type.
    """
    if section is None:
        return None
    if not isinstance(section, Mapping):
        raise ValueError(f"'{CONNECTIVITY_SECTION}' must be a mapping")
    unknown = sorted(set(section) - _SECTION_KEYS)
    if unknown:
        names = ", ".join(repr(key) for key in unknown)
        known = ", ".join(sorted(_SECTION_KEYS))
        raise ValueError(
            f"unknown key(s) in the '{CONNECTIVITY_SECTION}' section: "
            f"{names}; expected one of {known}"
        )
    provider = section.get("provider")
    if provider is not None and not isinstance(provider, str):
        raise ValueError(f"'{CONNECTIVITY_SECTION}.provider' must be a string")
    fallback = section.get("fallback", False)
    if not isinstance(fallback, bool):
        raise ValueError(f"'{CONNECTIVITY_SECTION}.fallback' must be a boolean")
    options = section.get("options", {})
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError(f"'{CONNECTIVITY_SECTION}.options' must be a mapping")
    provider_name = str(provider or "none").strip().lower()
    if provider_name in {"", "none"}:
        return None
    return ConnectivityConfig(
        provider=provider_name,
        options=dict(options),
        fallback=fallback,
    )


def parse_reverse_listen(raw: Any) -> tuple[str, int]:
    """Parse a ``HOST:PORT`` ingress address for ``reverse_tunnel``.

    Args:
        raw: Command-line value.

    Returns:
        ``(listen_host, listen_port)``.

    Raises:
        ValueError: If the value is not ``HOST:PORT`` with a valid port.
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError("reverse_listen requires HOST:PORT")
    if text.startswith("["):
        end = text.find("]")
        if end < 0 or end + 1 >= len(text) or text[end + 1] != ":":
            raise ValueError(f"invalid reverse_listen address: {raw!r}")
        host = text[1:end]
        port_text = text[end + 2 :]
    else:
        if ":" not in text:
            raise ValueError("reverse_listen requires HOST:PORT")
        host, port_text = text.rsplit(":", 1)
    host = host.strip()
    if not host or any(character.isspace() for character in host):
        raise ValueError(f"invalid reverse_listen host: {raw!r}")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError(f"invalid reverse_listen port: {raw!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError("reverse_listen port must be between 1 and 65535")
    return host, port


def merge_cli_connectivity(raw_config: dict[str, Any], parsed: Any) -> None:
    """Merge CLI connectivity flags over the config's ``connectivity`` section.

    The merged section is written back into *raw_config* so the normal config
    load validates it like a hand-written one.  When neither the file nor the
    CLI asks for exposure the function leaves the document untouched.

    Args:
        raw_config: The config document being loaded.
        parsed: Parsed argparse namespace.

    Raises:
        ValueError: If both token and token file are configured, or the
            existing section is malformed.
    """
    section = raw_config.get(CONNECTIVITY_SECTION)
    if section is None:
        section = {}
    if not isinstance(section, Mapping):
        raise ValueError(f"'{CONNECTIVITY_SECTION}' must be a mapping")
    if (
        getattr(parsed, "cf_token", None) is not None
        and getattr(parsed, "cf_token_file", None) is not None
    ):
        raise ValueError(
            "connectivity options may set only one of 'token' and 'token_file'"
        )
    cli_provider = getattr(parsed, "connectivity", None)
    provider = cli_provider if cli_provider is not None else section.get("provider")
    provider_name = str(provider or "none").strip().lower()

    cli_fallback = getattr(parsed, "connectivity_fallback", None)
    fallback = (
        cli_fallback
        if cli_fallback is not None
        else bool(section.get("fallback", False))
    )

    raw_options = section.get("options", {})
    if raw_options is None:
        raw_options = {}
    if not isinstance(raw_options, Mapping):
        raise ValueError(f"'{CONNECTIVITY_SECTION}.options' must be a mapping")
    options = dict(raw_options)
    reverse_listen = getattr(parsed, "reverse_listen", None)
    if reverse_listen is not None:
        listen_host, listen_port = parse_reverse_listen(reverse_listen)
        options["listen_host"] = listen_host
        options["listen_port"] = listen_port
    for attr, key in _ARG_OPTION_MAP.items():
        value = getattr(parsed, attr, None)
        if value is None:
            continue
        if key == "token":
            options.pop("token_file", None)
        elif key == "token_file":
            options.pop("token", None)
        options[key] = value

    if options.get("token") not in (None, "") and options.get("token_file") not in (
        None,
        "",
    ):
        raise ValueError(
            "connectivity options may set only one of 'token' and 'token_file'"
        )

    cli_touched = (
        cli_provider is not None
        or cli_fallback is not None
        or any(getattr(parsed, attr, None) is not None for attr in _ARG_OPTION_MAP)
        or reverse_listen is not None
    )
    if not cli_touched:
        return
    raw_config[CONNECTIVITY_SECTION] = {
        "provider": provider_name or "none",
        "fallback": bool(fallback),
        "options": options,
    }


def connectivity_public_url(
    config: ConnectivityConfig | None, path: str = "/v1"
) -> str | None:
    """Return the full public URL for *path* when the origin is static."""
    return public_url(config, path)


__all__ = [
    "CONNECTIVITY_SECTION",
    "connectivity_public_url",
    "merge_cli_connectivity",
    "parse_connectivity_section",
    "parse_reverse_listen",
    "public_origin",
    "public_url",
]
