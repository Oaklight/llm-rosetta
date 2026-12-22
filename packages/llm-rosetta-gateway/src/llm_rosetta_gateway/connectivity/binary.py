"""Locate the external ``cloudflared`` executable."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

#: Environment variable that overrides binary discovery.
BINARY_ENV = "CLOUDFLARED_BIN"

#: Environment variable that overrides the ``ssh`` client used for jump hosts.
SSH_BINARY_ENV = "SSH_BIN"


def resolve_cloudflared(configured: str | None = None) -> str:
    """Return the path to a usable ``cloudflared`` executable.

    Resolution order: the explicit *configured* value, ``CLOUDFLARED_BIN``,
    ``PATH``, then a few conventional install locations.

    Args:
        configured: Explicit binary path or command name from configuration.

    Returns:
        A path or command name suitable for :func:`subprocess.Popen`.

    Raises:
        FileNotFoundError: If no executable can be found.  The message names
            the configured value and where to install the binary.
    """
    raw = configured or os.environ.get(BINARY_ENV) or ""
    raw = str(raw).strip()

    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(raw)
        if found:
            return found
        raise FileNotFoundError(
            f"cloudflared binary not found: {raw!r}; install cloudflared or "
            "set --cloudflared-bin / CLOUDFLARED_BIN"
        )

    found = shutil.which("cloudflared")
    if found:
        return found

    executable = "cloudflared.exe" if os.name == "nt" else "cloudflared"
    installed: list[Path] = []
    try:
        from llm_rosetta.api import paths

        installed = [
            paths.tools() / "bin" / executable,
            paths.tools() / executable,
        ]
    except Exception:  # noqa: BLE001 - a missing ROOT must not break the lookup
        pass
    candidates = [
        *installed,
        Path.home() / ".local" / "bin" / executable,
        Path("/usr/local/bin/cloudflared"),
        Path("/opt/homebrew/bin/cloudflared"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        "cloudflared not found; install it from "
        "https://developers.cloudflare.com/cloudflare-one/connections/"
        "connect-networks/downloads/ or set --cloudflared-bin / "
        f"{BINARY_ENV}"
    )


def resolve_ssh(configured: str | None = None) -> str:
    """Return the path to an OpenSSH client for SOCKS jump hosts.

    Resolution order: the explicit *configured* value, ``SSH_BIN``,
    ``PATH``, the Windows OpenSSH location, then conventional POSIX paths.

    Args:
        configured: Explicit ssh path or command name from configuration.

    Returns:
        A path or command name suitable for :func:`subprocess.Popen`.

    Raises:
        FileNotFoundError: If no ssh client can be found.
    """
    raw = configured or os.environ.get(SSH_BINARY_ENV) or ""
    raw = str(raw).strip()
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(raw)
        if found:
            return found
        raise FileNotFoundError(
            f"ssh binary not found: {raw!r}; install OpenSSH or set {SSH_BINARY_ENV}"
        )

    found = shutil.which("ssh")
    if found:
        return found

    candidates = []
    if os.name == "nt":
        candidates.append(Path("C:/Windows/System32/OpenSSH/ssh.exe"))
    else:
        candidates.extend([Path("/usr/bin/ssh"), Path("/usr/local/bin/ssh")])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        f"ssh not found; install an OpenSSH client or set {SSH_BINARY_ENV}"
    )


__all__ = [
    "BINARY_ENV",
    "SSH_BINARY_ENV",
    "resolve_cloudflared",
    "resolve_ssh",
]
