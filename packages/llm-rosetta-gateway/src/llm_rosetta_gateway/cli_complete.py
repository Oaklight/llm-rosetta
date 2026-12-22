"""Completion candidates for the gateway's commands.

This module is the gateway's half of ``llm-rosetta __complete``.  It is kept
deliberately light: it imports neither :mod:`llm_rosetta_gateway.cli` nor the
config layer, because it runs once per ``<TAB>`` in a fresh process.  The
provider types are the one exception, and are imported only for the
``gateway add provider`` word.

The names below are the single list the completion view uses.  ``cli._VERBS``
stays the source of the summaries and targets; a test holds the two in step.
"""

from __future__ import annotations

from collections.abc import Sequence

#: The verbs of ``llm-rosetta gateway <verb>``, in help order.
VERB_NAMES: tuple[str, ...] = (
    "serve",
    "update",
    "init",
    "add",
    "configure",
    "credential",
    "password",
    "key",
    "db",
    "usage",
    "paths",
    "connectivity",
    "migrate",
    "config",
)

#: What 0.13.0 called ``password``.
ALIASES: dict[str, str] = {"set-password": "password"}

ADD_ACTIONS: tuple[str, ...] = ("provider", "model")
KEY_ACTIONS: tuple[str, ...] = ("create", "list", "delete", "rotate")
DB_ACTIONS: tuple[str, ...] = (
    "cleanup",
    "cleanup-logs",
    "cleanup-errors",
    "export-errors",
)

SERVE_OPTIONS: tuple[str, ...] = (
    "--config",
    "-c",
    "--version",
    "-V",
    "--no-banner",
    "--edit",
    "-e",
    "--host",
    "--port",
    "--socket",
    "-S",
    "--tls-cert",
    "--tls-key",
    "--proxy",
    "--data-dir",
    "--verbose",
    "-v",
    "--log-level",
    "--connectivity",
    "--connectivity-fallback",
    "--cf-token",
    "--cf-token-file",
    "--cf-hostname",
    "--cloudflared-bin",
    "--cf-timeout",
    "--cf-proxy",
    "--cf-ssh-jump",
    "--cf-ssh-port",
    "--cf-ssh-key",
    "--cf-ssh-timeout",
    "--reverse-listen",
    "--public-origin",
    "--cf-auto-install",
    "-h",
    "--help",
)


def complete_serve(words: Sequence[str]) -> list[str]:
    """Offer the serve options once the command name is typed."""
    return [] if words else list(SERVE_OPTIONS)


def complete_gateway(words: Sequence[str]) -> list[str]:
    """Offer the gateway's verbs and the subcommands of ``add`` and ``db``."""
    if not words:
        return list(VERB_NAMES)
    head = ALIASES.get(words[0], words[0])
    if len(words) == 1:
        if head == "add":
            return list(ADD_ACTIONS)
        if head == "key":
            return list(KEY_ACTIONS)
        if head == "db":
            return list(DB_ACTIONS)
    if head == "add" and len(words) == 2 and words[1] == "provider":
        # Only this one word pays for the config layer.
        from .config.providers import known_provider_types

        return known_provider_types()
    return ["-h", "--help"]
