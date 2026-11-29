"""Helpers the MCP readers share: building one ``tool_groups`` entry.

Each wire format declares a remote MCP server its own way; a reader (one per
format, beside its tool ops) folds the declaration into a
:class:`~llm_rosetta.ir.model.ToolGroupDecl`.  What they have in common lives
here: the secret wrapping, and refusing a second declaration under a name the
request already used.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...conversion_warnings import DROPPED, report_loss
from ..model import Secret, ToolGroupDecl


def secret_headers(headers: Any) -> dict[str, Secret] | None:
    """Wrap the values of a header map as secrets; ``None`` when empty."""
    if not isinstance(headers, Mapping):
        return None
    wrapped = {
        str(name): Secret(value)
        for name, value in headers.items()
        if isinstance(value, str)
    }
    if not wrapped:
        return None
    return wrapped


def string_list(value: Any) -> list[str] | None:
    """A list of strings, or ``None`` when ``value`` is not one."""
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return [str(v) for v in value]
    return None


def add_group(
    groups: dict[str, ToolGroupDecl], name: str, entry: ToolGroupDecl
) -> bool:
    """Record ``entry`` under ``name``; refuse a name that is already used.

    Returns:
        ``True`` when the entry was added.  A second declaration under one name
        cannot be told apart on any wire, so the first wins and the second is
        reported as dropped (the message names the server, never its URL).
    """
    if name in groups:
        report_loss(
            f"A second MCP server declared under the name {name!r} was dropped; "
            "the first declaration is kept",
            code=DROPPED,
            subject=name,
        )
        return False
    groups[name] = entry
    return True
