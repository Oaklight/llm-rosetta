"""An MCP server's listed tools: reading them into the IR, once.

A listing reaches the gateway two ways: as a ``tools/list`` result the gateway
fetched, and as an ``mcp_list_tools`` item the client carried back in its
history.  The two spell a tool's hints differently (``readOnlyHint`` against
``read_only``).  :func:`normalize_annotations` reads both into one spelling,
so nothing after the reader has to know which source a listing came from.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..model import McpListedTool

#: Spellings of the read-only hint, as they arrive.
_READ_ONLY_KEYS = ("read_only", "readOnlyHint")


def normalize_annotations(raw: Any) -> dict[str, Any]:
    """Return a tool's annotations with ``read_only`` in its one spelling.

    Both ``readOnlyHint`` (an MCP ``tools/list``) and ``read_only`` (OpenAI's
    ``mcp_list_tools``) become ``read_only``; a value that is not a boolean is
    not a hint and is dropped.  Every other key is kept as it came.
    """
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {
        key: value for key, value in raw.items() if key not in _READ_ONLY_KEYS
    }
    for key in _READ_ONLY_KEYS:
        if isinstance(raw.get(key), bool):
            out["read_only"] = raw[key]
            break
    return out


def listed_tool(raw: Any) -> McpListedTool | None:
    """One listed tool from either source, or ``None`` when it has no name."""
    if not isinstance(raw, Mapping):
        return None
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        return None
    schema = raw.get("input_schema", raw.get("inputSchema"))
    tool: McpListedTool = {
        "name": name,
        "input_schema": dict(schema) if isinstance(schema, Mapping) else {},
    }
    description = raw.get("description")
    if isinstance(description, str) and description:
        tool["description"] = description
    annotations = normalize_annotations(raw.get("annotations"))
    if annotations:
        tool["annotations"] = annotations
    return tool


def is_read_only(tool: Mapping[str, Any]) -> bool:
    """Whether a listed tool is annotated read-only (absent means it is not)."""
    annotations = tool.get("annotations")
    return isinstance(annotations, Mapping) and annotations.get("read_only") is True
