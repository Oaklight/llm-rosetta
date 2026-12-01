"""The Responses tool-search items a bridge writes, as measured live.

Decision record: #394 (2026-12-01).  A gateway that runs a search itself
answers the client in the dialect the client declared.  The shapes here are the
ones the live API produces (probe 2026-12-01, ``gpt-5.4-mini``):

* hosted (server) call::

    {"type": "tool_search_call", "call_id": null, "execution": "server",
     "status": "completed", "arguments": {"paths": ["crm"]}}

* its result::

    {"type": "tool_search_output", "call_id": null, "execution": "server",
     "status": "completed", "tools": [<namespace or function declarations>]}

Both carry an ``id`` with the API's prefix (``tsc_`` / ``tso_``).  The
client-executed form echoes a real ``call_id``; the bridge is the executor, so
it writes the hosted form.

The tools in ``tool_search_output`` are the client's own declarations, copied
verbatim: a namespace keeps its container and only the matching children, so
the client sees the definitions it wrote, not a rewritten copy.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterable, Mapping
from typing import Any

#: Prefixes the live API uses for the two item ids.
CALL_ID_PREFIX = "tsc_"
OUTPUT_ID_PREFIX = "tso_"


def _new_id(prefix: str) -> str:
    return prefix + secrets.token_hex(24)


def _names_in(declaration: Mapping[str, Any]) -> list[str]:
    """The names one top-level declaration can provide."""
    if declaration.get("type") == "namespace":
        return [
            str(child.get("name"))
            for child in declaration.get("tools") or []
            if isinstance(child, Mapping) and child.get("name")
        ]
    name = declaration.get("name")
    return [str(name)] if name else []


def _loaded_declarations(
    native_tools: Iterable[Mapping[str, Any]], hit_names: Iterable[str]
) -> list[dict[str, Any]]:
    """The client's own declarations that carry a hit, in their original shape."""
    wanted = set(hit_names)
    loaded: list[dict[str, Any]] = []
    for declaration in native_tools:
        if not isinstance(declaration, Mapping):
            continue
        if declaration.get("type") == "namespace":
            children = [
                dict(child)
                for child in declaration.get("tools") or []
                if isinstance(child, Mapping) and child.get("name") in wanted
            ]
            if children:
                kept = dict(declaration)
                kept["tools"] = children
                loaded.append(kept)
            continue
        if (
            declaration.get("name") in wanted
            and declaration.get("type") != "tool_search"
        ):
            loaded.append(dict(declaration))
    return loaded


def responses_tool_search_items(
    *,
    query: str,
    native_tools: Iterable[Mapping[str, Any]],
    hit_names: Iterable[str],
    call_id: str | None = None,
    item_id: str | None = None,
    output_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build the ``tool_search_call`` + ``tool_search_output`` pair.

    Args:
        query: The model's search text, echoed in the call.
        native_tools: The client's own ``tools`` list, as sent.
        hit_names: The names the search returned.
        call_id: The client-executed call's id; ``None`` for the hosted form.
        item_id: Override the call item's id (tests).
        output_id: Override the output item's id (tests).

    Returns:
        Two items in output order: the call, then its output.
    """
    call = {
        "type": "tool_search_call",
        "id": item_id or _new_id(CALL_ID_PREFIX),
        "call_id": call_id,
        "execution": "client" if call_id else "server",
        "status": "completed",
        "arguments": {"paths": [query]} if query else {},
    }
    output = {
        "type": "tool_search_output",
        "id": output_id or _new_id(OUTPUT_ID_PREFIX),
        "call_id": call_id,
        "execution": "client" if call_id else "server",
        "status": "completed",
        "tools": _loaded_declarations(native_tools, hit_names),
    }
    return [call, output]


__all__ = ["responses_tool_search_items"]
