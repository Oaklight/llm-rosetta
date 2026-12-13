"""Responses tool search, executed by the client or by the gateway.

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

import json
import secrets
from collections.abc import Iterable, Mapping
from typing import Any

from llm_rosetta.conversion_warnings import report_loss
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.tools.arguments import parse_tool_arguments
from llm_rosetta.ir.tools.tool_search import synthetic_tool_search_name

#: Prefixes the live API uses for the two item ids.
CALL_ID_PREFIX = "tsc_"
OUTPUT_ID_PREFIX = "tso_"


def _new_id(prefix: str) -> str:
    return prefix + secrets.token_hex(24)


def new_call_id() -> str:
    """Give a search item its own id, distinct from the correlation id."""
    return _new_id(CALL_ID_PREFIX)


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


def _visible_tools(tools: list[Any]) -> list[Any]:
    """Keep eager declarations. A hit supplies its own definition on the next turn."""
    visible = []
    for tool in tools:
        if tool.get("defer_loading"):
            continue
        if tool.get("type") == "namespace":
            children = [t for t in tool["tools"] if not t.get("defer_loading")]
            if not children:
                continue
            tool = {**tool, "tools": children}
        visible.append(tool)
    return visible


def lower_client_tool_search(
    tools: list[Any], items: Any, context: ConversionContext
) -> tuple[list[Any], Any]:
    """Give a client search a function identity for this request (#394).

    The client owns the index. Its returned declarations take the usual path
    through namespace flattening and name qualification. Only the hit names
    need to travel in the tool result, alongside the original call id.
    """
    search = next((t for t in tools if _client_item(t, "tool_search")), None)
    history = items if isinstance(items, list) else []
    results = {
        item["call_id"]: _client_hits(item)
        for item in history
        if _client_item(item, "tool_search_output")
    }
    if search is None and not results:
        return tools, items

    # The client need not offer search again when it sends the result.
    # History still needs the same spelling as the call it answers.
    tools = _visible_tools(tools) if search is not None else list(tools)
    for hits in results.values():
        tools.extend(hits)
    name = synthetic_tool_search_name(
        {"name": n} for tool in tools for n in _names_in(tool)
    )
    if search is not None:
        context.options["client_tool_search_name"] = name
        tools = [{**t, "name": name} if t is search else t for t in tools]
    if history:
        items = [_client_history_item(item, name, results) for item in history]
    return tools, items


def _client_hits(item: dict[str, Any]) -> list[dict[str, Any]]:
    """A discovery supplies functions, never a new hosted tool or MCP server."""
    hits = []
    for tool in item["tools"]:
        if tool.get("type") in ("function", "namespace"):
            hits.append(tool)
        else:
            report_loss(
                "Skipped a non-function declaration in a client tool search result",
                subject="tool_search_output",
            )
    return hits


def _client_item(item: Any, kind: str) -> bool:
    return (
        isinstance(item, dict)
        and item.get("type") == kind
        and item.get("execution") == "client"
    )


def _client_history_item(
    item: Any, name: str, results: dict[str, list[dict[str, Any]]]
) -> Any:
    if _client_item(item, "tool_search_call"):
        return {
            "type": "function_call",
            "call_id": item["call_id"],
            "name": name,
            "arguments": item["arguments"],
        }
    if _client_item(item, "tool_search_output"):
        hits = [n for t in results[item["call_id"]] for n in _names_in(t)]
        return {
            "type": "function_call_output",
            "call_id": item["call_id"],
            "output": json.dumps({"tools": hits}),
        }
    return item


def client_search_call(
    item_id: str, call_id: str, arguments: str, status: str
) -> dict[str, Any]:
    """A client executes the call, so only it can supply the matching output."""
    parsed, _ = parse_tool_arguments(arguments, tool_name="tool_search")
    return {
        "type": "tool_search_call",
        "execution": "client",
        "id": item_id,
        "call_id": call_id,
        "status": status,
        "arguments": parsed,
    }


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
        "id": item_id or new_call_id(),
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
