"""The one tool a bridge declares, and the search it answers.

Decision record: #394 (2026-12-01).  A gateway that bridges tool search for an
upstream that cannot render the client's construct declares a single function
tool in the upstream's place.  This module owns that declaration and the
synthetic name; the ranking lives in :mod:`.tool_index`, and each dialect's
native items live with its converter.

The name is fixed unless the client already declares one of its own: a call the
model makes is matched by name, so a collision would turn a client tool into a
search or a search into a client tool.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..model import ToolDefinition

#: The synthetic tool's name, when the client declares nothing of that name.
DEFAULT_SYNTHETIC_NAME = "tool_search"

_SYNTHETIC_DESCRIPTION = (
    "Search the catalogue of tools available in this session. Call this when "
    "you need a tool that is not in the current tool list; it returns the "
    "matching tool definitions, which become callable on the next turn. Use a "
    "short description of what the tool should do."
)


def synthetic_tool_search_name(tools: Iterable[Mapping[str, object]]) -> str:
    """Pick a synthetic name that the request's own tools do not use.

    Args:
        tools: The request's IR tool definitions, or any mapping with a
            ``name``.

    Returns:
        :data:`DEFAULT_SYNTHETIC_NAME`, or that name with a numeric suffix
        when a declared tool already has it.
    """
    taken = {
        str(tool.get("name"))
        for tool in tools
        if isinstance(tool, Mapping) and tool.get("name")
    }
    if DEFAULT_SYNTHETIC_NAME not in taken:
        return DEFAULT_SYNTHETIC_NAME
    suffix = 2
    while f"{DEFAULT_SYNTHETIC_NAME}_{suffix}" in taken:
        suffix += 1
    return f"{DEFAULT_SYNTHETIC_NAME}_{suffix}"


def synthetic_tool_search_tool(name: str = DEFAULT_SYNTHETIC_NAME) -> ToolDefinition:
    """The function tool the upstream sees in place of the client's construct.

    Args:
        name: The synthetic name; use :func:`synthetic_tool_search_name` to
            avoid a collision.

    Returns:
        An IR function tool taking one ``query`` string.
    """
    return {
        "type": "function",
        "name": name,
        "description": _SYNTHETIC_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "What the tool should do, in a few words; matched "
                        "against tool names and descriptions."
                    ),
                }
            },
            "required": ["query"],
        },
        "required_parameters": ["query"],
    }


def query_from_arguments(arguments: object) -> str:
    """The search query a model put in its call, or an empty string.

    Models spell the argument differently across dialects; the first string
    found under ``query``, ``goal`` or ``input`` wins.  A bare string is taken
    as the query itself.

    Args:
        arguments: The call's arguments, already parsed when possible.

    Returns:
        The query text, or ``""`` when the call carries none.
    """
    if isinstance(arguments, str):
        return arguments
    if isinstance(arguments, Mapping):
        for key in ("query", "goal", "input", "q"):
            value = arguments.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


__all__ = [
    "DEFAULT_SYNTHETIC_NAME",
    "query_from_arguments",
    "synthetic_tool_search_name",
    "synthetic_tool_search_tool",
]
