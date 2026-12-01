"""The Messages tool-search blocks a bridge writes, as measured live.

Decision record: #394 (2026-12-01).  A Messages client that declares a search
tool receives a ``server_tool_use`` block and its ``tool_search_tool_result``.
The live API (``claude-haiku-4-5``, probe 2026-12-01) produced::

    {"type": "server_tool_use", "id": "srvtoolu_…",
     "name": "tool_search_tool_regex", "input": {"pattern": "weather", "limit": 10}}
    {"type": "tool_search_tool_result", "tool_use_id": "srvtoolu_…",
     "content": {"type": "tool_search_tool_search_result",
                 "tool_references": [{"type": "tool_reference",
                                      "tool_name": "get_weather"}]}}

The result names tools only; the API expands the definitions itself.  A parsed
search result in a later request is accepted (measured), so the bridge's answer
is a legal history block.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterable
from typing import Any

#: The prefix the live API uses for a server tool call.
CALL_ID_PREFIX = "srvtoolu_"


def _new_id() -> str:
    return CALL_ID_PREFIX + secrets.token_hex(24)


def messages_tool_search_blocks(
    *,
    query: str,
    search_tool_name: str,
    wire_type: str,
    tool_names: Iterable[str],
    top_k: int = 10,
    block_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build the ``server_tool_use`` + ``tool_search_tool_result`` blocks.

    Args:
        query: The model's search text.
        search_tool_name: The tool's declared name (``tool_search_tool_regex``).
        wire_type: The declaration's wire type; a BM25 tool takes ``query``,
            the regex tool takes ``pattern``.
        tool_names: The names the search returned.
        top_k: The limit echoed in the call.
        block_id: Override the call's id (tests).

    Returns:
        Two assistant content blocks, in order.
    """
    call_id = block_id or _new_id()
    is_bm25 = "bm25" in wire_type
    search_input: dict[str, Any] = {("query" if is_bm25 else "pattern"): query}
    if top_k > 0:
        search_input["limit"] = top_k
    call = {
        "type": "server_tool_use",
        "id": call_id,
        "name": search_tool_name,
        "input": search_input,
    }
    result = {
        "type": "tool_search_tool_result",
        "tool_use_id": call_id,
        "content": {
            "type": "tool_search_tool_search_result",
            "tool_references": [
                {"type": "tool_reference", "tool_name": name} for name in tool_names
            ],
        },
    }
    return [call, result]


__all__ = ["messages_tool_search_blocks"]
