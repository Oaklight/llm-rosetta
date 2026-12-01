"""An MCP ``CallToolResult``, as the text a model reads and back.

Google carries a run MCP call's result as ``call_tool_result_json``: the JSON
text of the MCP ``CallToolResult`` (``content`` blocks, ``isError``).  Both
Google dialects (Interactions steps and generateContent parts) read it into one
IR result and write it back, so the reading and the writing live once.
"""

from __future__ import annotations

import json
from typing import Any

from llm_rosetta.conversion_warnings import DOWNGRADED, report_loss

__all__ = ["call_tool_result_json", "read_call_tool_result"]


def read_call_tool_result(result: Any) -> tuple[Any, bool]:
    """The text an MCP result says, and whether it is an error.

    *result* is the ``result`` of an Interactions step or the ``response`` of a
    generateContent part.  ``call_tool_result_json`` in it is an MCP
    ``CallToolResult``: text blocks are what a model reads, so a result of only
    text blocks is one string (one block per line) and any other block is kept
    as its JSON.  A string, or an object without that key, reads as what it is.

    Returns:
        ``(text, is_error)``.
    """
    if isinstance(result, str):
        return result, False
    if not isinstance(result, dict):
        return "", False
    raw = result.get("call_tool_result_json")
    if not isinstance(raw, str):
        return json.dumps(result), False
    try:
        call_result = json.loads(raw)
    except ValueError:
        return raw, False
    if not isinstance(call_result, dict) or not isinstance(
        call_result.get("content"), list
    ):
        return raw, False
    texts: list[str] = []
    for block in call_result["content"]:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        else:
            texts.append(json.dumps(block))
    return "\n".join(texts), bool(call_result.get("isError"))


def call_tool_result_json(
    content: Any, is_error: bool, *, warnings: list[str] | None = None
) -> str:
    """The MCP ``CallToolResult`` JSON an IR result stands for.

    A string is one text block, a list is one block per text part, and any
    other block is written as its JSON text with a ``DOWNGRADED`` report (the
    result carries text).
    """
    blocks: list[dict[str, Any]] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                blocks.append({"type": "text", "text": str(item.get("text", ""))})
            else:
                report_loss(
                    f"A {item.get('type') if isinstance(item, dict) else 'non-text'} "
                    "block of an MCP result was written as its JSON text: an "
                    "MCP result here carries text",
                    code=DOWNGRADED,
                    subject="mcp_result",
                    warnings=warnings,
                )
                blocks.append({"type": "text", "text": json.dumps(item)})
    elif isinstance(content, str):
        blocks.append({"type": "text", "text": content})
    elif content is not None:
        blocks.append({"type": "text", "text": json.dumps(content)})
    payload: dict[str, Any] = {"content": blocks}
    if is_error:
        payload["isError"] = True
    return json.dumps(payload)
