"""Anthropic's MCP connector blocks as IR parts.

Three content blocks carry a call to an MCP server's tool that Anthropic ran:

* ``mcp_tool_use`` (``id``, ``name``, ``server_name``, ``input``): the call;
* ``mcp_tool_result`` (``tool_use_id``, ``is_error``, ``content``): what the
  server returned, in the same assistant turn;
* ``mcp_tool_listing`` (``mcp_server_name``, ``tools``): the tools a server
  listed (beta ``mcp-client-2026-09-15``).

They read into the IR the way a Responses ``mcp_call`` does: a tool call with
``tool_type: "mcp"`` whose ``tool_group`` is the server, followed inline by a
result part with the same type, and an ``mcp_listing`` part.  A target that
does not take MCP natively gets the function-call pair the
``mcp_history`` pass rebuilds; a Messages target gets the blocks back.

What the API accepts, measured against ``api.anthropic.com`` (see
``tests/fixtures/anthropic_mcp_live.json``): the blocks replay with or without
the request declaring the server; ``server_name`` is required; the id must
match ``^[a-zA-Z0-9_-]+$``; a ``mcp_tool_use`` without its ``mcp_tool_result``
in the same message is a 400, and so is a result without its call; a
``mcp_tool_listing`` is a 400 unless the request carries the
``mcp-client-2026-09-15`` beta, which a converter cannot send.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llm_rosetta.conversion_warnings import DOWNGRADED, DROPPED, report_loss
from llm_rosetta.formats.wire_types import (
    ANTHROPIC_MCP_BLOCK_TYPES,
    ANTHROPIC_MCP_CALL_BLOCK,
    ANTHROPIC_MCP_LISTING_BLOCK,
    ANTHROPIC_MCP_RESULT_BLOCK,
    ANTHROPIC_TOOL_USE_BLOCK,
)
from llm_rosetta.ir.model import McpListedTool, McpListingPart
from llm_rosetta.ir.model.parts import ToolCallPart, ToolResultPart
from llm_rosetta.ir.tools.mcp_listing import listed_tool

from ...base.tools import sanitize_tool_call_id
from ...base.tools.content import (
    convert_content_blocks_to_ir,
    convert_ir_content_blocks_to_p,
)
from .content_ops import MessagesContentOps

CALL_BLOCK = ANTHROPIC_MCP_CALL_BLOCK
RESULT_BLOCK = ANTHROPIC_MCP_RESULT_BLOCK
LISTING_BLOCK = ANTHROPIC_MCP_LISTING_BLOCK
BLOCK_TYPES = ANTHROPIC_MCP_BLOCK_TYPES


def is_mcp_part(part: Any) -> bool:
    """Whether *part* is an MCP call or an MCP result."""
    return (
        isinstance(part, dict)
        and part.get("type") in ("tool_call", "tool_result")
        and part.get("tool_type") == "mcp"
    )


# ==================== Provider -> IR ====================


def call_to_ir(block: dict[str, Any]) -> ToolCallPart:
    """``mcp_tool_use`` block to an MCP tool call."""
    part = ToolCallPart(
        type="tool_call",
        tool_call_id=str(block.get("id") or ""),
        tool_name=str(block.get("name") or ""),
        tool_input=block.get("input") or {},
        tool_type="mcp",
    )
    server = block.get("server_name")
    if isinstance(server, str) and server:
        part["tool_group"] = server
    cache_control = block.get("cache_control")
    if cache_control is not None:
        part["cache_hint"] = cache_control
    return part


def result_to_ir(block: dict[str, Any]) -> ToolResultPart:
    """``mcp_tool_result`` block to an MCP tool result."""
    content = block.get("content", "")
    if isinstance(content, list):
        content = convert_content_blocks_to_ir(content, MessagesContentOps)
    part = ToolResultPart(
        type="tool_result",
        tool_call_id=str(block.get("tool_use_id") or ""),
        result=content,
        tool_type="mcp",
    )
    is_error = block.get("is_error")
    if is_error is not None:
        part["is_error"] = bool(is_error)
    cache_control = block.get("cache_control")
    if cache_control is not None:
        part["cache_hint"] = cache_control
    return part


def listing_to_ir(block: dict[str, Any]) -> McpListingPart:
    """``mcp_tool_listing`` block to a listing part."""
    tools: list[McpListedTool] = []
    for raw in block.get("tools") or []:
        tool = listed_tool(raw)
        if tool is not None:
            tools.append(tool)
    return McpListingPart(
        type="mcp_listing",
        server=str(block.get("mcp_server_name") or ""),
        tools=tools,
    )


#: Each block type with the reader for it.
READERS: dict[str, Any] = {
    CALL_BLOCK: call_to_ir,
    RESULT_BLOCK: result_to_ir,
    LISTING_BLOCK: listing_to_ir,
}


# ==================== IR -> provider ====================


def paired_call_ids(content: Sequence[Any]) -> set[str]:
    """The ids of the MCP calls in *content* whose result is in it too.

    Anthropic refuses a ``mcp_tool_use`` without its ``mcp_tool_result`` in the
    same message, and the other way round, so only a pair is written natively.
    """
    calls = {
        str(part.get("tool_call_id"))
        for part in content
        if is_mcp_part(part)
        and part.get("type") == "tool_call"
        and part.get("tool_group")
    }
    results = {
        str(part.get("tool_call_id"))
        for part in content
        if is_mcp_part(part) and part.get("type") == "tool_result"
    }
    return calls & results


def call_run_in_turn(blocks: Sequence[Any]) -> bool:
    """Whether written *blocks* hold only MCP calls that ran, and no ``tool_use``.

    Such a turn ended: every call was run, so the client is owed no answer and
    the stop reason is not ``tool_use``.  A ``mcp_tool_use`` with no result in
    the turn is a call still to run (the gateway's expansion), and keeps it.
    """
    kinds = {block.get("type") for block in blocks if isinstance(block, dict)}
    if CALL_BLOCK not in kinds or ANTHROPIC_TOOL_USE_BLOCK in kinds:
        return False
    called = {b["id"] for b in blocks if b.get("type") == CALL_BLOCK}
    answered = {b["tool_use_id"] for b in blocks if b.get("type") == RESULT_BLOCK}
    return called <= answered


def call_to_p(part: ToolCallPart) -> dict[str, Any]:
    """An MCP tool call to a ``mcp_tool_use`` block (the server is required)."""
    block: dict[str, Any] = {
        "type": CALL_BLOCK,
        "id": sanitize_tool_call_id(part["tool_call_id"]),
        "name": part["tool_name"],
        "server_name": part.get("tool_group") or "",
        "input": part.get("tool_input") or {},
    }
    cache_hint = part.get("cache_hint")
    if cache_hint is not None:
        block["cache_control"] = cache_hint
    return block


def result_to_p(part: ToolResultPart) -> dict[str, Any]:
    """An MCP tool result to a ``mcp_tool_result`` block."""
    content = part.get("result", "")
    if isinstance(content, list):
        content = convert_ir_content_blocks_to_p(content, MessagesContentOps)
    elif not isinstance(content, str):
        import json

        content = json.dumps(content) if content is not None else ""
    block: dict[str, Any] = {
        "type": RESULT_BLOCK,
        "tool_use_id": sanitize_tool_call_id(part["tool_call_id"]),
        "content": content,
    }
    if part.get("is_error") is not None:
        block["is_error"] = bool(part["is_error"])
    cache_hint = part.get("cache_hint")
    if cache_hint is not None:
        block["cache_control"] = cache_hint
    return block


def write_part(
    part: Any,
    paired: set[str],
    *,
    warnings: list[str] | None = None,
    response: bool = False,
) -> tuple[dict[str, Any] | None, bool]:
    """Write one IR MCP part as a Messages block.

    Args:
        part: An IR part; only an MCP call, an MCP result or an MCP listing is
            handled here.
        paired: :func:`paired_call_ids` of the message *part* is in.
        warnings: Optional warning sink.
        response: Whether this is the response leg.  There a call with no
            result is a call still to run (the gateway's expansion marks it
            MCP and runs it), so it is written as a ``mcp_tool_use`` without
            one; in history the API refuses that, and it is downgraded.

    Returns:
        ``(block, handled)``.  ``handled`` is false for a part this module does
        not own; an MCP call that cannot be written natively is not handled
        either, so the caller writes it as the plain function call it is (the
        report says so).  ``block`` is ``None`` when the part is dropped.
    """
    if isinstance(part, dict) and part.get("type") == "mcp_listing":
        report_loss(
            f"The tool listing of the MCP server {part.get('server')!r} was "
            "dropped: Anthropic accepts a mcp_tool_listing block only with the "
            "mcp-client-2026-09-15 beta header, which a converter cannot send "
            "(the server is asked for its tools again)",
            code=DROPPED,
            subject=str(part.get("server") or "mcp_listing"),
            warnings=warnings,
        )
        return None, True
    if not is_mcp_part(part):
        return None, False
    call_id = str(part.get("tool_call_id"))
    if part["type"] == "tool_call":
        if not part.get("tool_group"):
            report_loss(
                f"The MCP call {part.get('tool_name')!r} names no server, which "
                "mcp_tool_use requires; it was written as a plain tool_use",
                code=DOWNGRADED,
                subject=str(part.get("tool_name") or "mcp_call"),
                warnings=warnings,
            )
            return None, False
        if call_id not in paired and response:
            return call_to_p(part), True
        if call_id not in paired:
            report_loss(
                f"The MCP call {part.get('tool_name')!r} of the server "
                f"{part.get('tool_group')!r} has no result in its turn, and "
                "Anthropic refuses a mcp_tool_use without one; it was written "
                "as a plain tool_use",
                code=DOWNGRADED,
                subject=str(part.get("tool_name") or "mcp_call"),
                warnings=warnings,
            )
            return None, False
        return call_to_p(part), True
    if call_id not in paired:
        report_loss(
            "An MCP result without its call in the same turn was dropped: "
            "Anthropic refuses a mcp_tool_result with no mcp_tool_use before it",
            code=DROPPED,
            subject="mcp_tool_result",
            warnings=warnings,
        )
        return None, True
    return result_to_p(part), True


def append_part(
    part: Any,
    content: list[dict[str, Any]],
    paired: set[str],
    warnings: list[str] | None = None,
    *,
    response: bool = False,
) -> bool:
    """Write *part* onto *content* when it is an MCP part this module owns.

    Returns:
        ``True`` when the part was handled (written, or dropped with a
        report), so the caller moves on to the next one.
    """
    block, handled = write_part(part, paired, warnings=warnings, response=response)
    if block is not None:
        content.append(block)
    return handled


def prepare_history(
    messages: list[Any], *, warnings: list[str] | None = None
) -> list[Any]:
    """Leave every MCP part of an assistant message writable, or a function pair.

    A pair with a server is written as the connector's blocks.  Whatever cannot
    be (a call that names no server, a call or a result whose other half is not
    in the same assistant turn) is turned into the function call and function
    result the ``mcp_history`` pass builds for a target without MCP, and the
    call is reported: left as it was it would be a 400, or a bare function the
    reader cannot tell from a client tool.

    Args:
        messages: IR messages, MCP results already moved into their turn.
        warnings: Optional warning sink.

    Returns:
        The messages, with the unwritable MCP parts rewritten.
    """
    out: list[Any] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(content, list)
            or not any(is_mcp_part(part) for part in content)
        ):
            out.append(message)
            continue
        native = paired_call_ids(content)
        kept: list[Any] = []
        results: list[Any] = []
        for part in content:
            if not is_mcp_part(part) or str(part.get("tool_call_id")) in native:
                kept.append(part)
            elif part["type"] == "tool_call":
                reason = (
                    "names no server"
                    if not part.get("tool_group")
                    else "has no result in its turn"
                )
                report_loss(
                    f"The MCP call {part.get('tool_name')!r} {reason}, so "
                    "Anthropic cannot take it as a mcp_tool_use; it was "
                    "written as a plain function call",
                    code=DOWNGRADED,
                    subject=str(part.get("tool_name") or "mcp_call"),
                    warnings=warnings,
                )
                kept.append({**part, "tool_type": "function"})
            else:
                results.append({**part, "tool_type": "function"})
        out.append({**message, "content": kept})
        if results:
            out.append({"role": "tool", "content": results})
    return out
