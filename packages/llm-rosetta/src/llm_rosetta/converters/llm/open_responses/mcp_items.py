"""The Responses items that carry an MCP listing and an MCP approval.

``mcp_list_tools`` (what a server listed), ``mcp_approval_request`` (the model
asks to run a tool) and ``mcp_approval_response`` (the user's answer) are IR
parts: :class:`~llm_rosetta.ir.model.McpListingPart`,
:class:`~llm_rosetta.ir.model.ApprovalRequestPart` and
:class:`~llm_rosetta.ir.model.ApprovalResponsePart`.  The item's own ``id`` is
kept in ``provider_metadata["responses_item_id"]`` so a same-format round trip
writes the id it read.
"""

from __future__ import annotations

import json
from typing import Any

from llm_rosetta.ir.model import (
    ApprovalRequestPart,
    ApprovalResponsePart,
    McpListedTool,
    McpListingPart,
)
from llm_rosetta.ir.tools.arguments import (
    arguments_text,
    parse_tool_arguments,
    with_raw_arguments,
)
from llm_rosetta.formats.wire_types import (
    RESPONSES_MCP_APPROVAL_REQUEST_ITEM,
    RESPONSES_MCP_APPROVAL_RESPONSE_ITEM,
    RESPONSES_MCP_LISTING_ITEM,
)
from llm_rosetta.ir.tools.mcp_listing import listed_tool

LISTING_ITEM = RESPONSES_MCP_LISTING_ITEM
APPROVAL_REQUEST_ITEM = RESPONSES_MCP_APPROVAL_REQUEST_ITEM
APPROVAL_RESPONSE_ITEM = RESPONSES_MCP_APPROVAL_RESPONSE_ITEM

ITEM_ID_KEY = "responses_item_id"


def _carry_id(part: Any, item: dict[str, Any]) -> None:
    item_id = item.get("id")
    if isinstance(item_id, str) and item_id:
        part.setdefault("provider_metadata", {})[ITEM_ID_KEY] = item_id


def _item_id(part: dict[str, Any]) -> str | None:
    value = (part.get("provider_metadata") or {}).get(ITEM_ID_KEY)
    return value if isinstance(value, str) and value else None


def listing_to_ir(item: dict[str, Any]) -> McpListingPart:
    """``mcp_list_tools`` item to a listing part."""
    tools: list[McpListedTool] = []
    for raw in item.get("tools") or []:
        tool = listed_tool(raw)
        if tool is not None:
            tools.append(tool)
    part: McpListingPart = {
        "type": "mcp_listing",
        "server": str(item.get("server_label") or ""),
        "tools": tools,
    }
    if isinstance(item.get("error"), str) and item["error"]:
        part["error"] = item["error"]
    _carry_id(part, item)
    return part


def listing_to_p(part: McpListingPart) -> dict[str, Any]:
    """A listing part to an ``mcp_list_tools`` item."""
    tools: list[dict[str, Any]] = []
    for tool in part["tools"]:
        entry: dict[str, Any] = {
            "name": tool["name"],
            "input_schema": tool.get("input_schema", {}),
        }
        if "description" in tool:
            entry["description"] = tool["description"]
        if tool.get("annotations"):
            entry["annotations"] = dict(tool["annotations"])
        tools.append(entry)
    item: dict[str, Any] = {
        "type": LISTING_ITEM,
        "id": _item_id(dict(part)) or f"mcpl_{part['server']}",
        "server_label": part["server"],
        "tools": tools,
    }
    if part.get("error"):
        item["error"] = part["error"]
    return item


def listing_item(server: str, tools: Any) -> dict[str, Any]:
    """An ``mcp_list_tools`` item from a server's resolved tools.

    The tools are the ones a ``tools/list`` returned (``McpListedTool`` dicts
    or the raw result), normalized through the same reader a client's own
    item goes through, so both sources write one spelling (``read_only``).

    Args:
        server: The server's label.
        tools: The resolved tools.

    Returns:
        The item, ready to write.
    """
    listed: list[McpListedTool] = []
    for raw in tools or ():
        tool = listed_tool(raw)
        if tool is not None:
            listed.append(tool)
    part: McpListingPart = {"type": "mcp_listing", "server": server, "tools": listed}
    return listing_to_p(part)


def mcp_call_item(
    call_id: str,
    server: str,
    name: str,
    arguments: str,
    status: str = "in_progress",
    *,
    approval_request_id: str | None = None,
) -> dict[str, Any]:
    """An ``mcp_call`` item, as both legs write it.

    The item carries its own result: ``output`` or ``error`` is written onto it
    by :func:`merge_call_result` once the provider returns one.  One builder
    for the body leg and the stream leg, so the two cannot drift.

    Args:
        call_id: The call's id.
        server: The server's label.
        name: The tool's name.
        arguments: The arguments, as the model wrote them (JSON text).
        status: ``in_progress`` until the call finished, then the outcome.
        approval_request_id: The approval the call answered, when it had one.

    Returns:
        The item.
    """
    item: dict[str, Any] = {
        "type": "mcp_call",
        "id": call_id,
        "server_label": server,
        "name": name,
        "arguments": arguments,
        "status": status,
    }
    if approval_request_id:
        item["approval_request_id"] = approval_request_id
    return item


def approval_request_to_ir(item: dict[str, Any]) -> ApprovalRequestPart:
    """``mcp_approval_request`` item to an approval request part."""
    tool_input, raw = parse_tool_arguments(
        item.get("arguments"), tool_name=str(item.get("name") or "")
    )
    part: ApprovalRequestPart = {
        "type": "approval_request",
        "approval_id": str(item.get("id") or ""),
        "tool_name": str(item.get("name") or ""),
        "tool_input": tool_input,
    }
    if item.get("server_label"):
        part["tool_group"] = str(item["server_label"])
    with_raw_arguments(part, raw)
    return part


def approval_request_to_p(part: ApprovalRequestPart) -> dict[str, Any]:
    """An approval request part to an ``mcp_approval_request`` item."""
    item: dict[str, Any] = {
        "type": APPROVAL_REQUEST_ITEM,
        "id": part["approval_id"],
        "name": part["tool_name"],
        "arguments": arguments_text(part)
        if part.get("raw_arguments") is not None
        else json.dumps(part["tool_input"]),
    }
    if part.get("tool_group"):
        item["server_label"] = part["tool_group"]
    return item


def approval_response_to_ir(item: dict[str, Any]) -> ApprovalResponsePart:
    """``mcp_approval_response`` item to an approval response part."""
    part: ApprovalResponsePart = {
        "type": "approval_response",
        "approval_id": str(item.get("approval_request_id") or ""),
        "approved": item.get("approve") is True,
    }
    if isinstance(item.get("reason"), str) and item["reason"]:
        part["reason"] = item["reason"]
    _carry_id(part, item)
    return part


def approval_response_to_p(part: ApprovalResponsePart) -> dict[str, Any]:
    """An approval response part to an ``mcp_approval_response`` item."""
    item: dict[str, Any] = {
        "type": APPROVAL_RESPONSE_ITEM,
        "approval_request_id": part["approval_id"],
        "approve": part["approved"],
    }
    if part.get("reason"):
        item["reason"] = part["reason"]
    item_id = _item_id(dict(part))
    if item_id:
        item["id"] = item_id
    return item


#: Each item type with the reader for it and the role its part belongs to: a
#: listing and a request are the assistant's, a response is the user's.
READERS: dict[str, Any] = {
    LISTING_ITEM: lambda item: (listing_to_ir(item), "assistant"),
    APPROVAL_REQUEST_ITEM: lambda item: (approval_request_to_ir(item), "assistant"),
    APPROVAL_RESPONSE_ITEM: lambda item: (approval_response_to_ir(item), "user"),
}
#: The dispatch set is what has a reader; deriving it from ``READERS`` keeps a
#: membership test from passing for a type the dispatch cannot handle.  A test
#: pins ``READERS`` to ``RESPONSES_MCP_ITEM_TYPES`` so the shared category and
#: this table cannot drift apart.
ITEM_TYPES = frozenset(READERS)


def call_result_to_ir(item: dict[str, Any]) -> Any | None:
    """The result an ``mcp_call`` item carries inline, as a result part.

    An ``mcp_call`` is a call the provider already ran: ``output`` is what the
    server returned and ``error`` is what went wrong.  ``None`` when the item
    holds neither (a call still in flight).
    """
    error = item.get("error")
    output = item.get("output")
    if error:
        result: Any = error_text(error)
        is_error = True
    elif output is not None:
        result = output
        is_error = False
    else:
        return None
    part: dict[str, Any] = {
        "type": "tool_result",
        "tool_call_id": str(item.get("id") or ""),
        "result": result,
        "tool_type": "mcp",
    }
    if is_error:
        part["is_error"] = True
        if isinstance(error, dict):
            # The object a client carried back, so a same-format target gets it
            # as it was (``http_error`` stays ``http_error``).
            part["provider_metadata"] = {ERROR_KEY: error}
    return part


#: Where a result part keeps the ``mcp_call.error`` object it was read from.
ERROR_KEY = "mcp_error"


def error_text(error: Any) -> str:
    """The text a model reads for an ``mcp_call.error``.

    The field is a string in older clients and an object (``MCPToolCallError``:
    ``mcp_tool_execution_error``, ``mcp_protocol_error`` or ``http_error``) in
    OpenAI's schema.  A tool error's ``content`` is the text; the other two
    carry a ``message``.
    """
    if isinstance(error, str):
        return error
    if isinstance(error, dict):
        content = error.get("content")
        if isinstance(content, str):
            return content
        message = error.get("message")
        if isinstance(message, str):
            return message
        if content is not None:
            return json.dumps(content)
    return json.dumps(error)


def result_text(value: Any) -> str:
    """The text a result part says, for an ``mcp_call``'s ``output`` or error.

    A result of text blocks (a Messages ``mcp_tool_result`` reads as IR text
    parts) is the text itself, one block per line, not a JSON dump of the
    blocks; a result holding any other block, or no list at all, is dumped.
    """
    if isinstance(value, str):
        return value
    if (
        isinstance(value, list)
        and value
        and all(isinstance(b, dict) and b.get("type") == "text" for b in value)
    ):
        return "\n".join(str(b.get("text", "")) for b in value)
    return json.dumps(value)


def merge_call_result(item: dict[str, Any], result: Any) -> None:
    """Write an inline result part onto its ``mcp_call`` item."""
    text = result_text(result.get("result"))
    if result.get("is_error"):
        carried = (result.get("provider_metadata") or {}).get(ERROR_KEY)
        item["error"] = (
            carried
            if isinstance(carried, dict)
            else {"type": "mcp_tool_execution_error", "content": text}
        )
        item["status"] = "failed"
    else:
        item["output"] = text
        item["status"] = "completed"
