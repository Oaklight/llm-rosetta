"""Reading an OpenAI Responses ``mcp`` tool into a tool group.

One tool object ``{type: "mcp", server_label, server_url | connector_id |
tunnel_id, server_description, authorization, headers, allowed_tools,
require_approval, defer_loading}`` declares one server.  The label is the
group name.  A tool of that type with no label has no name to key on and stays
in the tool list for the generic reader.
"""

from __future__ import annotations

from typing import Any, Literal

from llm_rosetta.conversion_warnings import DROPPED, report_loss
from llm_rosetta.ir.model import (
    McpApproval,
    McpAuth,
    McpOrigin,
    McpServerDecl,
    Secret,
    ToolGroupDecl,
)
from llm_rosetta.ir.tools.mcp_groups import add_group, secret_headers, string_list

_ORIGIN_KEYS: tuple[tuple[str, Literal["url", "connector_id", "tunnel_id"]], ...] = (
    ("server_url", "url"),
    ("connector_id", "connector_id"),
    ("tunnel_id", "tunnel_id"),
)


def read_mcp_groups(
    tools: list[Any],
) -> tuple[list[Any], dict[str, ToolGroupDecl]]:
    """Split the MCP server tools off ``tools``.

    Returns:
        The tools that are not MCP server declarations, and the groups the
        declarations became.
    """
    rest: list[Any] = []
    groups: dict[str, ToolGroupDecl] = {}
    for tool in tools:
        label = tool.get("server_label") if isinstance(tool, dict) else None
        if not (isinstance(tool, dict) and tool.get("type") == "mcp" and label):
            rest.append(tool)
            continue
        entry = _read_server(tool, str(label))
        if entry is not None:
            add_group(groups, str(label), entry)
    return rest, groups


def _read_server(tool: dict[str, Any], label: str) -> ToolGroupDecl | None:
    origin: McpOrigin | None = None
    for key, kind in _ORIGIN_KEYS:
        value = tool.get(key)
        if isinstance(value, str) and value:
            origin = {"kind": kind, "value": value}
            break
    if origin is None:
        report_loss(
            f"The MCP server {label!r} names no server_url, connector_id or "
            "tunnel_id and was dropped",
            code=DROPPED,
            subject=label,
        )
        return None
    decl: McpServerDecl = {"origin": origin}
    auth: McpAuth = {}
    token = tool.get("authorization")
    if isinstance(token, str) and token:
        auth["token"] = Secret(token)
    headers = secret_headers(tool.get("headers"))
    if headers:
        auth["headers"] = headers
    if auth:
        decl["auth"] = auth
    _read_allowed(tool.get("allowed_tools"), decl)
    decl["approval"] = _read_approval(tool.get("require_approval"))
    if isinstance(tool.get("defer_loading"), bool):
        decl["defer_loading"] = tool["defer_loading"]
    entry: ToolGroupDecl = {"source": decl}
    description = tool.get("server_description")
    if isinstance(description, str) and description:
        entry["description"] = description
    return entry


def _read_allowed(value: Any, decl: McpServerDecl) -> None:
    """``allowed_tools``: a name list, or ``{tool_names, read_only}``."""
    names = string_list(value)
    if names is None and isinstance(value, dict):
        names = string_list(value.get("tool_names"))
        if isinstance(value.get("read_only"), bool):
            decl["read_only"] = value["read_only"]
    if names is not None:
        decl["allowed_tools"] = names


def _read_approval(value: Any) -> McpApproval:
    """``require_approval``; an absent value is OpenAI's default, ``always``.

    Rule: read the implicit default as an explicit ``always`` so no writer needs
    to know the source format (#1862, decision record 7271795156, item 5).
    """
    if value == "never":
        return {"default": "never"}
    if isinstance(value, dict):
        approval: McpApproval = {"default": "always"}
        for key in ("always", "never"):
            names = string_list((value.get(key) or {}).get("tool_names"))
            if names is not None:
                approval[key] = names  # type: ignore[literal-required]
        return approval
    return {"default": "always"}
