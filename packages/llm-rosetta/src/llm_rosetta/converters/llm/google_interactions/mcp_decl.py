"""Reading a Google Interactions ``mcp_server`` tool into a tool group.

``{type: "mcp_server", name, url, headers, allowed_tools, defer_loading,
credential}``; ``allowed_tools`` is ``{mode, tools}``.  The name is the group
name.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.conversion_warnings import DROPPED, report_loss
from llm_rosetta.ir.model import McpAuth, McpServerDecl, Secret, ToolGroupDecl
from llm_rosetta.ir.tools.mcp_groups import add_group, secret_headers, string_list


def read_mcp_groups(
    tools: list[Any],
) -> tuple[list[Any], dict[str, ToolGroupDecl]]:
    """Split the ``mcp_server`` tools off ``tools``."""
    rest: list[Any] = []
    groups: dict[str, ToolGroupDecl] = {}
    for tool in tools:
        if not (isinstance(tool, dict) and tool.get("type") == "mcp_server"):
            rest.append(tool)
            continue
        name, url = tool.get("name"), tool.get("url")
        if not (isinstance(name, str) and name and isinstance(url, str) and url):
            report_loss(
                "An mcp_server tool without a name and a url was dropped",
                code=DROPPED,
                subject=str(name or ""),
            )
            continue
        decl: McpServerDecl = {"origin": {"kind": "url", "value": url}}
        auth: McpAuth = {}
        headers = secret_headers(tool.get("headers"))
        if headers:
            auth["headers"] = headers
        credential = tool.get("credential")
        if isinstance(credential, str) and credential:
            auth["credential_id"] = Secret(credential)
        if auth:
            decl["auth"] = auth
        allowed = tool.get("allowed_tools")
        names = string_list(
            allowed.get("tools") if isinstance(allowed, dict) else allowed
        )
        if names is not None:
            decl["allowed_tools"] = names
        if isinstance(tool.get("defer_loading"), bool):
            decl["defer_loading"] = tool["defer_loading"]
        add_group(groups, name, {"source": decl})
    return rest, groups
