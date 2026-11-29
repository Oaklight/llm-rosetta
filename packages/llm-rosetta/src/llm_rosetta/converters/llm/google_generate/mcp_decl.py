"""Reading generateContent ``Tool.mcpServers`` into tool groups.

``{mcpServers: [{name, streamableHttpTransport: {url, headers, timeout,
sseReadTimeout, terminateOnClose}}]}``, in camel or snake case.  A Tool entry
can carry other keys beside the servers; only the server key is taken off it.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.conversion_warnings import DROPPED, report_loss
from llm_rosetta.ir.model import McpServerDecl, ToolGroupDecl
from llm_rosetta.ir.tools.mcp_groups import add_group, secret_headers

_SERVER_KEYS = ("mcpServers", "mcp_servers")
_TRANSPORT_KEYS = ("streamableHttpTransport", "streamable_http_transport")
_OPTION_KEYS = {
    "timeout": "timeout",
    "sseReadTimeout": "sse_read_timeout",
    "sse_read_timeout": "sse_read_timeout",
    "terminateOnClose": "terminate_on_close",
    "terminate_on_close": "terminate_on_close",
}


def read_mcp_groups(
    tools: list[Any],
) -> tuple[list[Any], dict[str, ToolGroupDecl]]:
    """Take the ``mcpServers`` key off every tool entry."""
    rest: list[Any] = []
    groups: dict[str, ToolGroupDecl] = {}
    for tool in tools:
        key = next(
            (k for k in _SERVER_KEYS if isinstance(tool, dict) and k in tool), None
        )
        if key is None:
            rest.append(tool)
            continue
        for server in tool[key] or []:
            _read_server(server, groups)
        remaining = {k: v for k, v in tool.items() if k != key}
        if remaining:
            rest.append(remaining)
    return rest, groups


def _read_server(server: Any, groups: dict[str, ToolGroupDecl]) -> None:
    if not isinstance(server, dict):
        return
    name = server.get("name")
    transport = next(
        (server[k] for k in _TRANSPORT_KEYS if isinstance(server.get(k), dict)), None
    )
    url = transport.get("url") if transport is not None else None
    if transport is None or not (
        isinstance(name, str) and name and isinstance(url, str) and url
    ):
        report_loss(
            "An MCP server without a name and a streamable HTTP url was dropped",
            code=DROPPED,
            subject=str(name or ""),
        )
        return
    decl: McpServerDecl = {"origin": {"kind": "url", "value": url}}
    headers = secret_headers(transport.get("headers"))
    if headers:
        decl["auth"] = {"headers": headers}
    options = {_OPTION_KEYS[k]: v for k, v in transport.items() if k in _OPTION_KEYS}
    if options:
        decl["transport"] = options
    add_group(groups, name, {"source": decl})
