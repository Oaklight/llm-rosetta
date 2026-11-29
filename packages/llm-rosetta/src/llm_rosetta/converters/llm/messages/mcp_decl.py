"""Reading Anthropic's ``mcp_servers`` and ``mcp_toolset`` into tool groups.

Anthropic declares a server in two places: an entry of the request's
``mcp_servers`` (``url``, ``name``, ``authorization_token``, and the older
``tool_configuration``) and an ``mcp_toolset`` tool that selects its tools
(``mcp_server_name``, ``default_config``, ``configs``).  They are one
declaration here, keyed by the server's name.

``default_config.enabled: false`` with per-tool ``configs`` that enable tools
is an allow-list; ``enabled`` left on with ``configs`` that disable tools is a
deny-list.  A per-tool ``defer_loading`` and a toolset's ``cache_control`` have
no place in the IR yet and are reported as dropped.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.conversion_warnings import DROPPED, report_loss
from llm_rosetta.ir.model import McpServerDecl, Secret, ToolGroupDecl
from llm_rosetta.ir.tools.mcp_groups import add_group, string_list


def read_mcp_groups(
    provider_request: dict[str, Any], tools: list[Any]
) -> tuple[list[Any], dict[str, ToolGroupDecl]]:
    """Fold ``mcp_servers`` and their toolsets into groups.

    Returns:
        The tools left once the toolsets of declared servers are consumed (a
        toolset naming no declared server stays for the generic reader), and
        the groups.
    """
    groups: dict[str, ToolGroupDecl] = {}
    toolsets: dict[str, dict[str, Any]] = {}
    rest: list[Any] = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "mcp_toolset":
            name = tool.get("mcp_server_name")
            if isinstance(name, str) and name:
                if name in toolsets:
                    report_loss(
                        f"A second mcp_toolset for the MCP server {name!r} was dropped",
                        code=DROPPED,
                        subject=name,
                    )
                else:
                    toolsets[name] = tool
                continue
        rest.append(tool)
    consumed: set[str] = set()
    for server in provider_request.get("mcp_servers") or []:
        name = server.get("name") if isinstance(server, dict) else None
        url = server.get("url") if isinstance(server, dict) else None
        if not (isinstance(name, str) and name and isinstance(url, str) and url):
            report_loss(
                "An mcp_servers entry without a name and a url was dropped",
                code=DROPPED,
                subject=str(name or ""),
            )
            continue
        decl: McpServerDecl = {"origin": {"kind": "url", "value": url}}
        token = server.get("authorization_token")
        if isinstance(token, str) and token:
            decl["auth"] = {"token": Secret(token)}
        _read_legacy_configuration(server.get("tool_configuration"), decl)
        toolset = toolsets.get(name)
        if toolset is not None:
            _read_toolset(toolset, name, decl)
            consumed.add(name)
        add_group(groups, name, {"source": decl})
    # A toolset whose server was not declared goes back where it was.
    rest.extend(t for n, t in toolsets.items() if n not in consumed)
    return rest, groups


def _read_legacy_configuration(value: Any, decl: McpServerDecl) -> None:
    """The older per-server ``tool_configuration``: ``enabled``, ``allowed_tools``."""
    if not isinstance(value, dict):
        return
    names = string_list(value.get("allowed_tools"))
    if value.get("enabled") is False:
        decl["allowed_tools"] = []
    elif names is not None:
        decl["allowed_tools"] = names


def _read_toolset(toolset: dict[str, Any], name: str, decl: McpServerDecl) -> None:
    default = toolset.get("default_config")
    default = default if isinstance(default, dict) else {}
    configs = toolset.get("configs")
    configs = configs if isinstance(configs, dict) else {}
    if isinstance(default.get("defer_loading"), bool):
        decl["defer_loading"] = default["defer_loading"]
    if default.get("enabled") is False:
        decl["allowed_tools"] = [
            tool
            for tool, config in configs.items()
            if isinstance(config, dict) and config.get("enabled") is True
        ]
    else:
        denied = [
            tool
            for tool, config in configs.items()
            if isinstance(config, dict) and config.get("enabled") is False
        ]
        if denied:
            decl["denied_tools"] = denied
    deferred = [
        tool
        for tool, config in configs.items()
        if isinstance(config, dict) and "defer_loading" in config
    ]
    if deferred:
        report_loss(
            f"The per-tool defer_loading of {len(deferred)} tool(s) of the MCP "
            f"server {name!r} was dropped",
            code=DROPPED,
            subject=name,
        )
    if toolset.get("cache_control") is not None:
        report_loss(
            f"The cache_control of the mcp_toolset for {name!r} was dropped",
            code=DROPPED,
            subject=name,
        )
