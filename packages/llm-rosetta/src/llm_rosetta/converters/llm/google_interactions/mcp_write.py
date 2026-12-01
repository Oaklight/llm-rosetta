"""Writing a tool group's MCP server as an Interactions ``mcp_server`` tool.

The inverse of :mod:`.mcp_decl`.  One group with a ``source`` becomes one
``{type: "mcp_server", name, url, headers, allowed_tools, defer_loading,
credential}`` object.  This is the only place a credential's
:meth:`Secret.reveal` is called on the way out of this dialect.

What the IR can say and this wire cannot is reported, never dropped quietly:

* a ``connector_id`` or ``tunnel_id`` origin: the wire takes a URL only, so the
  server is not written (``DROPPED``);
* a group name with ``-``: the API takes server names without it (see below),
  so the server is not written (``DROPPED``);
* ``denied_tools`` and ``read_only``: the wire has an allow list and no deny
  list or read-only filter, so the model could call a tool the request denied
  (``WIDENED``);
* transport options: no field carries them (``DROPPED``).

Approval is not written: Google asks nobody.  The plan expands a server that
needs approval, so it never reaches this writer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from llm_rosetta.conversion_warnings import DROPPED, WIDENED, report_loss
from llm_rosetta.ir.model import McpServerDecl, ToolGroupDecl


def write_mcp_groups(groups: Mapping[str, ToolGroupDecl]) -> list[dict[str, Any]]:
    """The ``mcp_server`` tool objects for every group the wire can carry."""
    tools: list[dict[str, Any]] = []
    for name, group in groups.items():
        if group.get("source") is None or group.get("mode") in ("expanded", "skipped"):
            continue
        tool = _write_server(name, group)
        if tool is not None:
            tools.append(tool)
    return tools


def _write_server(name: str, group: ToolGroupDecl) -> dict[str, Any] | None:
    decl: McpServerDecl = group["source"]  # type: ignore[typeddict-item]
    if "-" in name:
        report_loss(
            f"The MCP server {name!r} was not written: an Interactions "
            "mcp_server name cannot contain '-'",
            code=DROPPED,
            subject=name,
        )
        return None
    origin = decl["origin"]
    if origin["kind"] != "url":
        report_loss(
            f"The MCP server {name!r} was not written: it is a "
            f"{origin['kind']}, and an Interactions mcp_server takes a URL",
            code=DROPPED,
            subject=name,
        )
        return None
    tool: dict[str, Any] = {"type": "mcp_server", "name": name, "url": origin["value"]}
    _write_auth(decl, tool)
    allowed = decl.get("allowed_tools")
    if allowed is not None:
        tool["allowed_tools"] = {"mode": "auto", "tools": list(allowed)}
    if "defer_loading" in decl:
        tool["defer_loading"] = decl["defer_loading"]
    _report_unwritten(name, decl)
    return tool


def _write_auth(decl: McpServerDecl, tool: dict[str, Any]) -> None:
    auth = decl.get("auth") or {}
    headers = {k: v.reveal() for k, v in (auth.get("headers") or {}).items()}
    if "token" in auth:
        headers.setdefault("Authorization", f"Bearer {auth['token'].reveal()}")
    if headers:
        tool["headers"] = headers
    if "credential_id" in auth:
        tool["credential"] = auth["credential_id"].reveal()


def _report_unwritten(name: str, decl: McpServerDecl) -> None:
    denied = decl.get("denied_tools")
    if denied:
        report_loss(
            f"The MCP server {name!r} denies {len(denied)} tool(s), and an "
            "Interactions mcp_server has no deny list: the model may call them",
            code=WIDENED,
            subject=name,
        )
    if decl.get("read_only") is not None:
        report_loss(
            f"The MCP server {name!r} offers read-only tools only, and an "
            "Interactions mcp_server has no such filter: the model may call "
            "the others",
            code=WIDENED,
            subject=name,
        )
    if decl.get("transport"):
        report_loss(
            f"The transport options of the MCP server {name!r} have no field on "
            "this wire and were dropped",
            code=DROPPED,
            subject=name,
        )
