"""Writing a tool group's MCP server as an OpenAI Responses ``mcp`` tool.

The inverse of :mod:`.mcp_decl`.  One group with a ``source`` becomes one
``{type: "mcp", server_label, server_url | connector_id | tunnel_id, ...}``
object.  This is the only place a credential's :meth:`Secret.reveal` is called
on the way out.

What the IR can say and this wire cannot is reported, never dropped quietly:

* ``denied_tools``: OpenAI has no deny list.  Without the server's resolved
  tool list the filter cannot be turned into an allow list, so it is a
  ``WIDENED`` loss (the model could call a tool the request denied).
* ``transport`` options and a ``credential_id``: no field carries them; a
  ``DROPPED`` loss.
* A default of ``never`` beside an ``always`` list: OpenAI's object form names
  the tools that need approval, and an unlisted tool then asks as OpenAI's own
  default does.  That asks more than the request did, a ``DOWNGRADED`` loss.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.conversion_warnings import DOWNGRADED, DROPPED, WIDENED, report_loss
from llm_rosetta.ir.model import McpApproval, McpServerDecl, ToolGroupDecl

_ORIGIN_FIELD = {
    "url": "server_url",
    "connector_id": "connector_id",
    "tunnel_id": "tunnel_id",
}


def write_mcp_groups(groups: dict[str, ToolGroupDecl]) -> list[dict[str, Any]]:
    """The ``mcp`` tool objects for every group that is an MCP server."""
    return [
        _write_server(name, group)
        for name, group in groups.items()
        if group.get("source") is not None
    ]


def _write_server(name: str, group: ToolGroupDecl) -> dict[str, Any]:
    decl: McpServerDecl = group["source"]  # type: ignore[typeddict-item]
    tool: dict[str, Any] = {"type": "mcp", "server_label": name}
    tool[_ORIGIN_FIELD[decl["origin"]["kind"]]] = decl["origin"]["value"]
    if group.get("description"):
        tool["server_description"] = group["description"]
    _write_auth(name, decl, tool)
    _write_filters(name, decl, tool)
    tool["require_approval"] = _write_approval(name, decl.get("approval"))
    if "defer_loading" in decl:
        tool["defer_loading"] = decl["defer_loading"]
    if decl.get("transport"):
        report_loss(
            f"The transport options of the MCP server {name!r} have no field on "
            "this wire and were dropped",
            code=DROPPED,
            subject=name,
        )
    return tool


def _write_auth(name: str, decl: McpServerDecl, tool: dict[str, Any]) -> None:
    auth = decl.get("auth") or {}
    if "token" in auth:
        tool["authorization"] = auth["token"].reveal()
    if auth.get("headers"):
        tool["headers"] = {k: v.reveal() for k, v in auth["headers"].items()}
    if "credential_id" in auth:
        report_loss(
            f"The credential id of the MCP server {name!r} has no field on this "
            "wire and was dropped",
            code=DROPPED,
            subject=name,
        )


def _write_filters(name: str, decl: McpServerDecl, tool: dict[str, Any]) -> None:
    allowed = decl.get("allowed_tools")
    if decl.get("read_only") is not None:
        filters: dict[str, Any] = {"read_only": decl["read_only"]}
        if allowed is not None:
            filters["tool_names"] = allowed
        tool["allowed_tools"] = filters
    elif allowed is not None:
        tool["allowed_tools"] = allowed
    if decl.get("denied_tools"):
        report_loss(
            f"The MCP server {name!r} denies {len(decl['denied_tools'])} tool(s), "
            "and this wire has no deny list; without the server's tool list the "
            "denial cannot be written as an allow list",
            code=WIDENED,
            subject=name,
        )


def _write_approval(name: str, approval: McpApproval | None) -> Any:
    """``require_approval`` from the three states.

    Absent (the source has no approval concept) is written ``never``, because a
    client that cannot answer an approval request must not be sent one.
    """
    if approval is None:
        return "never"
    always = approval.get("always")
    never = approval.get("never")
    if not always and not never:
        return approval.get("default", "always")
    out: dict[str, Any] = {}
    if always:
        out["always"] = {"tool_names": always}
    if never:
        out["never"] = {"tool_names": never}
    if approval.get("default") == "never" and always and not never:
        report_loss(
            f"The MCP server {name!r} needs no approval except for the tools it "
            'lists, and this wire cannot say "every other tool"; the others '
            "will ask for approval",
            code=DOWNGRADED,
            subject=name,
        )
    return out
