"""Deciding, for each MCP server a request declares, how the target gets it.

Runs at the start of ``write_request``, after the server's tools were resolved
(the gateway always resolves them, whether or not the target is native: the
names are needed to convert ``tool_choice``, ``allowed_tools`` and history
between formats) and before the passes that qualify, dedupe and rename tools,
so a server's members go through that machinery like any other tool.

The mode table, per server (``target`` is the shim's ``tools.mcp``):

==========  ============================  ==================================
target      the server needs approval     mode
==========  ============================  ==================================
approval    yes or no                     native (the target asks the user)
native      no                            native
native      yes                           expanded (the target cannot ask)
none        yes or no                     expanded
any         no URL (connector, tunnel)    native (only an OpenAI family
                                          target gets it; D refused the rest)
==========  ============================  ==================================

``native``: the writer writes the declaration and the provider runs the calls.
``expanded``: the server's resolved tools become ordinary function tools of the
group (``tool_group`` is the server's name) and the gateway runs their calls
itself, returning them in the client's own shape.

Why the gateway executes (decision record, #1862 comment 7271795156): a client
that declares an MCP server delegates the connection and the call to the
provider.  It will not run a function call it never declared (an OpenAI Agents
SDK agent raised ``ModelBehaviorError`` on a plain ``function_call`` for a
hosted MCP tool and finished on an ``mcp_call``).  So when the upstream cannot
run MCP, the gateway does.  There is deliberately no switch that hands the call
back to the client: no tested client benefits, and each switch doubles the
combinations.  Plain function tools are never executed by the gateway.

A server is expanded only when ``MCP_EXPANSION_ENABLED`` is true.  It stays
off until the executor exists: an expanded server whose calls nobody runs would
hand the client a function call it did not declare.  Until then such a server
keeps the "not written" warning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from llm_rosetta.ir.tools.mcp_listing import is_read_only

#: Rollout guard, not a user switch (see the module note).  The executor PR
#: turns it on and deletes it.
MCP_EXPANSION_ENABLED = False


@dataclass
class McpPlan:
    """What the pass decided, for the passes and the executor that follow."""

    #: Servers written natively, by name.
    native: set[str] = field(default_factory=set)
    #: Servers expanded into function members, by name.
    expanded: set[str] = field(default_factory=set)
    #: Per server, the names of the tools that need approval; ``None`` means
    #: every tool of a server whose tools are not known.
    gated: dict[str, set[str] | None] = field(default_factory=dict)


def gated_tools(
    approval: Mapping[str, Any] | None, names: Sequence[str] | None
) -> set[str] | None:
    """The tools that need approval under ``approval``.

    Args:
        approval: ``McpServerDecl.approval``; absent means the source has no
            approval concept, so nothing needs approval.
        names: The server's resolved tool names, or ``None`` if unresolved.

    Returns:
        The names, ``set()`` when none needs approval, or ``None`` when the
        tools are unknown and the default is to ask (every tool is gated).
    """
    if approval is None:
        return set()
    default = approval.get("default", "always")
    always = set(approval.get("always") or ())
    never = set(approval.get("never") or ())
    if names is None:
        return None if default == "always" or always else set()
    return {n for n in names if n in always or (default == "always" and n not in never)}


def member_tools(
    name: str, decl: Mapping[str, Any], listing: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The function tools a server's resolved listing becomes.

    The request's filters are applied here, so a deny list or a read-only
    filter is a selection of members and cannot widen: ``allowed_tools`` keeps
    only the named tools, ``denied_tools`` removes tools, ``read_only`` keeps
    tools whose annotations say so.
    """
    allowed = decl.get("allowed_tools")
    denied = set(decl.get("denied_tools") or ())
    members: list[dict[str, Any]] = []
    for tool in listing:
        tool_name = str(tool["name"])
        if allowed is not None and tool_name not in allowed:
            continue
        if tool_name in denied:
            continue
        if decl.get("read_only") and not is_read_only(tool):
            continue
        schema = dict(tool.get("input_schema") or {})
        members.append(
            {
                "type": "function",
                "name": tool_name,
                "description": str(tool.get("description") or ""),
                "parameters": schema,
                "required_parameters": list(schema.get("required") or []),
                "tool_group": name,
                "metadata": {"mcp_server": name},
            }
        )
    return members


def plan_mcp_groups(
    ir_request: dict[str, Any],
    *,
    support: str,
    listings: Mapping[str, Sequence[Mapping[str, Any]]] | None,
) -> McpPlan:
    """Mark each MCP server native or expanded, and add the members of the latter.

    Args:
        ir_request: The IR request; ``tool_groups`` gets each server's ``mode``
            and ``tools`` gets the members of the expanded ones.
        support: The target shim's ``tools.mcp``.
        listings: The resolved tools by server name.

    Returns:
        The plan.  A server it does not decide (an expansion that is not yet
        enabled, or one whose tools are unknown) keeps no ``mode``, so the base
        converter reports it as not written.
    """
    plan = McpPlan()
    listings = listings or {}
    for name, group in (ir_request.get("tool_groups") or {}).items():
        decl = group.get("source")
        if decl is None:
            continue
        listing = listings.get(name)
        names = None if listing is None else [str(t["name"]) for t in listing]
        gated = gated_tools(decl.get("approval"), names)
        plan.gated[name] = gated
        takes_it = _takes_it(support, decl, gated)
        if takes_it:
            group["mode"] = "native"
            plan.native.add(name)
        elif MCP_EXPANSION_ENABLED and listing is not None:
            tools = ir_request.setdefault("tools", [])
            tools.extend(member_tools(name, decl, listing))
            group["mode"] = "expanded"
            plan.expanded.add(name)
    return plan


def _takes_it(support: str, decl: Mapping[str, Any], gated: set[str] | None) -> bool:
    """Whether the target carries this server's declaration itself."""
    if decl["origin"]["kind"] != "url":
        return support != "none"
    if support == "approval":
        return True
    return support == "native" and gated == set()
