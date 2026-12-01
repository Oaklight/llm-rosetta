"""Approval for the calls of an MCP server the gateway runs (interception).

Decision record: #1862, comment 7271795156.

**The rule.**  A client that declared a server with ``require_approval`` (the
default is ``always``) expects to be asked before a tool of it runs.  The
gateway runs an expanded server's calls itself, so it asks in the client's own
way: a call to a tool that needs approval is **held**, and the client gets an
``mcp_approval_request`` built from that call (the tool and the arguments the
model actually produced), not from anything the model restated.  The request
carries its own tool and arguments back in the client's next request, together
with the user's ``mcp_approval_response``; the gateway then runs exactly that
call.  Nothing is stored on the gateway.

**Why built from the real call.**  A model told to announce its call in a
helper tool often skips the announcement or mangles the arguments inside it
(measured with the DeepSeek models); the call the gateway sees is the one that
would run, so that is what the user is asked about.  Enforcement is therefore
on the gateway's side of the wire: a gated call never reaches the server
without an approval for that very call.

**No switch of its own.**  Interception is on whenever a declaration requires
approval and the target cannot ask.  The one opt-out is the existing
``allow_permission_widening``: a provider that sets it accepts that the
requirement is dropped.

**One approval, one call.**  An approval covers the call its request carries.
It is spent when an ``mcp_call`` with that ``approval_request_id`` is in the
history; a later identical call is a new call and asks again.

**Deny** becomes an error result for the model (``denied by user``), so it can
go on without the tool.

**Checks that refuse the request** (a ``400`` naming the server, never the
arguments): an approval response whose request is not in the history; an
approval that names a tool the request does not declare and gate (a carried
item cannot release a call to an undeclared tool); an approval request left
unanswered at the end of the history.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from llm_rosetta.api import (
    responses_approval_request_from_item,
    responses_approval_request_to_item,
    responses_approval_response_from_item,
)

from .mcp_loop import (
    Budget,
    Caller,
    McpCall,
    McpRequestState,
    McpResult,
    error_object,
    execute_calls,
)

APPROVAL_REQUEST = "mcp_approval_request"
APPROVAL_RESPONSE = "mcp_approval_response"

#: What the model reads when the user said no.
DENIED = "denied by user"


class ApprovalError(Exception):
    """The request's approvals cannot be honoured; the message is the ``400``.

    The message names the server (and the tool where it helps) and never the
    arguments.
    """


def canonical_arguments(arguments: Mapping[str, Any]) -> str:
    """The arguments as one canonical JSON text (sorted keys, no spaces)."""
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)


def approval_id(call: McpCall) -> str:
    """The id of the approval request for ``call``.

    It covers the server, the tool, the canonical arguments and the upstream's
    call id, so the same call made again later gets a new id (and a new
    question), and the id is the same wherever it is computed.  The carried
    request item holds everything the gateway needs, so the id is only a name.
    """
    seed = "\0".join(
        [call.server, call.tool, canonical_arguments(call.arguments), call.call_id]
    )
    return "mcpr_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


def approval_request_part(call: McpCall) -> dict[str, Any]:
    """The approval request (an IR part) for a held call.

    The part is the question in no client's spelling: the format's adapter
    writes it as its own item (:func:`approval_request_item` for Responses).
    """
    part: dict[str, Any] = {
        "type": "approval_request",
        "approval_id": approval_id(call),
        "tool_name": call.tool,
        "tool_input": dict(call.arguments),
        "tool_group": call.server,
    }
    if call.raw_arguments is not None:
        part["raw_arguments"] = call.raw_arguments
    return part


def approval_request_item(call: McpCall) -> dict[str, Any]:
    """The client's ``mcp_approval_request`` for a held call."""
    return responses_approval_request_to_item(cast(Any, approval_request_part(call)))


def call_id_for(approval: str) -> str:
    """The id of the ``mcp_call`` that runs an approved request (derived, stateless)."""
    return "mcp_" + approval.removeprefix("mcpr_")


@dataclass
class Approvals:
    """What the client's history says about approvals."""

    #: Request parts by id, with the position of their item.
    requests: dict[str, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    #: Response parts by the id of the request they answer.
    responses: dict[str, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    #: Ids of requests an ``mcp_call`` already ran (spent).
    spent: set[str] = field(default_factory=set)

    @property
    def pending(self) -> list[str]:
        """Answered requests whose call has not run: the ones to run now."""
        return [i for i in self.requests if i in self.responses and i not in self.spent]


def scan(items: list[Any]) -> Approvals:
    """Read the approval items of a client's ``input`` list."""
    found = Approvals()
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == APPROVAL_REQUEST and item.get("id"):
            request = responses_approval_request_from_item(item)
            found.requests[request["approval_id"]] = (position, dict(request))
        elif kind == APPROVAL_RESPONSE and item.get("approval_request_id"):
            response = responses_approval_response_from_item(item)
            found.responses[response["approval_id"]] = (position, dict(response))
        elif kind == "mcp_call" and item.get("approval_request_id"):
            found.spent.add(str(item["approval_request_id"]))
    return found


def check(
    items: list[Any],
    found: Approvals,
    servers: Mapping[str, Any],
    gated: Mapping[str, set[str] | None],
) -> None:
    """Refuse an approval history that cannot be honoured.

    Raises:
        ApprovalError: with the message of the ``400``.
    """
    for request_id in found.responses:
        if request_id not in found.requests:
            raise ApprovalError(
                "An approval response answers a request that is not in the history"
            )
    for request_id in found.pending:
        part = found.requests[request_id][1]
        server, tool = str(part.get("tool_group") or ""), str(part["tool_name"])
        if server not in servers or tool not in servers[server].tools:
            raise ApprovalError(
                f"An approval names the tool {tool!r} of the MCP server {server!r}, "
                "which this request does not declare"
            )
        needs = gated.get(server, set())
        if needs is not None and tool not in needs:
            raise ApprovalError(
                f"An approval names the tool {tool!r} of the MCP server {server!r}, "
                "which needs no approval in this request"
            )
    # The history ends with questions nobody answered.
    tail: list[str] = []
    for item in reversed(items):
        if isinstance(item, dict) and item.get("type") == APPROVAL_REQUEST:
            tail.append(str(item.get("id")))
        else:
            break
    for request_id in tail:
        if request_id not in found.responses and request_id not in found.spent:
            part = found.requests[request_id][1]
            raise ApprovalError(
                f"The approval request for the tool {part['tool_name']!r} of the MCP "
                f"server {part.get('tool_group')!r} is not answered"
            )


def call_of(part: Mapping[str, Any], request_id: str) -> McpCall:
    """The call an approval request part carries, to be run with its own arguments."""
    raw = part.get("raw_arguments")
    return McpCall(
        call_id_for(request_id),
        str(part.get("tool_group") or ""),
        str(part["tool_name"]),
        dict(part.get("tool_input") or {}),
        raw if isinstance(raw, str) else None,
    )


def to_call(item: Mapping[str, Any], request_id: str) -> McpCall:
    """The call an ``mcp_approval_request`` item carries."""
    return call_of(responses_approval_request_from_item(dict(item)), request_id)


def executed_item(call: McpCall, request_id: str, result: McpResult) -> dict[str, Any]:
    """The ``mcp_call`` item for a call that ran (or was refused) under an approval."""
    item: dict[str, Any] = {
        "type": "mcp_call",
        "id": call.call_id,
        "server_label": call.server,
        "name": call.tool,
        "arguments": json.dumps(dict(call.arguments))
        if call.raw_arguments is None
        else call.raw_arguments,
        "approval_request_id": request_id,
    }
    if result.is_error:
        item["error"] = error_object(result)
        item["status"] = "failed"
    else:
        item["output"] = result.text
        item["status"] = "completed"
    return item


def denial_text(response: Mapping[str, Any]) -> str:
    """What the model reads for a denied call (the user's reason, capped)."""
    reason = str(response.get("reason") or "").strip()
    return f"{DENIED}: {reason[:200]}" if reason else DENIED


def carries_approvals(body: Mapping[str, Any]) -> bool:
    """Whether a client body has approval items (a cheap pre-check)."""
    items = body.get("input")
    return isinstance(items, list) and any(
        isinstance(i, dict) and i.get("type") in (APPROVAL_REQUEST, APPROVAL_RESPONSE)
        for i in items
    )


async def release(
    body: Mapping[str, Any],
    state: McpRequestState,
    *,
    caller: Caller | None = None,
) -> tuple[list[dict[str, Any]], Budget]:
    """Run what the client's approvals released, before the first upstream step.

    An approved call runs exactly as the carried request states it; a denied
    one becomes an error result.  The items returned are the ``mcp_call``s the
    client records (they spend the approvals) and the first upstream step reads
    as history, so the model continues as if it had made those calls.

    Raises:
        ApprovalError: The history cannot be honoured (see :func:`check`).
    """
    items = body.get("input")
    items = items if isinstance(items, list) else []
    found = scan(items)
    check(items, found, state.servers, state.gated)
    budget = Budget(state.exec_policy)
    released = sorted(found.pending, key=lambda i: found.requests[i][0])
    calls = {i: call_of(found.requests[i][1], i) for i in released}
    approved = [calls[i] for i in released if found.responses[i][1]["approved"]]
    # No gating here: the approval is the gate.  Servers and members are still
    # checked by the executor, so a carried item cannot reach another tool.
    outcome = await execute_calls(
        approved,
        state.servers,
        {},
        budget,
        fetch_policy=state.fetch_policy,
        caller=caller,
        warnings=state.warnings,
    )
    results = {r.call_id: r for r in outcome.results}
    out: list[dict[str, Any]] = []
    for request_id in released:
        call = calls[request_id]
        response = found.responses[request_id][1]
        if response["approved"]:
            out.append(executed_item(call, request_id, results[call.call_id]))
        else:
            denied = McpResult(call.call_id, denial_text(response), True)
            out.append(executed_item(call, request_id, denied))
    return out, budget
