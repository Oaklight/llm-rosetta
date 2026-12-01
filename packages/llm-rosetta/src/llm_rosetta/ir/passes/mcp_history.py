"""Rebuilding a provider-executed MCP call as an ordinary function call pair.

A Responses ``mcp_call`` item is a call the provider ran, with its result
inline.  Only a target that takes MCP natively can replay it as it is.  Any
other target gets what it can replay: the call as a function call in the
assistant turn, and its result as a tool message after it.  Because the
conversation carries the call and its result, a later request needs no state on
the gateway: the history says what already ran.

Decision (#1862, record 7271795156): the gateway keeps no state between
requests.  What an MCP call did is read from the history the client sends
back, so a request is rebuilt from its own items; an executed call is never
repeated because its result is already in the history.

The approval items of such a history (an ``mcp_approval_request`` and its
response) answered a question that is settled once the call ran, so a target
that does not take MCP natively gets neither.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...conversion_warnings import DROPPED, report_loss
from .tool_names import iter_tool_call_parts

#: Part types whose job ended when the call they gated ran.
_APPROVAL_TYPES = frozenset({"approval_request", "approval_response"})
#: Parts only a target that takes MCP natively can replay.
_NATIVE_ONLY = _APPROVAL_TYPES | {"mcp_listing"}


@dataclass
class _Context:
    """What the rewrite needs to know about the whole history."""

    warnings: Any
    #: Approvals that were granted and whose call has a result in the history:
    #: the one case where dropping them loses nothing.
    settled: set[str] = field(default_factory=set)
    #: ``approval_id`` to ``(server, tool)``, from the requests in the history.
    named: dict[str, tuple[str, str]] = field(default_factory=dict)


def _survey(messages: list[Any], warnings: Any) -> _Context:
    ctx = _Context(warnings)
    answered: set[str] = set()
    approved: set[str] = set()
    call_of: dict[str, str] = {}
    for message in messages:
        for part in (
            message.get("content") if isinstance(message, dict) else None
        ) or []:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "approval_request":
                ctx.named[part["approval_id"]] = (
                    str(part.get("tool_group") or ""),
                    str(part.get("tool_name") or ""),
                )
            elif kind == "approval_response":
                # Granted or denied: either is settled once its call has a result.
                approved.add(part["approval_id"])
            elif kind == "tool_result":
                answered.add(part["tool_call_id"])
            elif kind == "tool_call":
                approval = (part.get("provider_metadata") or {}).get(
                    "approval_request_id"
                )
                if approval:
                    call_of[approval] = part["tool_call_id"]
    ctx.settled = {a for a in approved if call_of.get(a) in answered}
    return ctx


def listed_servers(ir_request: Any) -> set[str]:
    """The MCP servers whose tool listing the request's own history carries.

    A client that declared a server and got its listing back sends that
    ``mcp_list_tools`` item along with the rest of the history.  The listing
    is then already on the client's side, so a response written for it must
    not list the same server again (#1862 F).

    Args:
        ir_request: The IR request.

    Returns:
        The server names, from the ``mcp_listing`` parts of any message.
    """
    names: set[str] = set()
    messages = ir_request.get("messages") if isinstance(ir_request, dict) else None
    for message in messages or ():
        content = message.get("content") if isinstance(message, dict) else None
        for part in content or ():
            if isinstance(part, dict) and part.get("type") == "mcp_listing":
                server = part.get("server")
                if isinstance(server, str) and server:
                    names.add(server)
    return names


def rebuild_mcp_history(
    ir_request: dict[str, Any],
    *,
    keep_native: bool,
    warnings: Any = None,
    approvals_replayed: bool = True,
) -> dict[str, Any]:
    """Rewrite the MCP calls of the history for a target that cannot replay them.

    Args:
        ir_request: The IR request; the history is rewritten in place.
        keep_native: Whether the target replays an MCP call as it is.  Then
            the calls stay as they are.
        warnings: The sink the losses are recorded to.
        approvals_replayed: Whether a native target also replays approval
            requests and responses.  One that does not (Anthropic and Gemini
            have no approval concept) has them removed, with the message they
            stood in when that leaves it empty, as for a target that takes no
            MCP.

    Returns:
        ``ir_request``.
    """
    if keep_native and approvals_replayed:
        return ir_request
    messages = ir_request.get("messages")
    if not messages:
        return ir_request
    out: list[Any] = []
    ctx = _survey(messages, warnings)
    gap = False
    for message in messages:
        pieces = (
            [_without_approvals(message, ctx, kinds=_APPROVAL_TYPES)]
            if keep_native
            else _rebuild(message, ctx)
        )
        for rebuilt in pieces:
            # A message that held only approval parts has nothing left to say;
            # one that was empty to begin with (it may carry metadata) stays.
            if (
                rebuilt is not message
                and isinstance(rebuilt, dict)
                and rebuilt.get("content") == []
                and not rebuilt.get("metadata")
            ):
                gap = True
                continue
            if gap and _joins(out, rebuilt):
                # The approval that stood between two turns of the assistant is
                # gone, and they are one turn again (a target that wants the
                # reasoning on the turn that calls the tool needs them joined).
                out[-1] = {
                    **out[-1],
                    "content": [*out[-1]["content"], *rebuilt["content"]],
                }
            else:
                out.append(rebuilt)
            gap = False
    ir_request["messages"] = out
    return ir_request


def _joins(out: list[Any], message: Any) -> bool:
    """Whether ``message`` continues the assistant turn that ends ``out``."""
    return (
        bool(out)
        and isinstance(out[-1], dict)
        and isinstance(message, dict)
        and out[-1].get("role") == message.get("role") == "assistant"
        and isinstance(out[-1].get("content"), list)
        and isinstance(message.get("content"), list)
    )


def _rebuild(message: Any, ctx: _Context) -> list[Any]:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return [_without_approvals(message, ctx)]
    content = message.get("content")
    if not isinstance(content, list):
        return [message]
    calls = {
        p.get("tool_call_id")
        for p in content
        if isinstance(p, dict)
        and p.get("type") == "tool_call"
        and p.get("tool_type") == "mcp"
    }
    if not calls:
        return [_without_approvals(message, ctx)]
    kept: list[Any] = []
    results: list[Any] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in _NATIVE_ONLY:
            _note_dropped(part, ctx)
            continue
        if part.get("type") == "tool_call" and part.get("tool_type") == "mcp":
            kept.append({**part, "tool_type": "function"})
        elif (
            part.get("type") == "tool_result"
            and part.get("tool_type") == "mcp"
            and part.get("tool_call_id") in calls
        ):
            results.append({**part, "tool_type": "function"})
        else:
            kept.append(part)
    rebuilt = [{**message, "content": kept}]
    if results:
        rebuilt.append({"role": "tool", "content": results})
    return rebuilt


def _note_dropped(part: dict[str, Any], ctx: _Context) -> None:
    """Say what is lost.  Only a settled approval goes without a word.

    An approval the call that followed settled asks nothing more.  A denial, or
    a grant whose call has not run, is a fact the model needs; it is reported
    by server and tool, never by arguments (E2 turns it into an error result).
    """
    kind = part.get("type")
    if kind == "mcp_listing":
        server = str(part.get("server") or "")
        message = f"The tool listing of the MCP server {server!r} was dropped: this target does not take MCP"
    elif part.get("approval_id") in ctx.settled:
        return
    else:
        server, tool = ctx.named.get(part.get("approval_id"), ("", ""))
        what = {
            "approval_request": "Approval request",
            "approval_response": "Granted approval"
            if part.get("approved")
            else "Denied approval",
        }.get(str(kind), "Approval")
        message = (
            f"{what} for the tool {tool!r} of the MCP server {server!r} was "
            "dropped: this target does not take MCP"
        )
    report_loss(message, code=DROPPED, subject=server, warnings=ctx.warnings)


def _without_approvals(
    message: Any, ctx: _Context, kinds: frozenset[str] | set[str] = _NATIVE_ONLY
) -> Any:
    """A message with its native-only parts removed, or ``message`` untouched."""
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list) or not any(
        isinstance(p, dict) and p.get("type") in kinds for p in content
    ):
        return message
    kept = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in kinds:
            _note_dropped(part, ctx)
        else:
            kept.append(part)
    return {**message, "content": kept}


def restore_mcp_calls(ir_response: dict[str, Any], expanded: set[str]) -> None:
    """Mark the calls the upstream made to an expanded MCP server's tools as MCP.

    The upstream sees a server's tools as ordinary functions, so its calls come
    back as function calls.  After the request leg's renames are undone, a call
    whose group is an expanded server is the MCP call the client declared, and a
    writer that has the shape (OpenAI's ``mcp_call``) writes it as one.  The
    executor finds the calls to run by that shape.

    Args:
        ir_response: The IR response; mutated in place.
        expanded: The names of the servers the request expanded.
    """
    if not expanded:
        return
    for part in iter_tool_call_parts(ir_response):
        if part.get("tool_group") in expanded:
            part["tool_type"] = "mcp"
