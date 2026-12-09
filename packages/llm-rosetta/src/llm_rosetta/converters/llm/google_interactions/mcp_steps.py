"""Interactions' ``mcp_server_tool_call`` and ``mcp_server_tool_result`` steps.

A call to a tool of a remote MCP server that Google ran is two steps:

* ``mcp_server_tool_call`` (``id``, ``name``, ``server_name``, ``arguments``,
  ``signature``): the call.  ``name`` is the server and the tool joined by a
  colon (``deepwiki:read_wiki_structure``);
* ``mcp_server_tool_result`` (``call_id``, ``name``, ``server_name``,
  ``signature``, ``result``): ``result.call_tool_result_json`` is the MCP
  ``CallToolResult`` as a JSON string (``content`` blocks and ``isError``).

They read into the IR the way a Responses ``mcp_call`` does: a tool call with
``tool_type: "mcp"`` whose ``tool_group`` is the server, followed inline by a
result part of the same type.  A target without MCP gets the function pair the
``mcp_history`` pass rebuilds; an Interactions target gets the steps back.

What the API accepts, measured against ``generativelanguage.googleapis.com``
(``tests/fixtures/google_interactions_mcp_live.json``): the pair replays with
the server declared or not, with or without ``signature``, with the name
prefixed or bare, and with a plain string as ``result``; a result needs a
non-empty ``name``; ``arguments`` must be an object, not a string.  A call
without its result, and a result without its call, are accepted.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from llm_rosetta.conversion_warnings import DOWNGRADED, DROPPED, report_loss
from llm_rosetta.formats.wire_types import (
    INTERACTIONS_FUNCTION_CALL_STEP,
    INTERACTIONS_MCP_CALL_STEP,
    INTERACTIONS_MCP_RESULT_STEP,
    INTERACTIONS_MCP_STEP_TYPES,
)
from llm_rosetta.ir.model.parts import ToolCallPart, ToolResultPart
from llm_rosetta.ir.tools.mcp_call_result import (
    call_tool_result_json,
    read_call_tool_result,
)

CALL_STEP = INTERACTIONS_MCP_CALL_STEP
RESULT_STEP = INTERACTIONS_MCP_RESULT_STEP
STEP_TYPES = INTERACTIONS_MCP_STEP_TYPES


def is_mcp_part(part: Any) -> bool:
    """Whether *part* is an MCP call or an MCP result."""
    return (
        isinstance(part, dict)
        and part.get("type") in ("tool_call", "tool_result")
        and part.get("tool_type") == "mcp"
    )


def _bare_name(step: dict[str, Any]) -> str:
    """The tool's own name: the step's ``name`` without its server prefix."""
    name = str(step.get("name") or "")
    server = step.get("server_name")
    if isinstance(server, str) and server:
        for separator in (":", "_"):
            prefix = f"{server}{separator}"
            if name.startswith(prefix) and len(name) > len(prefix):
                return name[len(prefix) :]
    return name


#: Where a part keeps the ``signature`` of its MCP step.  Not
#: ``thought_signature``: that one rides a ``function_call`` replay, and the API
#: refuses an MCP step's signature there (``Request contains an invalid
#: argument``), so a call rebuilt as a function call must get a fresh one.
SIGNATURE_KEY = "mcp_signature"


def _signature(part: dict[str, Any], step: dict[str, Any]) -> None:
    signature = step.get("signature")
    if signature:
        part.setdefault("provider_metadata", {}).setdefault("google", {})[
            SIGNATURE_KEY
        ] = signature


# ==================== Provider -> IR ====================


def call_to_ir(step: dict[str, Any]) -> ToolCallPart:
    """``mcp_server_tool_call`` step to an MCP tool call."""
    arguments = step.get("arguments")
    part = ToolCallPart(
        type="tool_call",
        tool_call_id=str(step.get("id") or ""),
        tool_name=_bare_name(step),
        tool_input=arguments if isinstance(arguments, dict) else {},
        tool_type="mcp",
    )
    server = step.get("server_name")
    if isinstance(server, str) and server:
        part["tool_group"] = server
    _signature(part, step)  # ty: ignore[invalid-argument-type]
    return part


def result_to_ir(step: dict[str, Any]) -> ToolResultPart:
    """``mcp_server_tool_result`` step to an MCP tool result."""
    text, is_error = read_call_tool_result(step.get("result"))
    part = ToolResultPart(
        type="tool_result",
        tool_call_id=str(step.get("call_id") or step.get("id") or ""),
        result=text,
        tool_type="mcp",
    )
    if is_error:
        part["is_error"] = True
    name = step.get("name")
    if name:
        part.setdefault("provider_metadata", {}).setdefault("google", {})[
            "tool_name"
        ] = name
    server = step.get("server_name")
    if isinstance(server, str) and server:
        part["provider_metadata"]["google"]["server_name"] = server
    _signature(part, step)  # ty: ignore[invalid-argument-type]
    return part


# ==================== IR -> provider ====================


def call_names(content: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """The MCP calls of *content* by id, for naming their results."""
    return {
        str(part.get("tool_call_id")): part
        for part in content
        if is_mcp_part(part) and part.get("type") == "tool_call"
    }


def _step_name(group: str, tool: str) -> str:
    return f"{group}:{tool}"


def call_to_p(part: ToolCallPart) -> dict[str, Any]:
    """An MCP tool call to a ``mcp_server_tool_call`` step."""
    group = str(part.get("tool_group") or "")
    arguments = part.get("tool_input")
    step: dict[str, Any] = {
        "type": CALL_STEP,
        "id": part["tool_call_id"],
        "name": _step_name(group, part["tool_name"]),
        "server_name": group,
        "arguments": arguments if isinstance(arguments, dict) else {},
    }
    signature = ((part.get("provider_metadata") or {}).get("google") or {}).get(
        SIGNATURE_KEY
    )
    if signature:
        step["signature"] = signature
    return step


def result_to_p(
    part: ToolResultPart,
    calls: dict[str, dict[str, Any]],
    *,
    warnings: list[str] | None = None,
) -> dict[str, Any] | None:
    """An MCP tool result to a ``mcp_server_tool_result`` step, or ``None``.

    The step needs a non-empty ``name``: the tool of its call in the same turn,
    or the name the reader kept.  A result that cannot be named is dropped with
    a report, since the API refuses an empty one.
    """
    call_id = str(part["tool_call_id"])
    call = calls.get(call_id)
    google = (part.get("provider_metadata") or {}).get("google") or {}
    if call is not None:
        group = str(call.get("tool_group") or "")
        name = _step_name(group, call["tool_name"])
    elif google.get("tool_name"):
        group = str(google.get("server_name") or "")
        name = str(google["tool_name"])
    else:
        report_loss(
            "An MCP result whose call is not in its turn, and that kept no tool "
            "name, was dropped: a mcp_server_tool_result needs a name",
            code=DROPPED,
            subject="mcp_result",
            warnings=warnings,
        )
        return None
    step: dict[str, Any] = {
        "type": RESULT_STEP,
        "call_id": call_id,
        "name": name,
        "result": {
            "call_tool_result_json": call_tool_result_json(
                part.get("result", ""), bool(part.get("is_error")), warnings=warnings
            )
        },
    }
    if group:
        step["server_name"] = group
    if google.get(SIGNATURE_KEY):
        step["signature"] = google[SIGNATURE_KEY]
    return step


def part_to_p(
    part: Any, calls: dict[str, dict[str, Any]], *, warnings: list[str] | None = None
) -> dict[str, Any] | None:
    """Write an MCP call or an MCP result part as its step, or ``None``."""
    if part.get("type") == "tool_call":
        return call_to_p(part)
    return result_to_p(part, calls, warnings=warnings)


def prepare_history(
    messages: list[Any], *, warnings: list[str] | None = None
) -> list[Any]:
    """Make every MCP call writable: one that names no server is a function call.

    ``server_name`` is the identity of an MCP call, so a call without one is
    written as the plain function call it can be, and reported.  Its result
    becomes a function result in a tool message, as the ``mcp_history`` pass
    does.  Interactions accepts a call without a result and a result without a
    call, so nothing else needs rewriting.
    """
    out: list[Any] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(content, list)
        ):
            out.append(message)
            continue
        serverless = {
            str(p.get("tool_call_id"))
            for p in content
            if is_mcp_part(p)
            and p.get("type") == "tool_call"
            and not p.get("tool_group")
        }
        if not serverless:
            out.append(message)
            continue
        kept: list[Any] = []
        results: list[Any] = []
        for part in content:
            if not is_mcp_part(part) or str(part.get("tool_call_id")) not in serverless:
                kept.append(part)
            elif part["type"] == "tool_call":
                report_loss(
                    f"The MCP call {part.get('tool_name')!r} names no server, "
                    "which an mcp_server_tool_call needs; it was written as a "
                    "plain function call",
                    code=DOWNGRADED,
                    subject=str(part.get("tool_name") or "mcp_call"),
                    warnings=warnings,
                )
                kept.append({**part, "tool_type": "function"})
            else:
                results.append({**part, "tool_type": "function"})
        out.append({**message, "content": kept})
        if results:
            out.append({"role": "tool", "content": results})
    return out


def call_run_in_turn(steps: Sequence[Any]) -> bool:
    """Whether written *steps* hold only MCP calls that ran, and no function call.

    Such a turn is complete: the client is owed no answer.  A
    ``mcp_server_tool_call`` with no result in the turn is still to run.
    """
    kinds = {s.get("type") for s in steps if isinstance(s, dict)}
    if CALL_STEP not in kinds or INTERACTIONS_FUNCTION_CALL_STEP in kinds:
        return False
    called = {s["id"] for s in steps if s.get("type") == CALL_STEP}
    answered = {s["call_id"] for s in steps if s.get("type") == RESULT_STEP}
    return called <= answered


# ==================== Streaming ====================
#
# A real Interactions stream opens each MCP step with its identity (``id`` or
# ``call_id``, ``name``, ``server_name``) and carries the payload in one
# ``step.delta`` under the step's own type: ``arguments`` for a call, ``result``
# for a result (measured, ``tests/fixtures/google_interactions_mcp_live_stream.json``).
# The writer below writes the same shape; the reader also takes a payload on the
# ``step.start`` itself, and says so when a step stops without any.


def _stream_state(context: Any) -> dict[str, Any]:
    state = context.metadata.get("_interactions_mcp")
    if not isinstance(state, dict):
        state = {
            "pending": {},  # step index -> the step that still lacks its payload
            "steps": set(),  # step indexes written as an MCP call
            "args": {},  # step index -> argument fragments not yet a whole object
            "calls": {},  # call id -> {"tool_group", "tool_name"}
            "answered": set(),  # call ids whose result step was written
            "next": 0,  # the next step index to give a step with no block events
            "self_stop": set(),  # MCP step indexes this writer must stop itself
            "plain": False,  # whether a plain function call was written
        }
        context.metadata["_interactions_mcp"] = state
    return state


def stream_read_start(step: dict[str, Any], index: int, context: Any) -> list[Any]:
    """IR events of a streamed MCP step's ``step.start``."""
    if context is None:
        return []
    state = _stream_state(context)
    if step.get("type") == CALL_STEP:
        part = call_to_ir(step)
        context.block_index_to_tool_call_id[index] = part["tool_call_id"]
        start: dict[str, Any] = {
            "type": "tool_call_start",
            "tool_call_id": part["tool_call_id"],
            "tool_name": part["tool_name"],
            "tool_call_index": index,
            "tool_type": "mcp",
        }
        if part.get("tool_group"):
            start["tool_group"] = part["tool_group"]
        if part.get("provider_metadata"):
            start["provider_metadata"] = part["provider_metadata"]
        events: list[Any] = [start]
        if isinstance(step.get("arguments"), dict):
            events.append(
                _arguments_event(part["tool_call_id"], step["arguments"], index)
            )
        else:
            state["pending"][index] = step
        return events
    context.block_index_to_tool_call_id[index] = str(step.get("call_id") or "")
    if "result" in step:
        return [_result_event(step, index)]
    state["pending"][index] = step
    return []


def stream_read_delta(
    delta: dict[str, Any], index: int, context: Any
) -> list[Any] | None:
    """IR events of a streamed MCP step's ``step.delta``, or ``None`` if not one."""
    kind = delta.get("type")
    if kind not in STEP_TYPES or context is None:
        return None
    state = _stream_state(context)
    call_id = context.block_index_to_tool_call_id.get(index, "")
    if kind == CALL_STEP and isinstance(delta.get("arguments"), dict):
        state["pending"].pop(index, None)
        event = _arguments_event(call_id, delta["arguments"], index)
        if delta.get("signature"):
            event["provider_metadata"] = {"google": {SIGNATURE_KEY: delta["signature"]}}
        return [event]
    if kind == RESULT_STEP and "result" in delta:
        state["pending"].pop(index, None)
        return [
            _result_event({**delta, "call_id": delta.get("call_id") or call_id}, index)
        ]
    return []


def stream_read_stop(index: int, context: Any) -> None:
    """Say what a streamed MCP step never carried, when it stops without it."""
    if context is None:
        return
    step = _stream_state(context)["pending"].pop(index, None)
    if step is None:
        return
    what = "arguments" if step.get("type") == CALL_STEP else "result"
    report_loss(
        f"A streamed {step.get('type')} step of the MCP server "
        f"{step.get('server_name')!r} carries no {what}: the Interactions "
        "stream does not send it, so it is missing from the converted stream",
        code=DROPPED,
        subject=str(step.get("server_name") or step.get("type") or "mcp"),
        warnings=getattr(context, "warnings", None),
    )


def _arguments_event(call_id: str, arguments: dict[str, Any], index: int) -> Any:
    return {
        "type": "tool_call_delta",
        "tool_call_id": call_id,
        "arguments_delta": json.dumps(arguments),
        "block_index": index,
    }


def _result_event(step: dict[str, Any], index: int) -> Any:
    part = result_to_ir(step)
    event: dict[str, Any] = {
        "type": "tool_result",
        "tool_call_id": part["tool_call_id"],
        "result": part["result"],
        "tool_type": "mcp",
        "block_index": index,
    }
    if part.get("is_error"):
        event["is_error"] = True
    if part.get("provider_metadata"):
        event["provider_metadata"] = part["provider_metadata"]
    return event


def stream_call_step(event: Any, context: Any) -> dict[str, Any] | None:
    """The ``step.start`` step for a streamed MCP call, or ``None``.

    ``None`` means it is not one this module writes: a call that names no
    server is a plain function call (reported), as in history.
    """
    if event.get("tool_type") != "mcp":
        return None
    group = event.get("tool_group")
    if not group:
        report_loss(
            f"The MCP call {event.get('tool_name')!r} names no server, which an "
            "mcp_server_tool_call needs; it was written as a plain function call",
            code=DOWNGRADED,
            subject=str(event.get("tool_name") or "mcp_call"),
            warnings=getattr(context, "warnings", None),
        )
        return None
    step: dict[str, Any] = {
        "type": CALL_STEP,
        "id": event["tool_call_id"],
        "name": _step_name(group, event["tool_name"]),
        "server_name": group,
    }
    if context is not None:
        _stream_state(context)["calls"][event["tool_call_id"]] = {
            "tool_group": group,
            "tool_name": event["tool_name"],
            "signature": _event_signature(event),
        }
    return step


def _event_signature(event: Any) -> str | None:
    google = (event.get("provider_metadata") or {}).get("google") or {}
    return google.get(SIGNATURE_KEY)


def stream_advance(context: Any, index: int) -> None:
    """Note that the step at *index* is taken, so the next one starts after it."""
    if context is None:
        return
    state = _stream_state(context)
    state["next"] = max(state["next"], index + 1)


def stream_open_call(context: Any, pending: int | None, hint: int) -> int:
    """The index of an MCP call's step, and whether this writer must stop it.

    A stream read from a provider has block events: the block start left the
    index in *pending*, and the block end stops the step.  A body expanded into
    events (a replay) has none for a call or a result, so the writer numbers
    those steps itself, in order, and stops them itself.
    """
    if pending is not None:
        stream_advance(context, pending)
        return pending
    if context is None:
        return hint
    index = stream_next_index(context)
    _stream_state(context)["self_stop"].add(index)
    return index


def stream_next_index(context: Any) -> int:
    """Take the next free step index."""
    state = _stream_state(context)
    index = state["next"]
    state["next"] = index + 1
    return index


def _stop(index: int) -> dict[str, Any]:
    return {"event_type": "step.stop", "index": index}


def stream_flush_stops(context: Any) -> list[dict[str, Any]]:
    """The ``step.stop`` of every self-numbered MCP step still open."""
    if context is None:
        return []
    state = _stream_state(context)
    stops = [_stop(index) for index in sorted(state["self_stop"])]
    state["self_stop"].clear()
    return stops


def stream_note_step(context: Any, index: int, *, mcp: bool) -> None:
    """Record whether the call step opened at *index* is an MCP call."""
    if context is None:
        return
    state = _stream_state(context)
    if mcp:
        state["steps"].add(index)
    else:
        state["plain"] = True


def is_stream_call_index(context: Any, index: int) -> bool:
    """Whether the step at *index* was written as an MCP call."""
    state = context.metadata.get("_interactions_mcp") if context is not None else None
    return isinstance(state, dict) and index in state["steps"]


def stream_call_delta(
    event: Any, index: int, context: Any
) -> dict[str, Any] | list[dict[str, Any]]:
    """The ``step.delta`` for an MCP call's arguments: the whole object, once.

    The IR delivers JSON fragments; they are held until they parse, then
    written as one delta under the step's own type, as a built-in server
    call's are.
    """
    buffers = _stream_state(context)["args"]
    buffer = buffers.pop(index, "") + (event.get("arguments_delta") or "")
    if not buffer:
        return {}
    try:
        arguments = json.loads(buffer)
    except (ValueError, TypeError):
        buffers[index] = buffer
        return {}
    call = _stream_state(context)["calls"].get(event["tool_call_id"]) or {}
    delta: dict[str, Any] = {"type": CALL_STEP, "arguments": arguments}
    if call.get("tool_group"):
        delta["name"] = _step_name(call["tool_group"], call["tool_name"])
        delta["server_name"] = call["tool_group"]
    signature = _event_signature(event) or call.get("signature")
    if signature:
        delta["signature"] = signature
    chunk = {"event_type": "step.delta", "index": index, "delta": delta}
    state = _stream_state(context)
    if index in state["self_stop"]:
        state["self_stop"].discard(index)
        return [chunk, _stop(index)]
    return chunk


def stream_result_step(event: Any, context: Any) -> list[dict[str, Any]]:
    """The chunks of an MCP result: a ``step.start``, then its payload delta.

    The order and shape of the real stream (measured): the start names the
    step, and the payload rides a ``step.delta`` under the step's own type.
    Empty when the result has no name to write.
    """
    state = _stream_state(context) if context is not None else None
    calls = state["calls"] if state is not None else {}
    step = result_to_p(
        event,
        calls,  # ty: ignore[invalid-argument-type]
        warnings=getattr(context, "warnings", None),
    )
    if step is None:
        return []
    stops = stream_flush_stops(context)
    if state is not None:
        state["answered"].add(str(event["tool_call_id"]))
    index = event.get("block_index")
    own = index is None
    if own:
        index = stream_next_index(context) if context is not None else 0
    else:
        stream_advance(context, index)
    payload: dict[str, Any] = {"result": step.pop("result")}
    for key in ("name", "server_name", "signature"):
        if key in step:
            payload[key] = step[key]
    step.pop("signature", None)
    chunks = [
        *stops,
        {"event_type": "step.start", "index": index, "step": step},
        {
            "event_type": "step.delta",
            "index": index,
            "delta": {"type": RESULT_STEP, **payload},
        },
    ]
    if own:
        chunks.append(_stop(index))
    return chunks


def stream_turn_ran(context: Any) -> bool:
    """Whether every call written was an MCP call with its result, and there was one."""
    state = context.metadata.get("_interactions_mcp") if context is not None else None
    if not isinstance(state, dict) or state["plain"] or not state["calls"]:
        return False
    return set(state["calls"]) <= state["answered"]
