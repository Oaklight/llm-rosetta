"""MCP calls in generateContent: ``toolCall`` / ``toolResponse`` parts and history.

With ``toolConfig.includeServerSideToolInvocations`` set, a call to a tool of a
remote MCP server that Google ran comes back in the candidate as two parts:

* ``{"toolCall": {"id", "toolName": "server:tool", "args"}, "thoughtSignature"}``
* ``{"toolResponse": {"id", "response": {"result", "structured_content",
  "call_tool_result_json"}}, "thoughtSignature"}``

Without the flag the call still runs and the candidate holds only text
(measured, ``tests/fixtures/google_generate_mcp_live.json``).

They read into the IR the way a Responses ``mcp_call`` does: a tool call with
``tool_type: "mcp"`` whose ``tool_group`` is the server (the ``toolName``
prefix), followed inline by a result part of the same type.

Writing, per leg:

* a **response** carries ``toolCall`` / ``toolResponse`` parts like the real
  API, and only when the client asked for them (the flag); otherwise the turn
  is text, since that is what the API answers;
* **history** cannot carry them: replayed as returned they are a 400 (``Tool
  type of tool_call part does not match with tool call context``, and the
  ``toolType`` enum is not documented).  A ``functionCall`` and its
  ``functionResponse`` in the next turn, named ``server:tool`` with the colon,
  are accepted (the underscore spelling is a 400), so history gets that pair.
"""

from __future__ import annotations

import json
from typing import Any, cast

from llm_rosetta.conversion_warnings import DOWNGRADED, report_loss
from llm_rosetta.ir.model.parts import ToolCallPart, ToolResultPart
from llm_rosetta.ir.tools.mcp_call_result import (
    call_tool_result_json,
    read_call_tool_result,
)

#: The request flag that makes Google show the calls it ran.
FLAG_KEYS = ("includeServerSideToolInvocations", "include_server_side_tool_invocations")
#: Where the flag rides the IR request: ``provider_extensions``, stamped by the
#: dialect that read it, so another dialect's writer reports it instead of
#: sending it.
EXTENSION_KEY = "include_server_side_tool_invocations"
#: Where the flag waits in the conversion context for the response leg.
CONTEXT_KEY = "include_server_side_tool_invocations"

SIGNATURE_KEY = "mcp_signature"


def is_mcp_part(part: Any) -> bool:
    """Whether an IR *part* is an MCP call or an MCP result."""
    return (
        isinstance(part, dict)
        and part.get("type") in ("tool_call", "tool_result")
        and part.get("tool_type") == "mcp"
    )


def _split_name(tool_name: str) -> tuple[str, str]:
    """``server:tool`` as ``(server, tool)``; a bare name has no server."""
    server, separator, tool = tool_name.partition(":")
    if separator and server and tool:
        return server, tool
    return "", tool_name


def _keep_signature(ir_part: dict[str, Any], provider_part: dict[str, Any]) -> None:
    signature = provider_part.get("thoughtSignature") or provider_part.get(
        "thought_signature"
    )
    if signature:
        ir_part.setdefault("provider_metadata", {}).setdefault("google", {})[
            SIGNATURE_KEY
        ] = signature


# ==================== Provider -> IR ====================


def read_part(part: Any) -> dict[str, Any] | None:
    """A ``toolCall`` or ``toolResponse`` part as an IR part, else ``None``."""
    if not isinstance(part, dict):
        return None
    call = part.get("toolCall") or part.get("tool_call")
    if isinstance(call, dict):
        return _call_to_ir(call, part)
    response = part.get("toolResponse") or part.get("tool_response")
    if isinstance(response, dict):
        return _result_to_ir(response, part)
    return None


def _call_to_ir(call: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    group, tool = _split_name(str(call.get("toolName") or call.get("tool_name") or ""))
    args = call.get("args")
    ir = cast(
        dict[str, Any],
        ToolCallPart(
            type="tool_call",
            tool_call_id=str(call.get("id") or ""),
            tool_name=tool,
            tool_input=args if isinstance(args, dict) else {},
            tool_type="mcp",
        ),
    )
    if group:
        ir["tool_group"] = group
    _keep_signature(ir, part)
    return ir


def _result_to_ir(response: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    text, is_error = read_call_tool_result(response.get("response"))
    ir = cast(
        dict[str, Any],
        ToolResultPart(
            type="tool_result",
            tool_call_id=str(response.get("id") or ""),
            result=text,
            tool_type="mcp",
        ),
    )
    if is_error:
        ir["is_error"] = True
    _keep_signature(ir, part)
    return ir


# ==================== IR -> provider: response leg ====================


def response_part(part: Any, *, expose: bool) -> dict[str, Any] | None:
    """A ``toolCall`` / ``toolResponse`` part for an IR MCP *part*, or ``None``.

    ``None`` when the client did not ask to see the calls Google runs (*expose*
    false: the API answers text only).
    """
    if not expose:
        return None
    signature = ((part.get("provider_metadata") or {}).get("google") or {}).get(
        SIGNATURE_KEY
    )
    if part["type"] == "tool_call":
        group = part.get("tool_group")
        name = f"{group}:{part['tool_name']}" if group else part["tool_name"]
        out: dict[str, Any] = {
            "toolCall": {
                "id": part["tool_call_id"],
                "toolName": name,
                "args": part.get("tool_input") or {},
            }
        }
    else:
        text = call_tool_result_json(part.get("result", ""), bool(part.get("is_error")))
        out = {
            "toolResponse": {
                "id": part["tool_call_id"],
                "response": {"call_tool_result_json": text},
            }
        }
    if signature:
        out["thoughtSignature"] = signature
    return out


# ==================== IR -> provider: history ====================


def prepare_history(
    messages: list[Any], *, warnings: list[str] | None = None
) -> list[Any]:
    """Rewrite MCP calls as the function pair history can carry.

    Each assistant message with MCP parts becomes the assistant message with
    every call as a function call named ``server:tool`` (a call that names no
    server keeps its name, reported), and a ``tool`` message holding every
    result as a function result whose response is ``{call_tool_result_json}``.
    """
    out: list[Any] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(content, list)
            or not any(is_mcp_part(p) for p in content)
        ):
            out.append(message)
            continue
        kept: list[Any] = []
        results: list[Any] = []
        for part in content:
            if not is_mcp_part(part):
                kept.append(part)
            elif part["type"] == "tool_call":
                kept.append(_as_function_call(part, warnings))
            else:
                results.append(_as_function_result(part, warnings))
        out.append({**message, "content": kept})
        if results:
            out.append({"role": "tool", "content": results})
    return out


def _as_function_call(
    part: dict[str, Any], warnings: list[str] | None
) -> dict[str, Any]:
    group = part.get("tool_group")
    if not group:
        report_loss(
            f"The MCP call {part.get('tool_name')!r} names no server, so its "
            "function name is the bare tool name and Google cannot tell which "
            "server's tool it was",
            code=DOWNGRADED,
            subject=str(part.get("tool_name") or "mcp_call"),
            warnings=warnings,
        )
    name = f"{group}:{part['tool_name']}" if group else part["tool_name"]
    out = {**part, "tool_type": "function", "tool_name": name}
    out.pop("tool_group", None)
    return out


def _as_function_result(
    part: dict[str, Any], warnings: list[str] | None
) -> dict[str, Any]:
    text = call_tool_result_json(
        part.get("result", ""), bool(part.get("is_error")), warnings=warnings
    )
    out = {k: v for k, v in part.items() if k != "is_error"}
    out["tool_type"] = "function"
    out["result"] = json.dumps({"call_tool_result_json": text})
    metadata = dict(out.get("provider_metadata") or {})
    google = dict(metadata.get("google") or {})
    google["response_object"] = True
    out["provider_metadata"] = {**metadata, "google": google}
    return out


# ==================== Streaming ====================


def stream_read_events(
    ir: dict[str, Any], choice_index: int, context: Any
) -> list[Any]:
    """IR stream events of a streamed ``toolCall`` or ``toolResponse`` part.

    Google sends each part whole in its own chunk, so a call is its start and
    one delta with all its arguments, and a result is one event.
    """
    if ir["type"] == "tool_result":
        event: dict[str, Any] = {
            "type": "tool_result",
            "tool_call_id": ir["tool_call_id"],
            "result": ir["result"],
            "tool_type": "mcp",
            "choice_index": choice_index,
        }
        if ir.get("is_error"):
            event["is_error"] = True
        if ir.get("provider_metadata"):
            event["provider_metadata"] = ir["provider_metadata"]
        return [event]
    call_id = ir["tool_call_id"]
    if context is not None:
        context.register_tool_call(
            call_id,
            ir["tool_name"],
            tool_type="mcp",
            provider_metadata=ir.get("provider_metadata"),
        )
    index = context.tool_call_count - 1 if context is not None else 0
    start: dict[str, Any] = {
        "type": "tool_call_start",
        "tool_call_id": call_id,
        "tool_name": ir["tool_name"],
        "choice_index": choice_index,
        "tool_call_index": index,
        "tool_type": "mcp",
    }
    if ir.get("tool_group"):
        start["tool_group"] = ir["tool_group"]
    if ir.get("provider_metadata"):
        start["provider_metadata"] = ir["provider_metadata"]
    args_json = json.dumps(ir.get("tool_input") or {})
    delta: dict[str, Any] = {
        "type": "tool_call_delta",
        "tool_call_id": call_id,
        "arguments_delta": args_json,
        "choice_index": choice_index,
        "tool_call_index": index,
    }
    if context is not None:
        context.append_tool_call_args(call_id, args_json)
    return [start, delta]


def _stream_state(context: Any) -> dict[str, Any]:
    state = context.metadata.get("_google_generate_mcp")
    if not isinstance(state, dict):
        state = {"calls": {}, "args": {}, "emitted": set()}
        context.metadata["_google_generate_mcp"] = state
    return state


def _chunk(part: dict[str, Any], choice_index: int) -> dict[str, Any]:
    return {
        "candidates": [
            {"index": choice_index, "content": {"role": "model", "parts": [part]}}
        ]
    }


def stream_note_call(event: Any, context: Any) -> None:
    """Remember an MCP call that starts; it is written when its arguments are whole."""
    if context is None:
        return
    _stream_state(context)["calls"][event["tool_call_id"]] = {
        "tool_group": event.get("tool_group"),
        "tool_name": event["tool_name"],
        "choice_index": event.get("choice_index", 0),
        "provider_metadata": event.get("provider_metadata"),
    }


def stream_is_call(context: Any, call_id: str) -> bool:
    """Whether *call_id* is an MCP call this stream is writing."""
    return context is not None and call_id in _stream_state(context)["calls"]


def _call_chunks(call_id: str, args: dict[str, Any], context: Any) -> list[Any]:
    state = _stream_state(context)
    if call_id in state["emitted"]:
        return []
    state["emitted"].add(call_id)
    call = state["calls"][call_id]
    part = response_part(
        {
            "type": "tool_call",
            "tool_call_id": call_id,
            "tool_name": call["tool_name"],
            "tool_group": call["tool_group"],
            "tool_input": args,
            "provider_metadata": call["provider_metadata"],
        },
        expose=bool(context.options.get(CONTEXT_KEY)),
    )
    return [_chunk(part, call["choice_index"])] if part else []


def stream_call_delta_chunks(event: Any, context: Any) -> list[Any]:
    """The ``toolCall`` chunk, once the call's argument fragments parse whole."""
    state = _stream_state(context)
    call_id = event["tool_call_id"]
    buffer = state["args"].pop(call_id, "") + (event.get("arguments_delta") or "")
    if not buffer:
        return []
    try:
        args = json.loads(buffer)
    except (ValueError, TypeError):
        state["args"][call_id] = buffer
        return []
    return _call_chunks(call_id, args if isinstance(args, dict) else {}, context)


def stream_result_chunks(event: Any, context: Any) -> list[Any]:
    """The ``toolResponse`` chunk, after the call's own if it was not written yet."""
    call_id = event["tool_call_id"]
    chunks: list[Any] = []
    if context is not None and stream_is_call(context, call_id):
        chunks.extend(_call_chunks(call_id, {}, context))
    part = response_part(
        {
            "type": "tool_result",
            "tool_call_id": call_id,
            "result": event.get("result", ""),
            "is_error": event.get("is_error"),
            "provider_metadata": event.get("provider_metadata"),
        },
        expose=bool(context.options.get(CONTEXT_KEY)) if context is not None else False,
    )
    if part:
        chunks.append(_chunk(part, event.get("choice_index", 0)))
    return chunks
