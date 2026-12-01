"""A finished Responses body, replayed as the events of a stream.

A streaming client whose request the gateway serves with the MCP loop gets the
answer as a stream even though the loop's steps were whole bodies: the body the
loop built is written out as the events a stream of it would have carried.
(Decision record, #1862 comment 7271795156: the first version buffers, then
replays; it does not stream the model's words live across steps.)

The sequence follows the Responses API: ``response.created`` and
``response.in_progress``, then for each output item ``output_item.added``, the
item's own delta events, and ``output_item.done``, then ``response.completed``
(or ``response.incomplete``) carrying the whole body.  An executed MCP call is
an ``mcp_call`` item with its arguments, its ``response.mcp_call.completed`` or
``.failed``, and its output on the finished item.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from typing import Any


def replay_events(body: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """The events of a stream of ``body``, in order, with sequence numbers."""
    sequence = 0

    def number(event: dict[str, Any]) -> dict[str, Any]:
        nonlocal sequence
        event["sequence_number"] = sequence
        sequence += 1
        return event

    started = {**copy.deepcopy(dict(body)), "status": "in_progress", "output": []}
    started.pop("usage", None)
    yield number({"type": "response.created", "response": started})
    yield number({"type": "response.in_progress", "response": started})
    for index, item in enumerate(body.get("output") or []):
        for event in _item_events(index, copy.deepcopy(item)):
            yield number(event)
    final = (
        "response.incomplete"
        if body.get("status") == "incomplete"
        else "response.completed"
    )
    yield number({"type": final, "response": copy.deepcopy(dict(body))})


def _item_events(index: int, item: dict[str, Any]) -> Iterator[dict[str, Any]]:
    kind = item.get("type")
    item_id = str(item.get("id") or "")
    opened = dict(item)
    if kind == "message":
        opened.update(content=[], status="in_progress")
    elif kind in ("function_call", "mcp_call"):
        opened.update(arguments="", status="in_progress")
        opened.pop("output", None)
        opened.pop("error", None)
    elif kind == "reasoning":
        opened.update(summary=[])
    elif kind == "mcp_list_tools":
        # The API announces a listing with empty tools and fills them in by
        # its ``done`` frame (measured 2026-11-30).
        opened.update(tools=[])
    yield {"type": "response.output_item.added", "output_index": index, "item": opened}
    if kind == "mcp_list_tools":
        for event in ("in_progress", "completed"):
            yield {
                "type": f"response.mcp_list_tools.{event}",
                "item_id": item_id,
                "output_index": index,
            }
    elif kind == "message":
        yield from _message_events(index, item_id, item)
    elif kind in ("function_call", "mcp_call"):
        prefix = (
            "response.function_call_arguments"
            if kind == "function_call"
            else "response.mcp_call_arguments"
        )
        arguments = str(item.get("arguments") or "")
        yield {
            "type": f"{prefix}.delta",
            "item_id": item_id,
            "output_index": index,
            "delta": arguments,
        }
        yield {
            "type": f"{prefix}.done",
            "item_id": item_id,
            "output_index": index,
            "arguments": arguments,
        }
        if kind == "mcp_call":
            outcome = (
                "failed"
                if item.get("error") or item.get("status") == "failed"
                else "completed"
            )
            yield {
                "type": f"response.mcp_call.{outcome}",
                "item_id": item_id,
                "output_index": index,
            }
    yield {"type": "response.output_item.done", "output_index": index, "item": item}


def _message_events(
    index: int, item_id: str, item: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    for content_index, part in enumerate(item.get("content") or []):
        empty = (
            {**part, "text": ""} if part.get("type") == "output_text" else dict(part)
        )
        yield {
            "type": "response.content_part.added",
            "item_id": item_id,
            "output_index": index,
            "content_index": content_index,
            "part": empty,
        }
        if part.get("type") == "output_text":
            text = str(part.get("text") or "")
            for event_type, key in (("delta", "delta"), ("done", "text")):
                yield {
                    "type": f"response.output_text.{event_type}",
                    "item_id": item_id,
                    "output_index": index,
                    "content_index": content_index,
                    key: text,
                }
        yield {
            "type": "response.content_part.done",
            "item_id": item_id,
            "output_index": index,
            "content_index": content_index,
            "part": part,
        }


def replayed(source_provider: str, body: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """The events of a stream of ``body``, in the client's own format.

    A Responses body is replayed by the item-based writer above.  Any other
    format is replayed through its converter: the body is read into the IR,
    rendered as the events a stream of that turn would carry, and written by the
    format's own stream writer, so no second table of stream events exists per
    format (#1862, design note 7295783404).
    """
    from llm_rosetta.api import get_converter_for_provider, resolve_format

    fmt = resolve_format(source_provider)
    if fmt == "open_responses":
        yield from replay_events(body)
        return
    converter = get_converter_for_provider(source_provider)
    yield from converter.replay_response_stream(
        dict(body), options=_REPLAY_OPTIONS.get(fmt, {}) if _shows_mcp(body) else None
    )


#: Options a replay needs so that the stream shows what the body carries.  A
#: generateContent body carries ``toolCall`` parts only when the client asked
#: for them (the loop trimmed the rest), so a replay that carries them is one
#: the client asked to see.
_REPLAY_OPTIONS: dict[str, dict[str, Any]] = {
    "google_generate": {"include_server_side_tool_invocations": True},
}


def _shows_mcp(body: Mapping[str, Any]) -> bool:
    """Whether a response body carries provider-run MCP parts."""
    for candidate in body.get("candidates") or ():
        content = candidate.get("content") if isinstance(candidate, Mapping) else None
        for part in (content or {}).get("parts") or ():
            if isinstance(part, Mapping) and (
                "toolCall" in part or "toolResponse" in part
            ):
                return True
    return False
