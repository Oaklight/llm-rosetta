"""A replayed Responses body announces its ``mcp_list_tools`` item (#1862 F).

The gateway's own item-wise replay of a finished Responses body (the loop's
answer to a streaming client) wrote no events for a listing item, so a client
that accumulates by event never saw it.  It is announced the way the API does
it (measured 2026-11-30): ``output_item.added`` with empty ``tools``, the
item's ``in_progress`` and ``completed``, then ``output_item.done`` carrying
the tools.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta_gateway.proxy.mcp_replay import replay_events

_LISTING = {
    "type": "mcp_list_tools",
    "id": "mcpl_wiki",
    "server_label": "wiki",
    "tools": [{"name": "ask", "input_schema": {"type": "object"}}],
}
_CALL = {
    "type": "mcp_call",
    "id": "mcp_1",
    "server_label": "wiki",
    "name": "ask",
    "arguments": "{}",
    "output": "ok",
    "status": "completed",
}


def _body(*items: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": list(items),
    }


def _frames(*items: dict[str, Any]) -> list[dict[str, Any]]:
    return list(replay_events(_body(*items)))


def _of(frames: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [f for f in frames if f["type"] == kind]


class TestTheListingEvents:
    def test_the_item_is_announced_first(self):
        frames = _frames(_LISTING, _CALL)
        assert [f["type"] for f in frames[:6]] == [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.mcp_list_tools.in_progress",
            "response.mcp_list_tools.completed",
            "response.output_item.done",
        ]

    def test_the_added_frame_carries_no_tools(self):
        (added,) = _of(_frames(_LISTING), "response.output_item.added")
        assert added["item"]["tools"] == []
        assert added["output_index"] == 0

    def test_the_done_frame_carries_them(self):
        (done,) = _of(_frames(_LISTING), "response.output_item.done")
        assert done["item"]["tools"] == [
            {"name": "ask", "input_schema": {"type": "object"}}
        ]

    def test_the_item_events_name_the_item(self):
        for kind in (
            "response.mcp_list_tools.in_progress",
            "response.mcp_list_tools.completed",
        ):
            (event,) = _of(_frames(_LISTING), kind)
            assert event["item_id"] == "mcpl_wiki"
            assert event["output_index"] == 0

    def test_the_completed_response_lists_it_first(self):
        frames = _frames(_LISTING, _CALL)
        (completed,) = _of(frames, "response.completed")
        assert [i["type"] for i in completed["response"]["output"]] == [
            "mcp_list_tools",
            "mcp_call",
        ]

    def test_the_call_keeps_its_own_index_after_the_listing(self):
        frames = _frames(_LISTING, _CALL)
        indexes = [
            f["output_index"]
            for f in frames
            if f["type"] == "response.output_item.added"
        ]
        assert indexes == [0, 1]
