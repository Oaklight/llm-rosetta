"""A declared MCP server's tools head the turn it first runs in (#1862 F).

The real API announces a listing as an ``mcp_list_tools`` output item before
anything the turn says or calls (measured 2026-11-30): on a stream,
``output_item.added`` with empty ``tools``, the item's ``in_progress`` and
``completed``, then ``output_item.done`` carrying them; the completed
response lists the item first.  A client that declared MCP never got this
from a converted response before, because the reader of every other format
has no listing to pass through.

The data comes from the pipeline's ``mcp_listings_to_write`` option: which
servers the client declared and the target's plan made native (or expanded),
whose tools were resolved, and which the client's own history does not
already list.
"""

from __future__ import annotations

from typing import Any, cast

from llm_rosetta.converters.llm.open_responses import OpenAIResponsesConverter
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.model import IRResponse
from llm_rosetta.ir.primitives import expand_response

_TOOLS = [
    {
        "name": "read_wiki_structure",
        "description": "List topics",
        "input_schema": {
            "type": "object",
            "properties": {"repoName": {"type": "string"}},
        },
        "annotations": {"read_only": True},
    },
    {"name": "ask", "description": "Ask", "input_schema": {"type": "object"}},
]


def _ir(*content: Any) -> dict[str, Any]:
    return {
        "type": "response",
        "id": "resp_1",
        "model": "m",
        "created": 1,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": list(content)},
                "finish_reason": {"reason": "stop"},
            }
        ],
    }


def _ctx(*entries: dict[str, Any]) -> ConversionContext:
    ctx = ConversionContext()
    if entries:
        ctx.options["mcp_listings_to_write"] = list(entries)
    return ctx


def _owed(server: str = "deepwiki", tools: Any = _TOOLS) -> dict[str, Any]:
    return {"server": server, "tools": tools}


def _body(ir: dict[str, Any], ctx: ConversionContext) -> dict[str, Any]:
    turn = cast(IRResponse, ir)
    return OpenAIResponsesConverter().response_to_provider(turn, context=ctx)


def _stream(ir: dict[str, Any], ctx: ConversionContext) -> list[dict[str, Any]]:
    converter = OpenAIResponsesConverter()
    stream_context = converter.create_stream_context()
    stream_context.options.update(ctx.options)
    out: list[dict[str, Any]] = []
    for event in expand_response(cast(IRResponse, ir)):
        written = converter.stream_response_to_provider(event, stream_context)
        out.extend(written if isinstance(written, list) else [written])
    return out


def _completed(frames: list[dict[str, Any]]) -> dict[str, Any]:
    (done,) = [f for f in frames if f.get("type") == "response.completed"]
    return done["response"]


class TestTheBody:
    def test_the_listing_is_the_first_item(self):
        body = _body(_ir({"type": "text", "text": "hi"}), _ctx(_owed()))
        assert [i["type"] for i in body["output"]] == ["mcp_list_tools", "message"]

    def test_the_item_is_the_shape_the_api_writes(self):
        body = _body(_ir({"type": "text", "text": "hi"}), _ctx(_owed()))
        item = body["output"][0]
        assert item == {
            "type": "mcp_list_tools",
            "id": "mcpl_deepwiki",
            "server_label": "deepwiki",
            "tools": [
                {
                    "name": "read_wiki_structure",
                    "description": "List topics",
                    "input_schema": {
                        "type": "object",
                        "properties": {"repoName": {"type": "string"}},
                    },
                    "annotations": {"read_only": True},
                },
                {
                    "name": "ask",
                    "description": "Ask",
                    "input_schema": {"type": "object"},
                },
            ],
        }

    def test_two_servers_are_listed_in_the_order_given(self):
        ctx = _ctx(_owed("a", []), _owed("b", []))
        body = _body(_ir({"type": "text", "text": "hi"}), ctx)
        labels = [
            i["server_label"] for i in body["output"] if i["type"] == "mcp_list_tools"
        ]
        assert labels == ["a", "b"]

    def test_nothing_is_written_without_the_option(self):
        body = _body(_ir({"type": "text", "text": "hi"}), _ctx())
        assert [i["type"] for i in body["output"]] == ["message"]

    def test_a_tool_read_only_hint_is_written_in_its_one_spelling(self):
        tool = {"name": "t", "input_schema": {}, "annotations": {"readOnlyHint": True}}
        body = _body(_ir({"type": "text", "text": "x"}), _ctx(_owed("s", [tool])))
        assert body["output"][0]["tools"][0]["annotations"] == {"read_only": True}

    def test_a_turn_that_carries_a_listing_part_writes_one_listing(self):
        # A listing part of the turn has no stream event yet, so it is never an
        # item of its own; what the client sees is the one written here.  There
        # is no second item to collide with.
        listing = {
            "type": "mcp_listing",
            "server": "deepwiki",
            "tools": [{"name": "ask", "input_schema": {}}],
        }
        body = _body(_ir(listing, {"type": "text", "text": "hi"}), _ctx(_owed()))
        items = [i for i in body["output"] if i["type"] == "mcp_list_tools"]
        assert len(items) == 1
        assert [t["name"] for t in items[0]["tools"]] == ["read_wiki_structure", "ask"]


class TestTheStream:
    def test_the_events_follow_the_api_order(self):
        frames = _stream(_ir({"type": "text", "text": "hi"}), _ctx(_owed()))
        kinds = [f["type"] for f in frames]
        assert kinds[:6] == [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.mcp_list_tools.in_progress",
            "response.mcp_list_tools.completed",
            "response.output_item.done",
        ]
        assert frames[5]["item"]["type"] == "mcp_list_tools"
        # The listing is the first output index; the message comes after it.
        assert [
            f.get("output_index")
            for f in frames
            if f["type"] == "response.output_item.added"
        ] == [
            0,
            1,
        ]

    def test_the_added_frame_carries_no_tools_yet(self):
        frames = _stream(_ir({"type": "text", "text": "hi"}), _ctx(_owed()))
        (added,) = [
            f
            for f in frames
            if f["type"] == "response.output_item.added"
            and f["item"]["type"] == "mcp_list_tools"
        ]
        assert added["item"]["tools"] == []

    def test_the_done_frame_carries_them(self):
        frames = _stream(_ir({"type": "text", "text": "hi"}), _ctx(_owed()))
        (done,) = [
            f
            for f in frames
            if f["type"] == "response.output_item.done"
            and f["item"]["type"] == "mcp_list_tools"
        ]
        assert [t["name"] for t in done["item"]["tools"]] == [
            "read_wiki_structure",
            "ask",
        ]

    def test_the_completed_response_lists_it_first(self):
        frames = _stream(_ir({"type": "text", "text": "hi"}), _ctx(_owed()))
        assert [i["type"] for i in _completed(frames)["output"]] == [
            "mcp_list_tools",
            "message",
        ]

    def test_nothing_is_written_without_the_option(self):
        frames = _stream(_ir({"type": "text", "text": "hi"}), _ctx())
        assert not [
            f for f in frames if f["type"].startswith("response.mcp_list_tools")
        ]
