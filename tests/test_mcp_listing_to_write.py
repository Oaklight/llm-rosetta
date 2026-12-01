"""Which MCP listings a response owes the client that declared them (#1862 F).

The real API lists a server's tools as the first output item of the turn that
first uses it, and does not list it again once the client's history carries
the item (measured 2026-11-30).  The pipeline decides which servers are owed:
declared, served (native or expanded), tools resolved, and not already listed
in the request's own history.  The Responses writer is the one that can say
it; every other writer ignores the option.
"""

from __future__ import annotations

import copy
from typing import Any

from llm_rosetta.converters.llm.messages import MessagesConverter
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.pipeline import ConversionPipeline

_MCP_TOOL = {
    "type": "mcp",
    "server_label": "wiki",
    "server_url": "https://m.example",
    "require_approval": "never",
}
_REQUEST: dict[str, Any] = {
    "model": "m",
    "input": "hi",
    "tools": [
        {"type": "function", "name": "mine", "parameters": {"type": "object"}},
        _MCP_TOOL,
    ],
}
_LISTING = [
    {
        "name": "ask",
        "description": "ask tool",
        "input_schema": {"type": "object", "required": ["q"]},
    }
]
_LISTING_ITEM = {
    "type": "mcp_list_tools",
    "id": "mcpl_wiki",
    "server_label": "wiki",
    "tools": [{"name": "ask", "input_schema": {"type": "object"}}],
}


def _owed(
    target: str = "anthropic--messages",
    listings: Any = None,
    request: Any = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    pipe = ConversionPipeline("open_responses", target, baseline=False, **kwargs)
    ir = pipe.read_request(copy.deepcopy(request or _REQUEST))
    pipe.write_request(ir, mcp_listings={} if listings is None else listings)
    return pipe.context.options.get("mcp_listings_to_write") or []


class TestWhatIsOwed:
    def test_a_declared_server_with_resolved_tools_is_owed(self):
        owed = _owed(listings={"wiki": _LISTING}, mcp_executor=True)
        assert [e["server"] for e in owed] == ["wiki"]
        assert owed[0]["tools"] == _LISTING

    def test_a_server_the_history_already_lists_is_not_owed(self):
        request = copy.deepcopy(_REQUEST)
        request["input"] = [
            _LISTING_ITEM,
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}],
            },
        ]
        assert (
            _owed(listings={"wiki": _LISTING}, request=request, mcp_executor=True) == []
        )

    def test_an_unresolved_server_is_not_owed(self):
        # No listing: the plan skips the server, so nothing of it runs.
        assert _owed(listings={}, mcp_executor=True) == []

    def test_a_request_without_mcp_declares_nothing(self):
        request = {"model": "m", "input": "hi"}
        assert (
            _owed(listings={"wiki": _LISTING}, request=request, mcp_executor=True) == []
        )

    def test_an_expanded_server_is_not_owed(self):
        # The gateway runs the calls; that response shape is unchanged.
        owed = _owed(
            target="chat_completions", listings={"wiki": _LISTING}, mcp_executor=True
        )
        assert owed == []

    def test_the_stream_context_carries_the_same_data(self):
        pipe = ConversionPipeline(
            "open_responses", "anthropic--messages", baseline=False, mcp_executor=True
        )
        pipe.write_request(
            pipe.read_request(copy.deepcopy(_REQUEST)), mcp_listings={"wiki": _LISTING}
        )
        processor = pipe.create_stream_processor()
        assert processor.source_context.options["mcp_listings_to_write"] == [
            {"server": "wiki", "tools": _LISTING}
        ]


class TestTheBody:
    _MESSAGES = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [
            {
                "type": "mcp_tool_use",
                "id": "tu_1",
                "name": "ask",
                "server_name": "wiki",
                "input": {"q": "x"},
            },
            {
                "type": "mcp_tool_result",
                "tool_use_id": "tu_1",
                "is_error": False,
                "content": [{"type": "text", "text": "answer"}],
            },
            {"type": "text", "text": "done"},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    def _convert(self) -> dict[str, Any]:
        pipe = ConversionPipeline(
            "open_responses", "anthropic--messages", baseline=False, mcp_executor=True
        )
        pipe.write_request(
            pipe.read_request(copy.deepcopy(_REQUEST)), mcp_listings={"wiki": _LISTING}
        )
        return pipe.convert_response(copy.deepcopy(self._MESSAGES))

    def test_the_listing_heads_the_turn_before_the_call(self):
        body = self._convert()
        assert [i["type"] for i in body["output"]] == [
            "mcp_list_tools",
            "mcp_call",
            "message",
        ]

    def test_the_listing_names_the_declared_server(self):
        body = self._convert()
        assert body["output"][0]["server_label"] == "wiki"
        assert [t["name"] for t in body["output"][0]["tools"]] == ["ask"]

    def test_no_declaration_means_no_listing(self):
        pipe = ConversionPipeline(
            "open_responses", "anthropic--messages", baseline=False, mcp_executor=True
        )
        pipe.write_request(
            pipe.read_request({"model": "m", "input": "hi"}), mcp_listings={}
        )
        body = pipe.convert_response(copy.deepcopy(self._MESSAGES))
        assert "mcp_list_tools" not in [i["type"] for i in body["output"]]


class TestOtherWriters:
    def test_a_messages_body_gets_no_listing(self):
        # The option is the pipeline's; only the Responses writer can say it.
        content = [{"type": "text", "text": "hi"}]
        ir: Any = {
            "type": "response",
            "id": "r",
            "model": "m",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": {"reason": "stop"},
                }
            ],
        }
        ctx = ConversionContext()
        ctx.options["mcp_listings_to_write"] = [{"server": "wiki", "tools": _LISTING}]
        body = MessagesConverter().response_to_provider(ir, context=ctx)
        assert [b["type"] for b in body["content"]] == ["text"]
