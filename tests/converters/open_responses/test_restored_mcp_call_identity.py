"""A function call restored as an ``mcp_call`` keeps the call id as its identity.

The gateway reads the upstream's ``function_call`` (item id ``fc_…``, call id
``call_…``), marks it MCP and writes it back as an ``mcp_call`` whose ``id`` is
the call id, which is what the executor and the replayed history key on.  The
preserve-mode restore of per-item metadata is by position and used to put the
captured ``fc_`` item id on the rewritten item, so the replay named the call by
its item id and the upstream answered 400 "No tool output found for function
call call_…" (#1862).
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.converters.llm.open_responses.converter import (
    OpenResponsesConverter,
)
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.passes import restore_mcp_calls
from llm_rosetta.ir.passes.tool_names import iter_tool_call_parts

_CALL = {
    "type": "function_call",
    "id": "fc_item",
    "call_id": "call_1",
    "name": "read_wiki_structure",
    "arguments": "{}",
    "status": "completed",
}


def _body(*items: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "m",
        "status": "completed",
        "output": list(items),
    }


def _round_trip(*, as_mcp: bool) -> list[dict[str, Any]]:
    converter = OpenResponsesConverter()
    context = ConversionContext(options={"metadata_mode": "preserve"})
    ir: Any = converter.response_from_provider(_body(dict(_CALL)), context=context)
    if as_mcp:
        for part in iter_tool_call_parts(ir):
            part["tool_group"] = "deepwiki"
        restore_mcp_calls(ir, {"deepwiki"})
    return converter.response_to_provider(ir, context=context)["output"]


class TestRestoredMcpCall:
    def test_the_mcp_call_is_named_by_the_call_id(self) -> None:
        (item,) = _round_trip(as_mcp=True)
        assert item["type"] == "mcp_call"
        assert item["id"] == "call_1"

    def test_a_function_call_keeps_the_item_id_it_came_with(self) -> None:
        (item,) = _round_trip(as_mcp=False)
        assert item["type"] == "function_call"
        assert item["id"] == "fc_item"
        assert item["call_id"] == "call_1"
