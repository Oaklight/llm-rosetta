"""A request whose only tools are MCP servers keeps its ``tool_choice`` (#1862).

``strip_orphaned_tool_config`` removes a ``tool_choice`` when the request has
no tool definitions, a workaround for clients whose compaction dropped them.
A server declaration the target runs itself is not in ``tools``; it is in
``tool_groups``, and the request is not an orphan.  Measured against the
OpenAI Responses API: with the choice stripped, a forced tool of a server went
out unforced and the model picked another one.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from llm_rosetta.ir.tools.orphan_fix import strip_orphaned_tool_config
from llm_rosetta.pipeline import ConversionPipeline

OPENAI = "openai--open_responses"
MCP = {"type": "mcp", "server_label": "wiki", "server_url": "https://m.example"}
LISTING = {
    "wiki": [{"name": "ask", "description": "ask", "input_schema": {"type": "object"}}]
}


def _write(target: str, choice: Any, **tools: Any) -> dict[str, Any]:
    body = {"model": "m", "input": "hi", "tools": [MCP], "tool_choice": choice}
    pipe = ConversionPipeline(
        "open_responses", target, baseline=False, mcp_executor=True
    )
    ir = pipe.read_request(copy.deepcopy(body))
    return pipe.write_request(ir, mcp_listings=LISTING)


class TestAServerTheTargetRuns:
    @pytest.mark.parametrize(
        "choice",
        [
            {"type": "mcp", "server_label": "wiki", "name": "ask"},
            {"type": "mcp", "server_label": "wiki"},
            "required",
        ],
    )
    def test_the_choice_reaches_the_target(self, choice: Any) -> None:
        body = _write(OPENAI, choice)
        assert body["tool_choice"] == choice

    def test_a_request_with_no_tools_at_all_is_still_stripped(self) -> None:
        ir: Any = {"tool_choice": {"mode": "any", "tool_name": ""}}
        assert len(strip_orphaned_tool_config(ir)) == 1
        assert "tool_choice" not in ir

    def test_a_declared_server_the_plan_skipped_does_not_keep_a_choice(self) -> None:
        ir: Any = {
            "tool_choice": {"mode": "any", "tool_name": ""},
            "tool_groups": {"wiki": {"source": {}, "mode": "skipped"}},
        }
        assert len(strip_orphaned_tool_config(ir)) == 1

    def test_an_undecided_server_counts_as_a_tool(self) -> None:
        # A converter used without the pipeline has no plan: written as it is.
        ir: Any = {
            "tool_choice": {"mode": "any", "tool_name": ""},
            "tool_groups": {"wiki": {"source": {}}},
        }
        assert strip_orphaned_tool_config(ir) == []

    def test_a_namespace_group_with_no_tools_is_not_a_server(self) -> None:
        ir: Any = {
            "tool_choice": {"mode": "any", "tool_name": ""},
            "tool_groups": {"geo": {}},
        }
        assert len(strip_orphaned_tool_config(ir)) == 1
