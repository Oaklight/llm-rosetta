"""An agent's ``mcp_<server>_<tool>`` call name gives back the whole tool (#1862).

The reader cut such a name at its last underscore, so ``mcp_srv_get_weather``
became ``weather``: a different tool, and one a client might declare, so an
agent-side call could be answered as a call to the client's.  The bridge's own
server, ``llm_rosetta_tools``, holds underscores of its own and is told apart
by name.
"""

from __future__ import annotations

import pytest

from llm_rosetta.converters.llm.acp import AcpConverter
from llm_rosetta.converters.llm.acp.tool_ops import (
    BRIDGE_SERVER_NAME,
    AcpToolOps,
    strip_mcp_prefix,
)
from llm_rosetta_gateway.transport.acp.mcp import MCP_SERVER_NAME


class TestTheBridgeNameIsTheTransports:
    def test_core_and_the_transport_name_the_same_server(self):
        assert BRIDGE_SERVER_NAME == MCP_SERVER_NAME


class TestStripMcpPrefix:
    @pytest.mark.parametrize(
        ("wire", "tool"),
        [
            # The tool keeps every underscore it has.
            ("mcp_srv_get_weather", "get_weather"),
            ("mcp_srv_get_current_weather", "get_current_weather"),
            ("mcp__srv__get_weather", "get_weather"),
            ("mcp__srv__get__weather", "get__weather"),
            # The bridge's server has underscores; its tool is what follows it.
            ("mcp_llm_rosetta_tools_get_weather", "get_weather"),
            ("mcp__llm_rosetta_tools__get_weather", "get_weather"),
            ("mcp_llm_rosetta_tools_echo", "echo"),
            # The forms that were already right.
            ("mcp_srv_echo", "echo"),
            ("mcp__srv__echo", "echo"),
        ],
    )
    def test_the_prefix_is_dropped_and_the_tool_is_whole(self, wire, tool):
        assert strip_mcp_prefix(wire) == tool

    @pytest.mark.parametrize(
        "name",
        [
            "mcpish",
            "mcp",
            "mcp_",
            "mcp__",
            "mcp__srv",
            "mcp__srv__",
            "mcp_srv",
            "mcp_srv_",
            "get_weather",
            "read_file",
            "",
        ],
    )
    def test_a_name_that_is_not_the_form_is_returned_unchanged(self, name):
        assert strip_mcp_prefix(name) == name


class TestTheReaders:
    def test_the_body_reader_keeps_an_underscored_tool_whole(self):
        call = AcpToolOps.p_tool_call_to_ir(
            {"name": "mcp_llm_rosetta_tools_get_weather", "toolCallId": "c1"}
        )

        assert call["tool_name"] == "get_weather"
        assert call["tool_call_id"] == "c1"

    def test_the_title_is_stripped_the_same_way(self):
        call = AcpToolOps.p_tool_call_to_ir(
            {"title": "mcp__srv__get_weather", "toolCallId": "c1"}
        )

        assert call["tool_name"] == "get_weather"

    def test_the_stream_reader_agrees_with_the_body_reader(self):
        events = AcpConverter()._tool_call_events(
            {"name": "mcp_llm_rosetta_tools_get_weather", "toolCallId": "c1"}
        )

        (start,) = [e for e in events if e["type"] == "tool_call_start"]
        assert start["tool_name"] == "get_weather"

    def test_an_unknown_servers_tool_keeps_its_underscores(self):
        """``mcp_other_weather_v2`` is the tool ``weather_v2`` of ``other``.

        The old cut made it ``v2``.
        """
        call = AcpToolOps.p_tool_call_to_ir(
            {"name": "mcp_other_weather_v2", "toolCallId": "c1"}
        )

        assert call["tool_name"] == "weather_v2"
