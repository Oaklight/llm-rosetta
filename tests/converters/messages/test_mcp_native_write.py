"""A native MCP declaration written for an Anthropic upstream (#1862).

The connector takes ``mcp_servers`` plus one ``mcp_toolset`` tool per server,
and every MCP shape needs ``anthropic-beta: mcp-client-2025-11-20`` (measured
2026-12-01), which the writer asks for through the conversion context.
"""

from __future__ import annotations

from typing import Any

import pytest

from llm_rosetta.api import ConversionPipeline
from llm_rosetta.converters.llm.messages.mcp_decl import (
    MCP_BETA,
    write_mcp_groups,
)
from llm_rosetta.ir.model import Secret


def _group(**decl: Any) -> dict[str, Any]:
    return {
        "wiki": {
            "source": {
                "origin": {"kind": "url", "value": "https://m.example/mcp"},
                **decl,
            }
        }
    }


class TestWriteGroups:
    def test_a_url_server_is_a_server_entry_and_a_toolset(self) -> None:
        servers, toolsets = write_mcp_groups(_group())  # type: ignore[arg-type]
        assert servers == [
            {"type": "url", "url": "https://m.example/mcp", "name": "wiki"}
        ]
        assert toolsets == [{"type": "mcp_toolset", "mcp_server_name": "wiki"}]

    def test_the_token_is_revealed_on_the_way_out(self) -> None:
        servers, _ = write_mcp_groups(_group(auth={"token": Secret("sk-tool")}))  # type: ignore[arg-type]
        assert servers[0]["authorization_token"] == "sk-tool"

    def test_an_allow_list_disables_everything_else(self) -> None:
        _, (toolset,) = write_mcp_groups(_group(allowed_tools=["a", "b"]))  # type: ignore[arg-type]
        assert toolset["default_config"] == {"enabled": False}
        assert toolset["configs"] == {"a": {"enabled": True}, "b": {"enabled": True}}

    def test_a_deny_list_disables_those_tools(self) -> None:
        _, (toolset,) = write_mcp_groups(_group(denied_tools=["x"]))  # type: ignore[arg-type]
        assert toolset["configs"] == {"x": {"enabled": False}}
        assert "default_config" not in toolset

    def test_a_denied_tool_is_not_enabled_by_the_allow_list(self) -> None:
        _, (toolset,) = write_mcp_groups(
            _group(allowed_tools=["a", "b"], denied_tools=["b"])  # type: ignore[arg-type]
        )
        assert toolset["configs"] == {"a": {"enabled": True}}

    def test_a_server_without_a_url_is_reported_and_dropped(self) -> None:
        groups: Any = {
            "c": {"source": {"origin": {"kind": "connector_id", "value": "x"}}}
        }
        assert write_mcp_groups(groups) == ([], [])

    def test_read_only_is_reported_as_widened(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger="llm_rosetta"):
            write_mcp_groups(_group(read_only=True))  # type: ignore[arg-type]
        assert any("read-only" in r.getMessage() for r in caplog.records)


def _request(*, tools: bool = True) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "claude-haiku-4-5",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "hi"}],
    }
    if tools:
        body["mcp_servers"] = [
            {"type": "url", "url": "https://m.example/mcp", "name": "wiki"}
        ]
        body["tools"] = [{"type": "mcp_toolset", "mcp_server_name": "wiki"}]
    return body


class TestThePipeline:
    def test_a_native_target_gets_the_connector_shape_and_asks_for_the_beta(
        self,
    ) -> None:
        pipe = ConversionPipeline(
            "messages", "messages", target_shim="anthropic--messages", baseline=False
        )
        out = pipe.convert_request(_request())
        assert out["mcp_servers"] == [
            {"type": "url", "url": "https://m.example/mcp", "name": "wiki"}
        ]
        assert {"type": "mcp_toolset", "mcp_server_name": "wiki"} in out["tools"]
        assert pipe.required_upstream_headers == {"anthropic-beta": [MCP_BETA]}

    def test_a_request_without_mcp_asks_for_nothing(self) -> None:
        pipe = ConversionPipeline(
            "messages", "messages", target_shim="anthropic--messages", baseline=False
        )
        pipe.convert_request(_request(tools=False))
        assert pipe.required_upstream_headers == {}

    def test_a_history_pair_asks_for_the_beta_too(self) -> None:
        body = _request(tools=False)
        body["messages"] = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "mcp_tool_use",
                        "id": "mcptoolu_1",
                        "name": "ask",
                        "server_name": "wiki",
                        "input": {},
                    },
                    {
                        "type": "mcp_tool_result",
                        "tool_use_id": "mcptoolu_1",
                        "is_error": False,
                        "content": [{"type": "text", "text": "ans"}],
                    },
                    {"type": "text", "text": "done"},
                ],
            },
            {"role": "user", "content": "more"},
        ]
        pipe = ConversionPipeline(
            "messages", "messages", target_shim="anthropic--messages", baseline=False
        )
        pipe.convert_request(body)
        assert pipe.required_upstream_headers == {"anthropic-beta": [MCP_BETA]}

    def test_a_target_without_the_shim_is_expanded_and_asks_for_nothing(self) -> None:
        pipe = ConversionPipeline("messages", "messages", baseline=False)
        out = pipe.convert_request(_request())
        assert "mcp_servers" not in out
        assert pipe.required_upstream_headers == {}
