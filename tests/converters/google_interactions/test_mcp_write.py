"""Writing an MCP server declaration as an Interactions ``mcp_server`` tool (#1862).

The Interactions API runs an ``mcp_server`` tool itself (measured live, see
``tests/fixtures/google_interactions_mcp_live.json``: the declaration written
here was answered with ``mcp_server_tool_call`` and ``mcp_server_tool_result``
steps, no beta header needed).  Only a shim that declares ``tools.mcp`` gets
the server written; the shim of this dialect declares it after that run.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.conversion_warnings import DROPPED, WIDENED, WarningSink, recording_to
from llm_rosetta.converters.llm.google_interactions.mcp_write import write_mcp_groups
from llm_rosetta.ir.model import Secret
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.shims import get_shim

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "google_interactions_mcp_live.json"
    ).read_text(encoding="utf-8")
)
_WRITTEN: dict[str, Any] = _LIVE["request"]["tools"][0]
_SHIM = "google--google_interactions"


def _group(**source: Any) -> dict[str, Any]:
    return {
        "ex": {
            "source": {
                "origin": {"kind": "url", "value": "https://m.example/mcp"},
                **source,
            }
        }
    }


def _responses(**tool: Any) -> dict[str, Any]:
    base = {
        "type": "mcp",
        "server_label": "deepwiki",
        "server_url": "https://mcp.deepwiki.com/mcp",
        "require_approval": "never",
    }
    return {"model": "m", "input": "hi", "tools": [{**base, **tool}]}


class TestTheShim:
    def test_the_interactions_shim_declares_native_mcp(self):
        shim = get_shim(_SHIM)

        assert shim is not None and shim.tools.mcp == "native"


class TestTheWriter:
    def test_a_url_server_is_a_name_and_a_url(self):
        (tool,) = write_mcp_groups(_group())

        assert tool == {
            "type": "mcp_server",
            "name": "ex",
            "url": "https://m.example/mcp",
        }

    def test_the_declaration_the_live_api_accepted_is_what_is_written(self):
        pipe = ConversionPipeline("open_responses", _SHIM, baseline=False)

        out = pipe.convert_request(_responses())

        assert out["tools"] == [_WRITTEN]
        assert list(pipe.warnings) == []

    def test_headers_a_token_and_a_credential_are_written_in_the_clear(self):
        (tool,) = write_mcp_groups(
            _group(
                auth={
                    "headers": {"X-Key": Secret("k1")},
                    "token": Secret("tok"),
                    "credential_id": Secret("cred-1"),
                }
            )
        )

        assert tool["headers"] == {"X-Key": "k1", "Authorization": "Bearer tok"}
        assert tool["credential"] == "cred-1"

    def test_an_explicit_authorization_header_wins_over_the_token(self):
        (tool,) = write_mcp_groups(
            _group(
                auth={
                    "headers": {"Authorization": Secret("Basic x")},
                    "token": Secret("t"),
                }
            )
        )

        assert tool["headers"] == {"Authorization": "Basic x"}

    def test_an_allow_list_is_written_as_the_modes_tool_list(self):
        (tool,) = write_mcp_groups(_group(allowed_tools=["a", "b"], defer_loading=True))

        assert tool["allowed_tools"] == {"mode": "auto", "tools": ["a", "b"]}
        assert tool["defer_loading"] is True

    def test_an_expanded_group_is_not_written(self):
        groups = _group()
        groups["ex"]["mode"] = "expanded"

        assert write_mcp_groups(groups) == []


class TestWhatTheWireCannotCarry:
    @staticmethod
    def _write(groups: dict[str, Any]) -> tuple[list[dict[str, Any]], WarningSink]:
        sink = WarningSink()
        with recording_to(sink):
            tools = write_mcp_groups(groups)
        return tools, sink

    def test_a_name_with_a_hyphen_is_not_written(self):
        groups = {"my-server": _group()["ex"]}

        tools, sink = self._write(groups)

        assert tools == []
        assert [(w.code, w.subject) for w in sink] == [(DROPPED, "my-server")]

    @pytest.mark.parametrize("kind", ["connector_id", "tunnel_id"])
    def test_an_origin_that_is_not_a_url_is_not_written(self, kind):
        groups = {"ex": {"source": {"origin": {"kind": kind, "value": "x"}}}}

        tools, sink = self._write(groups)

        assert tools == []
        assert [w.code for w in sink] == [DROPPED]

    def test_denied_tools_widen_and_are_reported(self):
        tools, sink = self._write(_group(denied_tools=["rm"]))

        assert "allowed_tools" not in tools[0]
        assert [w.code for w in sink] == [WIDENED]

    def test_a_read_only_filter_widens_and_is_reported(self):
        _, sink = self._write(_group(read_only=True))

        assert [w.code for w in sink] == [WIDENED]

    def test_transport_options_are_dropped_and_reported(self):
        _, sink = self._write(_group(transport={"timeout": 5}))

        assert [w.code for w in sink] == [DROPPED]


class TestThroughThePipeline:
    def test_a_target_without_the_declaration_says_the_server_was_not_written(self):
        pipe = ConversionPipeline(
            "open_responses", "google_interactions", baseline=False
        )

        out = pipe.convert_request(_responses())

        assert "tools" not in out
        assert any("not written" in str(w) for w in pipe.warnings)

    def test_a_hyphenated_server_is_reported_through_the_pipeline(self):
        pipe = ConversionPipeline("open_responses", _SHIM, baseline=False)

        out = pipe.convert_request(_responses(server_label="my-server"))

        assert "tools" not in out
        assert [w.subject for w in pipe.warnings if w.code == DROPPED] == ["my-server"]

    def test_an_interactions_declaration_round_trips(self):
        body = {
            "model": "m",
            "input": "hi",
            "tools": [
                {
                    "type": "mcp_server",
                    "name": "ex",
                    "url": "https://m.example/mcp",
                    "headers": {"X-Key": "k1"},
                    "allowed_tools": {"mode": "auto", "tools": ["echo"]},
                }
            ],
        }
        pipe = ConversionPipeline(
            "google_interactions", "google_interactions", baseline=False
        )
        pipe.convert_request(copy.deepcopy(body))
        pipe = ConversionPipeline("google_interactions", _SHIM, baseline=False)

        out = pipe.convert_request(copy.deepcopy(body))

        assert out["tools"] == body["tools"]


class TestAConverterAlone:
    """Without a pipeline there is no plan: the shim's declaration decides."""

    @staticmethod
    def _write(options: dict[str, Any]) -> dict[str, Any]:
        from llm_rosetta.converters.llm.google_interactions import (
            GoogleInteractionsConverter,
        )
        from llm_rosetta.ir.context import ConversionContext

        context = ConversionContext()
        context.options.update(options)
        ir: Any = {
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "tool_groups": _group(),
        }
        out, _ = GoogleInteractionsConverter().request_to_provider(ir, context=context)
        return out

    def test_a_target_that_does_not_declare_mcp_gets_no_server(self):
        assert "tools" not in self._write({})

    def test_a_target_that_declares_it_gets_the_server(self):
        out = self._write({"mcp_support": "native"})

        assert out["tools"] == [
            {"type": "mcp_server", "name": "ex", "url": "https://m.example/mcp"}
        ]
