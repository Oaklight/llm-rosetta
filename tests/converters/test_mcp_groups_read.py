"""Reading MCP server declarations into ``IRRequest.tool_groups`` (#1862).

Each of the four wire shapes ends in the same entry: the group name is the key,
``source`` is the server, every credential is a ``Secret``.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest

from llm_rosetta.ir.model import Secret
from llm_rosetta.pipeline import ConversionPipeline


def _read(source: str, body: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
    pipe = ConversionPipeline(source, "chat_completions", baseline=False)
    ir = pipe.read_request(copy.deepcopy(body))
    return ir, list(pipe.warnings)


def _responses(*tools: dict[str, Any]) -> dict[str, Any]:
    return {"model": "m", "input": "hi", "tools": list(tools)}


def _messages(servers: list[Any], tools: list[Any] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "m",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "hi"}],
        "mcp_servers": servers,
    }
    if tools is not None:
        body["tools"] = tools
    return body


def _read_ir(source: str, body: dict[str, Any]) -> dict[str, Any]:
    pipe = ConversionPipeline(source, "chat_completions", baseline=False)
    return pipe.read_request(copy.deepcopy(body))


class TestOpenResponses:
    def test_every_field(self) -> None:
        ir = _read_ir(
            "open_responses",
            _responses(
                {
                    "type": "mcp",
                    "server_label": "wiki",
                    "server_url": "https://m.example/mcp",
                    "server_description": "a wiki",
                    "authorization": "tok-1",
                    "headers": {"X-Key": "hv-1"},
                    "allowed_tools": {"tool_names": ["a", "b"], "read_only": True},
                    "require_approval": {
                        "never": {"tool_names": ["a"]},
                        "always": {"tool_names": ["b"]},
                    },
                    "defer_loading": True,
                }
            ),
        )
        group = ir["tool_groups"]["wiki"]
        assert group["description"] == "a wiki"
        src = group["source"]
        assert src["origin"] == {"kind": "url", "value": "https://m.example/mcp"}
        assert src["auth"]["token"].reveal() == "tok-1"
        assert src["auth"]["headers"]["X-Key"].reveal() == "hv-1"
        assert src["allowed_tools"] == ["a", "b"]
        assert src["read_only"] is True
        assert src["approval"] == {"default": "always", "never": ["a"], "always": ["b"]}
        assert src["defer_loading"] is True
        assert "tools" not in ir

    @pytest.mark.parametrize("kind", ["connector_id", "tunnel_id"])
    def test_an_origin_without_a_url_keeps_its_kind(self, kind: str) -> None:
        ir = _read_ir(
            "open_responses",
            _responses({"type": "mcp", "server_label": "s", kind: "id-1"}),
        )
        assert ir["tool_groups"]["s"]["source"]["origin"] == {
            "kind": kind,
            "value": "id-1",
        }

    @pytest.mark.parametrize(
        "value,expected",
        [
            (None, {"default": "always"}),  # absent: OpenAI's default is explicit
            ("always", {"default": "always"}),
            ("never", {"default": "never"}),
        ],
    )
    def test_approval_has_three_states_and_absent_is_always(
        self, value: Any, expected: dict[str, Any]
    ) -> None:
        tool: dict[str, Any] = {
            "type": "mcp",
            "server_label": "s",
            "server_url": "https://m",
        }
        if value is not None:
            tool["require_approval"] = value
        ir = _read_ir("open_responses", _responses(tool))
        assert ir["tool_groups"]["s"]["source"]["approval"] == expected

    def test_a_server_beside_a_function_leaves_the_function(self) -> None:
        ir = _read_ir(
            "open_responses",
            _responses(
                {"type": "mcp", "server_label": "s", "server_url": "https://m"},
                {"type": "function", "name": "f", "parameters": {"type": "object"}},
            ),
        )
        assert [t["name"] for t in ir["tools"]] == ["f"]

    def test_a_second_server_under_one_label_is_dropped_by_name_only(self) -> None:
        ir, warnings = _read(
            "open_responses",
            _responses(
                {
                    "type": "mcp",
                    "server_label": "s",
                    "server_url": "https://first.example/p?k=SECRET",
                },
                {
                    "type": "mcp",
                    "server_label": "s",
                    "server_url": "https://second.example/p?k=SECRET",
                },
            ),
        )
        assert ir["tool_groups"]["s"]["source"]["origin"]["value"].startswith(
            "https://first"
        )
        texts = [str(w) for w in warnings]
        assert any("'s'" in t and w.code == "dropped" for t, w in zip(texts, warnings))
        assert not any("SECRET" in t or "second.example" in t for t in texts)

    def test_a_server_with_no_origin_is_dropped_with_a_warning(self) -> None:
        ir, warnings = _read(
            "open_responses", _responses({"type": "mcp", "server_label": "s"})
        )
        assert "tool_groups" not in ir
        assert any(w.subject == "s" for w in warnings)


class TestMessages:
    SERVER = {
        "type": "url",
        "url": "https://m.example/sse",
        "name": "ex",
        "authorization_token": "tok-2",
    }

    def test_the_server_and_its_toolset_are_one_declaration(self) -> None:
        ir = _read_ir(
            "messages",
            _messages(
                [self.SERVER],
                [
                    {
                        "type": "mcp_toolset",
                        "mcp_server_name": "ex",
                        "default_config": {"defer_loading": True},
                    },
                    {"name": "f", "input_schema": {"type": "object"}},
                ],
            ),
        )
        src = ir["tool_groups"]["ex"]["source"]
        assert src["origin"] == {"kind": "url", "value": "https://m.example/sse"}
        assert src["auth"]["token"].reveal() == "tok-2"
        assert src["defer_loading"] is True
        assert [t["name"] for t in ir["tools"]] == ["f"]

    def test_a_disabled_default_with_enabled_configs_is_an_allow_list(self) -> None:
        ir = _read_ir(
            "messages",
            _messages(
                [self.SERVER],
                [
                    {
                        "type": "mcp_toolset",
                        "mcp_server_name": "ex",
                        "default_config": {"enabled": False},
                        "configs": {
                            "a": {"enabled": True},
                            "b": {"defer_loading": True},
                        },
                    }
                ],
            ),
        )
        assert ir["tool_groups"]["ex"]["source"]["allowed_tools"] == ["a"]

    def test_an_enabled_default_with_disabled_configs_is_a_deny_list(self) -> None:
        ir = _read_ir(
            "messages",
            _messages(
                [self.SERVER],
                [
                    {
                        "type": "mcp_toolset",
                        "mcp_server_name": "ex",
                        "configs": {"a": {"enabled": False}, "b": {"enabled": True}},
                    }
                ],
            ),
        )
        src = ir["tool_groups"]["ex"]["source"]
        assert src["denied_tools"] == ["a"]
        assert "allowed_tools" not in src

    def test_per_tool_defer_loading_and_cache_control_are_reported_dropped(
        self,
    ) -> None:
        _, warnings = _read(
            "messages",
            _messages(
                [self.SERVER],
                [
                    {
                        "type": "mcp_toolset",
                        "mcp_server_name": "ex",
                        "cache_control": {"type": "ephemeral"},
                        "configs": {"a": {"defer_loading": True}},
                    }
                ],
            ),
        )
        texts = " ".join(str(w) for w in warnings)
        assert "defer_loading" in texts and "cache_control" in texts

    def test_anthropic_has_no_approval_concept_so_the_key_is_absent(self) -> None:
        ir = _read_ir("messages", _messages([self.SERVER]))
        assert "approval" not in ir["tool_groups"]["ex"]["source"]

    def test_a_toolset_for_an_undeclared_server_stays_in_the_tools(self) -> None:
        ir = _read_ir(
            "messages",
            _messages([], [{"type": "mcp_toolset", "mcp_server_name": "nope"}]),
        )
        assert "tool_groups" not in ir


class TestInteractions:
    def test_every_field(self) -> None:
        ir = _read_ir(
            "google_interactions",
            {
                "model": "m",
                "input": "hi",
                "tools": [
                    {
                        "type": "mcp_server",
                        "name": "ex",
                        "url": "https://m.example",
                        "headers": {"Authorization": "Bearer hv-3"},
                        "credential": "cred-3",
                        "allowed_tools": {"mode": "auto", "tools": ["a"]},
                        "defer_loading": False,
                    }
                ],
            },
        )
        src = ir["tool_groups"]["ex"]["source"]
        assert src["auth"]["headers"]["Authorization"].reveal() == "Bearer hv-3"
        assert src["auth"]["credential_id"].reveal() == "cred-3"
        assert src["allowed_tools"] == ["a"]
        assert src["defer_loading"] is False
        assert "approval" not in src


class TestGoogleGenerate:
    def test_transport_options_are_kept(self) -> None:
        ir = _read_ir(
            "google_generate",
            {
                "model": "m",
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "tools": [
                    {
                        "mcpServers": [
                            {
                                "name": "s",
                                "streamableHttpTransport": {
                                    "url": "https://m.example",
                                    "headers": {"K": "hv-4"},
                                    "timeout": "5s",
                                    "terminateOnClose": True,
                                },
                            }
                        ]
                    }
                ],
            },
        )
        src = ir["tool_groups"]["s"]["source"]
        assert src["auth"]["headers"]["K"].reveal() == "hv-4"
        assert src["transport"] == {"timeout": "5s", "terminate_on_close": True}


class TestNothingShowsASecret:
    BODY = _responses(
        {
            "type": "mcp",
            "server_label": "s",
            "server_url": "https://m",
            "authorization": "tok-5",
            "headers": {"K": "hv-5"},
        }
    )

    def test_the_ir_prints_redacted_and_refuses_json(self) -> None:
        ir = _read_ir("open_responses", self.BODY)
        assert "tok-5" not in repr(ir) and "hv-5" not in repr(ir)
        with pytest.raises(TypeError):
            json.dumps(ir)
        assert isinstance(ir["tool_groups"]["s"]["source"]["auth"]["token"], Secret)

    def test_the_gateway_request_log_prints_it_redacted(self) -> None:
        import io

        from llm_rosetta_gateway.observability import logging as gw_logging

        ir = _read_ir("open_responses", self.BODY)
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = gw_logging._logger
        previous = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            gw_logging.log_request(
                ir, label="ORIGINAL REQUEST", show_full=True, sanitize=False
            )
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous)
        logged = stream.getvalue()
        assert "<redacted>" in logged
        assert "tok-5" not in logged and "hv-5" not in logged

    def test_a_dropped_declaration_warning_names_the_server_only(self) -> None:
        pipe = ConversionPipeline("open_responses", "messages", baseline=False)
        pipe.convert_request(copy.deepcopy(self.BODY))
        text = " ".join(str(w) for w in pipe.warnings)
        assert "'s'" in text and "not written" in text
        assert "tok-5" not in text and "hv-5" not in text and "https://m" not in text
