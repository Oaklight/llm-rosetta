"""Writing an MCP server declaration to an OpenAI Responses upstream (#1862).

The declaration is the IR's ``tool_groups`` entry, whichever format it was read
from.  Only a shim that declares ``tools.mcp`` gets it; every other target says
the server was not written.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from llm_rosetta.converters.base.errors import ConversionError
from llm_rosetta.pipeline import ConversionPipeline

OPENAI = "openai--open_responses"
TOKEN = "fake-oai-token"
HEADER = "fake-oai-header"


def _responses(**tool: Any) -> dict[str, Any]:
    base = {
        "type": "mcp",
        "server_label": "wiki",
        "server_url": "https://m.example/mcp",
    }
    return {"model": "m", "input": "hi", "tools": [{**base, **tool}]}


def _convert(
    source: str, body: dict[str, Any], target: str = OPENAI, **kwargs: Any
) -> tuple[dict[str, Any], ConversionPipeline]:
    pipe = ConversionPipeline(source, target, baseline=False, **kwargs)
    return pipe.convert_request(copy.deepcopy(body)), pipe


def _mcp_tools(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [t for t in body.get("tools", []) if t.get("type") == "mcp"]


class TestTheShimDecidesWhetherItIsWritten:
    def test_an_approval_shim_gets_the_declaration(self) -> None:
        body, pipe = _convert("open_responses", _responses())
        (tool,) = _mcp_tools(body)
        assert tool["server_label"] == "wiki"
        assert tool["server_url"] == "https://m.example/mcp"
        assert not [w for w in pipe.warnings if "not written" in str(w)]

    @pytest.mark.parametrize("target", ["open_responses", "chat_completions"])
    def test_an_undeclared_target_says_it_was_not_written(self, target: str) -> None:
        body, pipe = _convert("open_responses", _responses(), target)
        assert _mcp_tools(body) == []
        assert [str(w) for w in pipe.warnings if w.subject == "wiki"]
        assert any("not written" in str(w) for w in pipe.warnings)

    def test_the_declaration_comes_after_the_plain_tools(self) -> None:
        request = _responses()
        request["tools"].insert(
            0, {"type": "function", "name": "f", "parameters": {"type": "object"}}
        )
        body, _ = _convert("open_responses", request)
        assert [t["type"] for t in body["tools"]] == ["function", "mcp"]


class TestFields:
    def test_every_field_round_trips(self) -> None:
        request = _responses(
            server_description="a wiki",
            authorization=TOKEN,
            headers={"X-Key": HEADER},
            allowed_tools={"tool_names": ["a", "b"], "read_only": True},
            require_approval={
                "never": {"tool_names": ["a"]},
                "always": {"tool_names": ["b"]},
            },
            defer_loading=True,
        )
        body, _ = _convert("open_responses", request)
        (tool,) = _mcp_tools(body)
        assert tool == {
            "type": "mcp",
            "server_label": "wiki",
            "server_url": "https://m.example/mcp",
            "server_description": "a wiki",
            "authorization": TOKEN,
            "headers": {"X-Key": HEADER},
            "allowed_tools": {"read_only": True, "tool_names": ["a", "b"]},
            "require_approval": {
                "always": {"tool_names": ["b"]},
                "never": {"tool_names": ["a"]},
            },
            "defer_loading": True,
        }

    @pytest.mark.parametrize("kind", ["connector_id", "tunnel_id"])
    def test_an_origin_without_a_url_is_written_back(self, kind: str) -> None:
        request = {
            "model": "m",
            "input": "hi",
            "tools": [{"type": "mcp", "server_label": "s", kind: "id-9"}],
        }
        body, _ = _convert("open_responses", request)
        (tool,) = _mcp_tools(body)
        assert tool[kind] == "id-9" and "server_url" not in tool

    def test_a_name_list_stays_a_list(self) -> None:
        body, _ = _convert("open_responses", _responses(allowed_tools=["a"]))
        assert _mcp_tools(body)[0]["allowed_tools"] == ["a"]


class TestApproval:
    @pytest.mark.parametrize(
        "value,expected",
        [(None, "always"), ("always", "always"), ("never", "never")],
    )
    def test_the_openai_states_round_trip(self, value: Any, expected: str) -> None:
        extra = {} if value is None else {"require_approval": value}
        body, _ = _convert("open_responses", _responses(**extra))
        assert _mcp_tools(body)[0]["require_approval"] == expected

    def test_a_source_with_no_approval_concept_is_written_never(self) -> None:
        """Anthropic has none: OpenAI must not wait for an answer nobody can give."""
        request = {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "mcp_servers": [{"type": "url", "url": "https://m.example", "name": "ex"}],
            "tools": [{"type": "mcp_toolset", "mcp_server_name": "ex"}],
        }
        body, _ = _convert("messages", request)
        assert _mcp_tools(body)[0]["require_approval"] == "never"

    def test_a_never_default_beside_an_always_list_is_reported(self) -> None:
        from llm_rosetta.converters.llm.open_responses.mcp_write import write_mcp_groups
        from llm_rosetta.conversion_warnings import WarningSink, recording_to

        groups: Any = {
            "s": {
                "source": {
                    "origin": {"kind": "url", "value": "https://m"},
                    "approval": {"default": "never", "always": ["x"]},
                }
            }
        }
        sink = WarningSink()
        with recording_to(sink):
            (tool,) = write_mcp_groups(groups)
        assert tool["require_approval"] == {"always": {"tool_names": ["x"]}}
        assert [w.code for w in sink] == ["downgraded"]


class TestWhatThisWireCannotSay:
    def test_a_deny_list_is_widening_and_refused_by_default(self) -> None:
        request = {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "mcp_servers": [{"type": "url", "url": "https://m.example", "name": "ex"}],
            "tools": [
                {
                    "type": "mcp_toolset",
                    "mcp_server_name": "ex",
                    "configs": {"danger": {"enabled": False}},
                }
            ],
        }
        with pytest.raises(ConversionError, match="allow_permission_widening"):
            _convert("messages", request)
        body, pipe = _convert("messages", request, allow_permission_widening=True)
        assert "allowed_tools" not in _mcp_tools(body)[0]
        assert [w.code for w in pipe.warnings if w.subject == "ex"] == ["widened"]

    def test_a_google_credential_id_and_transport_options_are_dropped(self) -> None:
        request = {
            "model": "m",
            "input": "hi",
            "tools": [
                {
                    "type": "mcp_server",
                    "name": "ex",
                    "url": "https://m.example",
                    "credential": "cred-1",
                }
            ],
        }
        body, pipe = _convert("google_interactions", request)
        assert "cred-1" not in json.dumps(body)
        assert any("credential id" in str(w) for w in pipe.warnings)

        request = {
            "model": "m",
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [
                {
                    "mcpServers": [
                        {
                            "name": "s",
                            "streamableHttpTransport": {
                                "url": "https://m.example",
                                "timeout": "5s",
                            },
                        }
                    ]
                }
            ],
        }
        _, pipe = _convert("google_generate", request)
        assert any("transport options" in str(w) for w in pipe.warnings)


class TestSecrets:
    def test_the_credential_reaches_the_wire_and_nothing_else(self) -> None:
        request = _responses(authorization=TOKEN, headers={"X-Key": HEADER})
        body, pipe = _convert("open_responses", request)
        assert _mcp_tools(body)[0]["authorization"] == TOKEN
        texts = " ".join(str(w) for w in pipe.warnings)
        assert TOKEN not in texts and HEADER not in texts
        assert TOKEN not in repr(pipe.ir_request) and HEADER not in repr(
            pipe.ir_request
        )


_DENY_REQUEST: dict[str, Any] = {
    "model": "m",
    "max_tokens": 10,
    "messages": [{"role": "user", "content": "hi"}],
    "mcp_servers": [{"type": "url", "url": "https://m.example", "name": "ex"}],
    "tools": [
        {
            "type": "mcp_toolset",
            "mcp_server_name": "ex",
            "configs": {"danger": {"enabled": False}},
        }
    ],
}


def _listing(*names: str) -> list[dict[str, Any]]:
    return [{"name": n, "input_schema": {"type": "object"}} for n in names]


class TestAResolvedListing:
    """With the server's tools known, a deny list is an allow list."""

    def _write(self, listing: Any) -> tuple[dict[str, Any], ConversionPipeline]:
        pipe = ConversionPipeline("messages", OPENAI, baseline=False)
        ir = pipe.read_request(copy.deepcopy(_DENY_REQUEST))
        body = pipe.write_request(ir, mcp_listings=listing)
        return body, pipe

    def test_the_denial_is_written_as_the_allow_list_it_amounts_to(self) -> None:
        body, pipe = self._write({"ex": _listing("safe", "danger", "other")})
        assert _mcp_tools(body)[0]["allowed_tools"] == ["safe", "other"]
        assert not [w for w in pipe.warnings if w.code == "widened"]

    def test_an_unresolved_server_cannot_be_compiled_and_is_widening(self) -> None:
        with pytest.raises(ConversionError, match="allow_permission_widening"):
            self._write(None)

    def test_a_resolved_server_with_no_tools_is_not_an_unresolved_one(self) -> None:
        """Zero listed tools: the allow list is empty, and nothing is widened."""
        body, pipe = self._write({"ex": []})
        assert _mcp_tools(body)[0]["allowed_tools"] == []
        assert not [w for w in pipe.warnings if w.code == "widened"]

    def test_the_group_is_marked_resolved_only_when_a_listing_came(self) -> None:
        pipe = ConversionPipeline("messages", OPENAI, baseline=False)
        ir = pipe.read_request(copy.deepcopy(_DENY_REQUEST))
        pipe.write_request(ir, mcp_listings={"ex": []})
        assert ir["tool_groups"]["ex"]["resolved"] is True

        pipe = ConversionPipeline("messages", OPENAI, baseline=False)
        ir = pipe.read_request(copy.deepcopy(_DENY_REQUEST))
        with pytest.raises(ConversionError):
            pipe.write_request(ir)
        assert "resolved" not in ir["tool_groups"]["ex"]

    def test_the_allow_list_is_intersected_with_the_listing(self) -> None:
        request = copy.deepcopy(_DENY_REQUEST)
        request["tools"][0]["default_config"] = {"enabled": False}
        request["tools"][0]["configs"] = {
            "a": {"enabled": True},
            "b": {"enabled": True},
        }
        pipe = ConversionPipeline("messages", OPENAI, baseline=False)
        ir = pipe.read_request(request)
        ir["tool_groups"]["ex"]["source"]["denied_tools"] = ["b"]
        body = pipe.write_request(ir, mcp_listings={"ex": _listing("a", "b", "c")})
        assert _mcp_tools(body)[0]["allowed_tools"] == ["a"]
