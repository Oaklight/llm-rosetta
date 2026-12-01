"""A ``tool_choice`` that names an MCP server (#1862).

The Responses wire forces one tool of a server, or any tool of it, with
``{"type":"mcp","server_label":S,"name":N}`` (``name`` nullable).  The IR keeps
that as ``(tool_name, tool_group)`` and the pipeline spells it for the target
once it knows how the server is carried: written back for a target that runs
the server, a member's own name or an allow-list for a target that got the
members as functions.  The live API facts these tests encode were measured
against the OpenAI Responses API (see the PR).
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from llm_rosetta.conversion_warnings import WIDENED
from llm_rosetta.converters.base.errors import ConversionError
from llm_rosetta.converters.llm.open_responses.tool_ops import OpenResponsesToolOps
from llm_rosetta.ir.passes import (
    apply_upstream_tool_names,
    build_tool_name_map,
    qualify_tool_names,
)
from llm_rosetta.contracts.shim import ProviderShim, ToolsConfig
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.shims.provider_shim import register_shim, unregister_shim

OPENAI = "openai--open_responses"


def _listing(*names: str) -> list[dict[str, Any]]:
    return [
        {"name": n, "description": n, "input_schema": {"type": "object"}} for n in names
    ]


def _request(choice: Any) -> dict[str, Any]:
    return {
        "model": "m",
        "input": "hi",
        "tools": [
            {"type": "function", "name": "mine", "parameters": {"type": "object"}},
            {
                "type": "mcp",
                "server_label": "wiki",
                "server_url": "https://m.example",
                "require_approval": "never",
            },
        ],
        "tool_choice": choice,
    }


def _convert(
    target: str,
    choice: Any,
    listing: Any = None,
    request: Any = None,
    **options: Any,
) -> tuple[dict[str, Any], ConversionPipeline]:
    pipe = ConversionPipeline(
        "open_responses", target, baseline=False, mcp_executor=True, **options
    )
    ir = pipe.read_request(copy.deepcopy(request or _request(choice)))
    listing = {"wiki": _listing("ask", "write")} if listing is None else listing
    return pipe.write_request(ir, mcp_listings=listing), pipe


def _widened(pipe: ConversionPipeline) -> list[str]:
    return [str(w) for w in pipe.warnings if w.code == WIDENED]


class TestReadingTheMcpForm:
    def test_a_named_tool_is_a_tool_of_the_group(self) -> None:
        choice = OpenResponsesToolOps.p_tool_choice_to_ir(
            {"type": "mcp", "server_label": "wiki", "name": "ask"}
        )
        assert choice == {"mode": "tool", "tool_name": "ask", "tool_group": "wiki"}

    @pytest.mark.parametrize("wire", [{"name": None}, {}, {"name": ""}])
    def test_no_name_is_some_tool_of_the_group(self, wire: dict[str, Any]) -> None:
        choice = OpenResponsesToolOps.p_tool_choice_to_ir(
            {"type": "mcp", "server_label": "wiki", **wire}
        )
        assert choice == {"mode": "any", "tool_name": "", "tool_group": "wiki"}

    def test_no_server_label_is_widened_and_says_so(self) -> None:
        sink: list[Any] = []
        choice = OpenResponsesToolOps.p_tool_choice_to_ir(
            {"type": "mcp", "name": "ask"}, warnings=sink
        )
        assert choice == {"mode": "any", "tool_name": ""}
        assert [w.code for w in sink] == [WIDENED]

    def test_a_declared_server_keeps_the_group(self) -> None:
        pipe = ConversionPipeline("open_responses", OPENAI, baseline=False)
        ir = pipe.read_request(
            _request({"type": "mcp", "server_label": "wiki", "name": "ask"})
        )
        assert ir["tool_choice"]["tool_group"] == "wiki"
        assert not _widened(pipe)

    def test_an_undeclared_server_is_widened_to_any_and_says_so(self) -> None:
        request = _request({"type": "mcp", "server_label": "ghost", "name": "ask"})
        pipe = ConversionPipeline("open_responses", OPENAI, baseline=False)
        ir = pipe.read_request(request)
        assert ir["tool_choice"] == {"mode": "any", "tool_name": ""}
        (message,) = _widened(pipe)
        assert "'ghost'" in message and "does not declare" in message


class TestAServerTheTargetRuns:
    def test_a_named_tool_is_written_back_as_the_mcp_form(self) -> None:
        body, pipe = _convert(
            OPENAI, {"type": "mcp", "server_label": "wiki", "name": "ask"}
        )
        assert body["tool_choice"] == {
            "type": "mcp",
            "server_label": "wiki",
            "name": "ask",
        }
        assert not _widened(pipe)

    def test_any_tool_of_the_server_names_the_server_only(self) -> None:
        body, _ = _convert(OPENAI, {"type": "mcp", "server_label": "wiki"})
        assert body["tool_choice"] == {"type": "mcp", "server_label": "wiki"}


class TestAServerTheGatewayExpands:
    def test_a_named_tool_is_forced_by_the_members_name_on_chat(self) -> None:
        body, pipe = _convert(
            "chat_completions",
            {"type": "mcp", "server_label": "wiki", "name": "write"},
        )
        forced = body["tool_choice"]["function"]["name"]
        assert "write" in forced
        assert forced in [t["function"]["name"] for t in body["tools"]]
        assert not _widened(pipe)

    def test_any_tool_of_the_server_is_an_allow_list_of_its_members_on_chat(
        self,
    ) -> None:
        body, pipe = _convert(
            "chat_completions", {"type": "mcp", "server_label": "wiki"}
        )
        allowed = body["tool_choice"]["allowed_tools"]
        assert allowed["mode"] == "required"
        names = [t["function"]["name"] for t in allowed["tools"]]
        assert len(names) == 2 and "mine" not in names
        assert not _widened(pipe)

    def test_any_tool_of_the_server_is_widened_where_there_is_no_allow_list(
        self,
    ) -> None:
        body, pipe = _convert(
            "messages",
            {"type": "mcp", "server_label": "wiki"},
            allow_permission_widening=True,
        )
        assert body["tool_choice"] == {"type": "any"}
        assert any("allowed_tools" in m for m in _widened(pipe))

    def test_the_widening_is_refused_unless_the_provider_allows_it(self) -> None:
        with pytest.raises(ConversionError, match="more freedom"):
            _convert("messages", {"type": "mcp", "server_label": "wiki"})

    def test_any_tool_of_the_server_is_an_allow_list_of_its_members_on_responses(
        self,
    ) -> None:
        # ``support: none`` makes the Responses writer expand the server too.
        pipe = ConversionPipeline(
            "open_responses", "open_responses", baseline=False, mcp_executor=True
        )
        ir = pipe.read_request(_request({"type": "mcp", "server_label": "wiki"}))
        body = pipe.write_request(ir, mcp_listings={"wiki": _listing("ask", "write")})
        choice = body["tool_choice"]
        assert choice["type"] == "allowed_tools" and choice["mode"] == "required"
        names = [t["name"] for t in choice["tools"]]
        assert len(names) == 2 and "mine" not in names
        assert set(names) <= {t["name"] for t in body["tools"]}

    def test_a_server_with_no_tool_left_is_widened_to_any(self) -> None:
        body, pipe = _convert(
            "chat_completions",
            {"type": "mcp", "server_label": "wiki"},
            listing={"wiki": []},
            allow_permission_widening=True,
        )
        assert body["tool_choice"] == "required"
        assert any("has no tool to call" in m for m in _widened(pipe))

    def test_no_group_field_reaches_a_target_that_cannot_state_it(self) -> None:
        body, _ = _convert(
            "messages", {"type": "mcp", "server_label": "wiki", "name": "ask"}
        )
        assert body["tool_choice"]["type"] == "tool"
        assert "tool_group" not in str(body)


def _flat_ir(choice: dict[str, Any], *, source: bool) -> dict[str, Any]:
    """Two groups that each declare ``ask``, so the bare name is ambiguous."""
    group: dict[str, Any] = {"mode": "expanded"}
    if source:
        group["source"] = {"origin": {"kind": "url", "value": "https://m"}}
    return {
        "tool_groups": {"a": dict(group), "b": dict(group)},
        "tools": [
            {"type": "function", "name": "ask", "tool_group": "a", "parameters": {}},
            {"type": "function", "name": "ask", "tool_group": "b", "parameters": {}},
        ],
        "tool_choice": choice,
    }


class TestThePassThatSpellsIt:
    def _spell(self, ir: dict[str, Any], *, carries_groups: bool = False) -> list[Any]:
        warnings: list[Any] = []
        ir = qualify_tool_names(ir, warnings=warnings, carries_groups=carries_groups)
        apply_upstream_tool_names(
            ir,
            name_map=build_tool_name_map(ir),
            warnings=warnings,
            carries_groups=carries_groups,
        )
        self.ir = ir
        return warnings

    def test_the_group_picks_among_equal_bare_names(self) -> None:
        for group in ("a", "b"):
            warnings = self._spell(
                _flat_ir(
                    {"mode": "tool", "tool_name": "ask", "tool_group": group},
                    source=True,
                )
            )
            forced = self.ir["tool_choice"]["tool_name"]
            by_group = {t["tool_group"]: t["name"] for t in self.ir["tools"]}
            assert forced == by_group[group] and by_group["a"] != by_group["b"]
            assert "tool_group" not in self.ir["tool_choice"]
            assert not [w for w in warnings if getattr(w, "code", None) == WIDENED]

    def test_some_tool_of_a_group_lists_only_that_groups_members(self) -> None:
        self._spell(
            _flat_ir({"mode": "any", "tool_name": "", "tool_group": "b"}, source=True)
        )
        choice = self.ir["tool_choice"]
        (member,) = [t["name"] for t in self.ir["tools"] if t["tool_group"] == "b"]
        assert choice["mode"] == "any"
        assert choice["allowed_tools"] == [{"name": member}]
        assert "tool_group" not in choice

    def test_a_server_the_target_runs_keeps_the_field_for_the_writer(self) -> None:
        ir = _flat_ir({"mode": "any", "tool_name": "", "tool_group": "a"}, source=True)
        ir["tool_groups"]["a"]["mode"] = "native"
        self._spell(ir)
        assert self.ir["tool_choice"]["tool_group"] == "a"
        assert "allowed_tools" not in self.ir["tool_choice"]

    @pytest.mark.parametrize(
        "choice",
        [
            {"mode": "tool", "tool_name": "ask", "tool_group": "a"},
            {"mode": "any", "tool_name": "", "tool_group": "a"},
        ],
    )
    def test_a_container_the_target_carries_cannot_be_named_and_is_widened(
        self, choice: dict[str, Any]
    ) -> None:
        # Measured against OpenAI Responses: a tool inside a ``namespace`` is
        # refused by a bare function name, a ``namespace`` key and a
        # ``namespace`` choice alike.
        warnings = self._spell(
            _flat_ir(dict(choice), source=False), carries_groups=True
        )
        assert self.ir["tool_choice"] == {"mode": "any", "tool_name": ""}
        (loss,) = [w for w in warnings if getattr(w, "code", None) == WIDENED]
        assert "'a'" in str(loss) and "container" in str(loss)

    def test_a_skipped_server_is_widened(self) -> None:
        ir = _flat_ir(
            {"mode": "tool", "tool_name": "ask", "tool_group": "a"}, source=True
        )
        ir["tool_groups"]["a"]["mode"] = "skipped"
        warnings = self._spell(ir)
        assert self.ir["tool_choice"] == {"mode": "any", "tool_name": ""}
        assert [w for w in warnings if getattr(w, "code", None) == WIDENED]


class TestANamespaceThroughThePipeline:
    NAME = "test-choice-groups"

    @pytest.fixture(autouse=True)
    def _shim(self):
        register_shim(
            ProviderShim(
                name=self.NAME,
                format="open_responses",
                tools=ToolsConfig(tool_groups=True),
            )
        )
        yield
        unregister_shim(self.NAME)

    def _write(self, target: str, **options: Any) -> tuple[dict[str, Any], Any]:
        request = {
            "model": "m",
            "input": "hi",
            "tools": [
                {
                    "type": "namespace",
                    "name": "geo",
                    "description": "geo",
                    "tools": [
                        {"type": "function", "name": "weather", "parameters": {}}
                    ],
                }
            ],
        }
        pipe = ConversionPipeline("open_responses", target, baseline=False, **options)
        ir = pipe.read_request(request)
        ir["tool_choice"] = {
            "mode": "tool",
            "tool_name": "weather",
            "tool_group": "geo",
        }
        return pipe.write_request(ir), pipe

    def test_a_target_that_carries_the_container_gets_any_and_a_loss(self) -> None:
        body, pipe = self._write(self.NAME, allow_permission_widening=True)
        assert body["tools"][0]["type"] == "namespace"
        assert body["tool_choice"] == "required"
        assert any("container 'geo'" in m for m in _widened(pipe))

    def test_the_widening_is_refused_by_default(self) -> None:
        with pytest.raises(ConversionError, match="more freedom"):
            self._write(self.NAME)

    def test_a_flat_target_forces_the_member_by_its_name(self) -> None:
        body, pipe = self._write("chat_completions")
        assert body["tool_choice"]["function"]["name"] == "weather"
        assert not _widened(pipe)


class TestNoFalseAlarm:
    def test_a_native_servers_tool_is_not_reported_as_undeclared(self) -> None:
        # The target lists the server's tools itself, so the name is not among
        # the tools this request sends.
        _, pipe = _convert(
            OPENAI, {"type": "mcp", "server_label": "wiki", "name": "ask"}
        )
        assert not [w for w in pipe.warnings if "not among the tools" in str(w)]
