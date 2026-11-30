"""How a target gets each MCP server a request declares (#1862).

``plan_mcp_groups`` marks a server native or expanded.  Expansion turns its
resolved tools into function members of the group and stays off until the
executor exists; until then an expanded server is reported as not written.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from llm_rosetta.pipeline import ConversionPipeline, mcp_plan
from llm_rosetta.pipeline.mcp_plan import gated_tools, member_tools, plan_mcp_groups

OPENAI = "openai--open_responses"


def _listing(*names: str, read_only: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    return [
        {
            "name": n,
            "description": f"{n} tool",
            "input_schema": {"type": "object", "required": ["q"]},
            **({"annotations": {"read_only": True}} if n in read_only else {}),
        }
        for n in names
    ]


def _server(**decl: Any) -> dict[str, Any]:
    return {"source": {"origin": {"kind": "url", "value": "https://m.example"}, **decl}}


class TestGatedTools:
    def test_no_approval_concept_gates_nothing(self) -> None:
        assert gated_tools(None, ["a", "b"]) == set()

    @pytest.mark.parametrize(
        "approval,expected",
        [
            ({"default": "always"}, {"a", "b"}),
            ({"default": "never"}, set()),
            ({"default": "always", "never": ["a"]}, {"b"}),
            ({"default": "never", "always": ["b"]}, {"b"}),
            ({"default": "always", "always": ["a"], "never": ["a"]}, {"a", "b"}),
        ],
    )
    def test_the_states(self, approval: dict[str, Any], expected: set[str]) -> None:
        assert gated_tools(approval, ["a", "b"]) == expected

    def test_a_tool_list_that_is_empty_has_nothing_to_gate(self) -> None:
        assert gated_tools({"default": "always"}, []) == set()

    def test_unknown_tools_under_a_default_of_asking_are_all_gated(self) -> None:
        assert gated_tools({"default": "always"}, None) is None
        assert gated_tools({"default": "never"}, None) == set()
        assert gated_tools({"default": "never", "always": ["x"]}, None) is None


class TestMembers:
    DECL: dict[str, Any] = {"origin": {"kind": "url", "value": "https://m"}}

    def test_a_member_is_a_function_of_the_group(self) -> None:
        (m,) = member_tools("wiki", self.DECL, _listing("ask"))
        assert m["type"] == "function" and m["name"] == "ask"
        assert m["tool_group"] == "wiki"
        assert m["parameters"]["required"] == ["q"] and m["required_parameters"] == [
            "q"
        ]
        assert m["metadata"] == {"mcp_server": "wiki"}

    def test_the_filters_select_members_and_cannot_widen(self) -> None:
        listing = _listing("a", "b", "c", read_only=("a", "b"))
        names = lambda decl: [m["name"] for m in member_tools("s", decl, listing)]  # noqa: E731
        assert names({**self.DECL, "allowed_tools": ["a", "c"]}) == ["a", "c"]
        assert names({**self.DECL, "denied_tools": ["b"]}) == ["a", "c"]
        assert names({**self.DECL, "read_only": True}) == ["a", "b"]
        assert names({**self.DECL, "allowed_tools": ["a", "c"], "read_only": True}) == [
            "a"
        ]
        assert names({**self.DECL, "allowed_tools": ["a"], "denied_tools": ["a"]}) == []


def _groups(**server: Any) -> dict[str, Any]:
    return {"tool_groups": {"wiki": _server(**server)}}


class TestTheModeTable:
    @pytest.mark.parametrize(
        "support,approval,mode",
        [
            ("approval", {"default": "always"}, "native"),
            ("approval", None, "native"),
            ("native", None, "native"),
            ("native", {"default": "never"}, "native"),
            ("native", {"default": "always"}, "expanded"),
            ("none", None, "expanded"),
            ("none", {"default": "never"}, "expanded"),
            ("none", {"default": "always"}, "expanded"),
        ],
    )
    def test_the_table(
        self, monkeypatch: pytest.MonkeyPatch, support: str, approval: Any, mode: str
    ) -> None:
        monkeypatch.setattr(mcp_plan, "MCP_EXPANSION_ENABLED", True)
        ir = _groups(**({"approval": approval} if approval else {}))
        plan = plan_mcp_groups(ir, support=support, listings={"wiki": _listing("ask")})
        assert ir["tool_groups"]["wiki"]["mode"] == mode
        assert plan.native == ({"wiki"} if mode == "native" else set())
        assert plan.expanded == ({"wiki"} if mode == "expanded" else set())

    @pytest.mark.parametrize("kind", ["connector_id", "tunnel_id"])
    def test_an_origin_without_a_url_is_never_expanded(
        self, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        monkeypatch.setattr(mcp_plan, "MCP_EXPANSION_ENABLED", True)
        ir = {
            "tool_groups": {"s": {"source": {"origin": {"kind": kind, "value": "x"}}}}
        }
        plan_mcp_groups(ir, support="approval", listings={})
        assert ir["tool_groups"]["s"]["mode"] == "native"
        ir = {
            "tool_groups": {"s": {"source": {"origin": {"kind": kind, "value": "x"}}}}
        }
        plan_mcp_groups(ir, support="none", listings={})
        assert "mode" not in ir["tool_groups"]["s"]

    def test_expansion_is_off_by_default_so_nothing_is_decided(self) -> None:
        ir = _groups()
        plan = plan_mcp_groups(ir, support="none", listings={"wiki": _listing("ask")})
        assert "mode" not in ir["tool_groups"]["wiki"] and "tools" not in ir
        assert plan.expanded == set()

    def test_a_server_with_no_listing_cannot_be_expanded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mcp_plan, "MCP_EXPANSION_ENABLED", True)
        ir = _groups()
        plan_mcp_groups(ir, support="none", listings={})
        assert "mode" not in ir["tool_groups"]["wiki"]

    def test_the_gated_set_is_planned_for_the_servers_that_have_one(self) -> None:
        ir = _groups(approval={"default": "always", "never": ["a"]})
        plan = plan_mcp_groups(
            ir, support="approval", listings={"wiki": _listing("a", "b")}
        )
        assert plan.gated == {"wiki": {"b"}}

    def test_a_server_with_a_zero_tool_listing_expands_to_no_members(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Resolved and empty is not unresolved."""
        monkeypatch.setattr(mcp_plan, "MCP_EXPANSION_ENABLED", True)
        ir = _groups()
        plan_mcp_groups(ir, support="none", listings={"wiki": []})
        assert ir["tool_groups"]["wiki"]["mode"] == "expanded"
        assert ir.get("tools", []) == []


REQUEST: dict[str, Any] = {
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
}


def _convert(target: str, listings: Any, **kw: Any) -> tuple[dict[str, Any], Any]:
    pipe = ConversionPipeline("open_responses", target, baseline=False, **kw)
    ir = pipe.read_request(copy.deepcopy(REQUEST))
    return pipe.write_request(ir, mcp_listings=listings), pipe


class TestThroughThePipeline:
    def test_an_approval_target_gets_the_declaration_and_no_members(self) -> None:
        body, pipe = _convert(OPENAI, {"wiki": _listing("ask")})
        assert [t["type"] for t in body["tools"]] == ["function", "mcp"]
        assert pipe.context.options["mcp_gated"] == {"wiki": set()}

    def test_with_expansion_off_a_target_without_mcp_reports_the_server(self) -> None:
        body, pipe = _convert("chat_completions", {"wiki": _listing("ask")})
        assert [t["function"]["name"] for t in body["tools"]] == ["mine"]
        assert any("not written" in str(w) for w in pipe.warnings)

    def test_with_expansion_on_the_members_are_tools_and_nothing_is_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mcp_plan, "MCP_EXPANSION_ENABLED", True)
        body, pipe = _convert("chat_completions", {"wiki": _listing("ask", "write")})
        names = [t["function"]["name"] for t in body["tools"]]
        assert names[0] == "mine" and len(names) == 3
        assert any("ask" in n for n in names) and any("write" in n for n in names)
        assert not any("not written" in str(w) for w in pipe.warnings)

    def test_an_expanded_server_is_not_written_by_the_openai_writer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A native-capable shim whose server needs approval it cannot ask for."""
        monkeypatch.setattr(mcp_plan, "MCP_EXPANSION_ENABLED", True)
        ir_group = _server(approval={"default": "always"})
        ir = {"tool_groups": {"wiki": ir_group}}
        plan_mcp_groups(ir, support="native", listings={"wiki": _listing("ask")})
        assert ir["tool_groups"]["wiki"]["mode"] == "expanded"
        from llm_rosetta.converters.llm.open_responses.mcp_write import write_mcp_groups

        groups: Any = ir["tool_groups"]
        assert write_mcp_groups(groups) == []

    def test_a_group_the_plan_left_undecided_is_not_written_natively(self) -> None:
        """Approval needed, the shim can only run it, expansion off: not written."""
        from llm_rosetta.converters.llm.open_responses.converter import (
            OpenResponsesConverter,
        )
        from llm_rosetta.converters.base.context import ConversionContext

        ctx = ConversionContext()
        ctx.options["mcp_support"] = "native"
        ctx.options["mcp_gated"] = {"wiki": {"ask"}}
        assert not OpenResponsesConverter()._writes_mcp_group(ctx, _server())
        # A converter used without the pipeline has no plan: written as it is.
        bare = ConversionContext()
        bare.options["mcp_support"] = "native"
        assert OpenResponsesConverter()._writes_mcp_group(bare, _server())
