"""How a target gets each MCP server a request declares (#1862).

``plan_mcp_groups`` marks a server native, expanded or skipped.  Expansion turns
its resolved tools into function members of the group; a server the gateway
cannot yet serve (a streaming request, one that needs approval, one whose tools
are unresolved) is skipped and reported by name with the reason.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from llm_rosetta.pipeline import ConversionPipeline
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


def _plan(
    support: str,
    listing: Any = ...,
    stream: bool = False,
    executor: bool = True,
    **server: Any,
):
    ir: dict[str, Any] = _groups(**server)
    if stream:
        ir["stream"] = {"enabled": True}
    listings = {"wiki": _listing("ask")} if listing is ... else listing
    return ir, plan_mcp_groups(
        ir, support=support, listings=listings, executor=executor
    )


class TestTheModeTable:
    @pytest.mark.parametrize(
        "support,approval,mode",
        [
            ("approval", {"default": "always"}, "native"),
            ("approval", None, "native"),
            ("native", None, "native"),
            ("native", {"default": "never"}, "native"),
            # The target cannot ask, so approval is needed: the gateway expands
            # the server and holds its calls for the client's approval (#1862 E2).
            ("native", {"default": "always"}, "expanded"),
            ("none", None, "expanded"),
            ("none", {"default": "never"}, "expanded"),
            ("none", {"default": "always"}, "expanded"),
        ],
    )
    def test_the_table(self, support: str, approval: Any, mode: str) -> None:
        ir, plan = _plan(support, **({"approval": approval} if approval else {}))
        assert ir["tool_groups"]["wiki"]["mode"] == mode
        assert plan.native == ({"wiki"} if mode == "native" else set())
        assert plan.expanded == ({"wiki"} if mode == "expanded" else set())
        assert set(plan.skipped) == ({"wiki"} if mode == "skipped" else set())

    @pytest.mark.parametrize("kind", ["connector_id", "tunnel_id"])
    def test_an_origin_without_a_url_is_never_expanded(self, kind: str) -> None:
        group = {"source": {"origin": {"kind": kind, "value": "x"}}}
        ir = {"tool_groups": {"s": dict(group)}}
        plan_mcp_groups(ir, support="approval", listings={})
        assert ir["tool_groups"]["s"]["mode"] == "native"
        ir = {"tool_groups": {"s": dict(group)}}
        plan = plan_mcp_groups(ir, support="none", listings={}, executor=True)
        assert ir["tool_groups"]["s"]["mode"] == "skipped"
        assert "not resolved" in plan.skipped["s"]

    def test_nothing_is_expanded_where_nothing_runs_the_calls(self) -> None:
        ir, plan = _plan("none", executor=False)
        assert ir["tool_groups"]["wiki"]["mode"] == "skipped" and "tools" not in ir
        assert "nothing here runs the calls" in plan.skipped["wiki"]

    def test_a_streaming_request_is_expanded_too(self) -> None:
        # Flipped (#1862 E1b-3): it was skipped until the loop could answer a
        # stream.  The loop's steps are whole bodies and the answer is replayed.
        ir, plan = _plan("none", stream=True)
        assert ir["tool_groups"]["wiki"]["mode"] == "expanded"
        assert plan.expanded == {"wiki"} and not plan.skipped

    def test_a_request_that_asks_for_no_stream_is_expanded(self) -> None:
        ir = _groups()
        ir["stream"] = {"enabled": False}
        plan_mcp_groups(
            ir, support="none", listings={"wiki": _listing("ask")}, executor=True
        )
        assert ir["tool_groups"]["wiki"]["mode"] == "expanded"

    def test_a_server_with_no_listing_cannot_be_expanded(self) -> None:
        ir, plan = _plan("none", listing={})
        assert ir["tool_groups"]["wiki"]["mode"] == "skipped"
        assert "not resolved" in plan.skipped["wiki"]

    def test_the_gated_set_is_planned_for_the_servers_that_have_one(self) -> None:
        ir = _groups(approval={"default": "always", "never": ["a"]})
        plan = plan_mcp_groups(
            ir, support="approval", listings={"wiki": _listing("a", "b")}
        )
        assert plan.gated == {"wiki": {"b"}}

    def test_a_server_with_a_zero_tool_listing_expands_to_no_members(self) -> None:
        """Resolved and empty is not unresolved."""
        ir, _ = _plan("none", listing={"wiki": []})
        assert ir["tool_groups"]["wiki"]["mode"] == "expanded"
        assert ir.get("tools", []) == []

    def test_an_ungated_and_a_gated_server_both_expand_and_only_one_is_gated(
        self,
    ) -> None:
        ir: Any = {
            "tool_groups": {
                "free": _server(approval={"default": "never"}),
                "asks": _server(approval={"default": "always"}),
            }
        }
        plan = plan_mcp_groups(
            ir,
            support="none",
            listings={"free": _listing("a"), "asks": _listing("b")},
            executor=True,
        )
        # Flipped (#1862 E2): the gated server was skipped until interception.
        assert plan.expanded == {"free", "asks"} and not plan.skipped
        assert [t["name"] for t in ir["tools"]] == ["a", "b"]
        assert plan.gated == {"free": set(), "asks": {"b"}}

    def test_a_skipped_server_is_reported_by_name_with_the_reason(self) -> None:
        from llm_rosetta.conversion_warnings import WarningSink

        sink = WarningSink()
        ir = _groups(approval={"default": "always"})
        plan_mcp_groups(
            ir,
            support="none",
            listings={},  # unresolved: the reason is no longer approval
            warnings=sink,
            executor=True,
        )
        (w,) = sink
        assert w.code == "dropped" and w.subject == "wiki"
        assert "'wiki'" in str(w) and "not resolved" in str(w)

    def test_the_opt_out_does_not_ask_and_says_so_as_widened(self) -> None:
        from llm_rosetta.conversion_warnings import WarningSink

        sink = WarningSink()
        ir = _groups(approval={"default": "always"})
        plan = plan_mcp_groups(
            ir,
            support="none",
            listings={"wiki": _listing("a")},
            warnings=sink,
            executor=True,
            enforce_approval=False,
        )
        assert plan.gated == {"wiki": set()} and plan.expanded == {"wiki"}
        (w,) = sink
        assert w.code == "widened" and w.subject == "wiki"

    def test_enforcement_is_on_unless_the_opt_out_is_given(self) -> None:
        ir = _groups(approval={"default": "always"})
        plan = plan_mcp_groups(
            ir, support="none", listings={"wiki": _listing("a")}, executor=True
        )
        assert plan.gated == {"wiki": {"a"}}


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


def _convert(
    target: str, listings: Any, request: Any = None
) -> tuple[dict[str, Any], Any]:
    pipe = ConversionPipeline(
        "open_responses", target, baseline=False, mcp_executor=True
    )
    ir = pipe.read_request(copy.deepcopy(request or REQUEST))
    return pipe.write_request(ir, mcp_listings=listings), pipe


class TestThroughThePipeline:
    def test_an_approval_target_gets_the_declaration_and_no_members(self) -> None:
        body, pipe = _convert(OPENAI, {"wiki": _listing("ask")})
        assert [t["type"] for t in body["tools"]] == ["function", "mcp"]
        assert pipe.context.options["mcp_gated"] == {"wiki": set()}

    def test_a_target_without_mcp_gets_the_members_as_tools(self) -> None:
        body, pipe = _convert("chat_completions", {"wiki": _listing("ask", "write")})
        names = [t["function"]["name"] for t in body["tools"]]
        assert names[0] == "mine" and len(names) == 3
        assert any("ask" in n for n in names) and any("write" in n for n in names)
        assert not any("not written" in str(w) for w in pipe.warnings)

    def test_a_server_that_needs_approval_is_expanded_and_held(self) -> None:
        # Flipped (#1862 E2): it was skipped and reported until interception.
        request = copy.deepcopy(REQUEST)
        del request["tools"][1]["require_approval"]  # OpenAI's default: always
        body, pipe = _convert("chat_completions", {"wiki": _listing("ask")}, request)
        assert len(body["tools"]) == 2
        assert pipe.warnings == [] or not any(
            w.subject == "wiki" for w in pipe.warnings
        )

    def test_an_expanded_server_is_not_written_by_the_openai_writer(self) -> None:
        ir = {"tool_groups": {"wiki": _server(approval={"default": "never"})}}
        plan_mcp_groups(
            ir, support="none", listings={"wiki": _listing("ask")}, executor=True
        )
        assert ir["tool_groups"]["wiki"]["mode"] == "expanded"
        from llm_rosetta.converters.llm.open_responses.mcp_write import write_mcp_groups

        groups: Any = ir["tool_groups"]
        assert write_mcp_groups(groups) == []

    def test_a_group_the_plan_left_undecided_is_not_written_natively(self) -> None:
        """Approval needed, the shim can only run it: skipped, not written."""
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


class TestRestoringTheCallsOfAnExpandedServer:
    """What the upstream called as a function is, for an expanded server, an MCP call."""

    def _response(self, group: str | None) -> dict[str, Any]:
        part: dict[str, Any] = {
            "type": "tool_call",
            "tool_call_id": "c1",
            "tool_name": "ask",
            "tool_input": {},
            "tool_type": "function",
        }
        if group:
            part["tool_group"] = group
        return {"choices": [{"message": {"role": "assistant", "content": [part]}}]}

    def test_a_call_in_an_expanded_group_becomes_an_mcp_call(self) -> None:
        from llm_rosetta.ir.passes import restore_mcp_calls

        response = self._response("wiki")
        restore_mcp_calls(response, {"wiki"})
        assert response["choices"][0]["message"]["content"][0]["tool_type"] == "mcp"

    @pytest.mark.parametrize("group", [None, "other"])
    def test_a_call_outside_it_stays_a_function_call(self, group: Any) -> None:
        from llm_rosetta.ir.passes import restore_mcp_calls

        response = self._response(group)
        restore_mcp_calls(response, {"wiki"})
        assert (
            response["choices"][0]["message"]["content"][0]["tool_type"] == "function"
        )

    def test_with_nothing_expanded_nothing_changes(self) -> None:
        from llm_rosetta.ir.passes import restore_mcp_calls

        response = self._response("wiki")
        restore_mcp_calls(response, set())
        assert (
            response["choices"][0]["message"]["content"][0]["tool_type"] == "function"
        )
