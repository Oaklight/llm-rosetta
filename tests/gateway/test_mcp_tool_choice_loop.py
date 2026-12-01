"""A forcing ``tool_choice`` governs the first step of the MCP loop only (#1862).

The gateway runs an expanded server's calls and asks the model again.  A choice
that forced the call is met by that call; sent again it would force the next
step to call too, and the loop would end only when the budget did.
"""

from __future__ import annotations

from typing import Any

import pytest
from _mcp_world import _body, _chat, _run, _World, install
from llm_rosetta_gateway.proxy.mcp_loop import relax_tool_choice


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    def make(script: list[Any]) -> _World:
        return install(monkeypatch, _World(script))

    return make


class TestRelaxing:
    @pytest.mark.parametrize(
        "forcing",
        [
            "required",
            {"type": "function", "name": "mine"},
            {"type": "custom", "name": "mine"},
            {"type": "mcp", "server_label": "wiki", "name": "ask"},
            {"type": "mcp", "server_label": "wiki"},
            {"type": "namespace", "name": "geo"},
        ],
    )
    def test_a_forcing_choice_becomes_auto(self, forcing: Any) -> None:
        assert relax_tool_choice(forcing) == "auto"

    def test_an_allow_list_keeps_its_tools_and_drops_the_requirement(self) -> None:
        tools = [{"type": "function", "name": "mine"}]
        assert relax_tool_choice(
            {"type": "allowed_tools", "mode": "required", "tools": tools}
        ) == {"type": "allowed_tools", "mode": "auto", "tools": tools}

    @pytest.mark.parametrize(
        "choice",
        ["none", "auto", {"type": "allowed_tools", "mode": "auto", "tools": []}],
    )
    def test_a_choice_that_forces_nothing_stands(self, choice: Any) -> None:
        assert relax_tool_choice(choice) == choice


class TestTheLoop:
    def test_the_step_after_a_forced_call_is_not_forced(self, world) -> None:
        w = world([_chat(calls=[("c", "ask", {"q": "x"})]), _chat("done")])
        choice = {"type": "mcp", "server_label": "wiki", "name": "ask"}
        _, data, _ = _run(w, _body(tool_choice=choice))
        first, second = w.upstream_bodies
        assert first["tool_choice"]["function"]["name"].endswith("ask")
        assert second["tool_choice"] == "auto"
        assert [i["type"] for i in data["output"]] == ["mcp_call", "message"]
        assert len(w.upstream_bodies) == 2

    def test_required_does_not_force_every_step(self, world) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), _chat("done")])
        _run(w, _body(tool_choice="required"))
        first, second = w.upstream_bodies
        assert first["tool_choice"] == "required"
        assert second["tool_choice"] == "auto"

    def test_none_stays_none(self, world) -> None:
        w = world([_chat(calls=[("c", "ask", {})]), _chat("done")])
        _run(w, _body(tool_choice="none"))
        assert all(b["tool_choice"] == "none" for b in w.upstream_bodies)
