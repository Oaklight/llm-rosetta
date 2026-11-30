"""The ``mcp_call`` item: a call the provider ran, with its result inline (#1862).

The IR holds it as a call and a result in the assistant turn, the server being
the call's ``tool_group``.  A target that takes MCP natively replays the item;
every other target gets the function call pair the item amounts to, so a later
request needs no state on the gateway: the history says what already ran.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from llm_rosetta.pipeline import ConversionPipeline

OPENAI = "openai--open_responses"
_USER = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "hi"}],
}


def _call(call_id: str = "mcp_1", **extra: Any) -> dict[str, Any]:
    return {
        "type": "mcp_call",
        "id": call_id,
        "server_label": "wiki",
        "name": "ask",
        "arguments": '{"q": "x"}',
        "status": "completed",
        **extra,
    }


def _body(*items: dict[str, Any]) -> dict[str, Any]:
    return {"model": "m", "input": [_USER, *items]}


def _read(*items: dict[str, Any]) -> dict[str, Any]:
    pipe = ConversionPipeline("open_responses", "open_responses", baseline=False)
    return pipe.read_request(copy.deepcopy(_body(*items)))


def _parts(ir: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for m in ir["messages"] for p in m["content"] if p["type"] != "text"]


def _convert(target: str, *items: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    pipe = ConversionPipeline("open_responses", target, baseline=False)
    return pipe.convert_request(copy.deepcopy(_body(*items))), pipe


class TestReading:
    def test_an_executed_call_is_a_call_and_an_inline_result(self) -> None:
        call, result = _parts(_read(_call(output="answer")))
        assert call["type"] == "tool_call" and call["tool_type"] == "mcp"
        assert call["tool_name"] == "ask" and call["tool_group"] == "wiki"
        assert call["tool_input"] == {"q": "x"}
        assert result == {
            "type": "tool_result",
            "tool_call_id": "mcp_1",
            "result": "answer",
            "tool_type": "mcp",
        }

    def test_a_tool_level_error_survives_as_an_error_result(self) -> None:
        _, result = _parts(_read(_call(error="boom", output=None)))
        assert result["is_error"] is True and result["result"] == "boom"

    @pytest.mark.parametrize(
        "error,text",
        [
            (
                {"type": "http_error", "code": 502, "message": "bad gateway"},
                "bad gateway",
            ),
            ({"type": "mcp_protocol_error", "code": 1, "message": "nope"}, "nope"),
            ({"type": "mcp_tool_execution_error", "content": "no page"}, "no page"),
            ({"type": "mcp_tool_execution_error", "content": [{"a": 1}]}, '[{"a": 1}]'),
        ],
    )
    def test_the_object_form_of_error_reads_as_text_for_the_model(
        self, error: dict, text: str
    ) -> None:
        _, result = _parts(_read(_call(error=error, output=None)))
        assert result["is_error"] is True and result["result"] == text

    def test_a_call_with_no_result_is_only_a_call(self) -> None:
        (call,) = _parts(_read(_call(status="in_progress")))
        assert call["tool_type"] == "mcp"

    def test_the_approval_that_gated_it_is_remembered(self) -> None:
        (call, _) = _parts(_read(_call(output="a", approval_request_id="mcpr_1")))
        assert call["provider_metadata"] == {"approval_request_id": "mcpr_1"}


class TestANativeTargetReplaysTheItem:
    def test_the_item_is_written_back_whole(self) -> None:
        body, pipe = _convert(
            OPENAI, _call(output="answer", approval_request_id="mcpr_1")
        )
        (item,) = [i for i in body["input"] if i.get("type") == "mcp_call"]
        assert item == {
            "type": "mcp_call",
            "id": "mcp_1",
            "server_label": "wiki",
            "name": "ask",
            "arguments": '{"q": "x"}',
            "output": "answer",
            "approval_request_id": "mcpr_1",
            "status": "completed",
        }
        assert [i["type"] for i in body["input"]] == ["message", "mcp_call"]

    def test_an_error_is_written_in_the_error_field(self) -> None:
        body, _ = _convert(OPENAI, _call(error="boom", output=None))
        item = body["input"][-1]
        # Flipped (#1862): the OpenAI schema makes ``error`` an object.
        assert item["error"] == {"type": "mcp_tool_execution_error", "content": "boom"}
        assert "output" not in item and item["status"] == "failed"

    @pytest.mark.parametrize(
        "error",
        [
            {"type": "http_error", "code": 502, "message": "bad gateway"},
            {"type": "mcp_protocol_error", "code": -32602, "message": "bad params"},
            {"type": "mcp_tool_execution_error", "content": "no such page"},
        ],
    )
    def test_an_error_object_a_client_carried_comes_back_as_it_was(
        self, error: dict
    ) -> None:
        body, _ = _convert(OPENAI, _call(error=error, output=None))
        assert body["input"][-1]["error"] == error

    def test_approval_items_are_replayed_beside_the_call(self) -> None:
        request = {
            "type": "mcp_approval_request",
            "id": "mcpr_1",
            "server_label": "wiki",
            "name": "ask",
            "arguments": '{"q": "x"}',
        }
        response = {
            "type": "mcp_approval_response",
            "approval_request_id": "mcpr_1",
            "approve": True,
        }
        body, _ = _convert(OPENAI, request, response, _call(output="a"))
        assert [i["type"] for i in body["input"]] == [
            "message",
            "mcp_approval_request",
            "mcp_approval_response",
            "mcp_call",
        ]


class TestEveryOtherTargetGetsTheFunctionPair:
    @pytest.mark.parametrize(
        "target",
        [
            "open_responses",
            "chat_completions",
            "messages",
            "google_generate",
            "google_interactions",
        ],
    )
    def test_the_call_and_its_result_both_reach_the_target(self, target: str) -> None:
        body, pipe = _convert(target, _call(output="the answer text"))
        text = json.dumps(body)
        assert "the answer text" in text
        assert "ask" in text
        assert "mcp_call" not in text
        assert not [w for w in pipe.warnings if w.code == "dropped"]

    def test_chat_pairs_the_call_with_a_tool_message(self) -> None:
        body, _ = _convert("chat_completions", _call(output="answer"))
        roles = [m["role"] for m in body["messages"]]
        assert roles == ["user", "assistant", "tool"]
        assert body["messages"][1]["tool_calls"][0]["function"]["name"] == "ask"
        assert (
            body["messages"][2]["tool_call_id"]
            == body["messages"][1]["tool_calls"][0]["id"]
        )

    def test_anthropic_gets_a_result_for_every_call_including_a_failed_one(
        self,
    ) -> None:
        """A tool_use with no tool_result is a 400 there (LiteLLM #33520)."""
        body, _ = _convert(
            "messages",
            _call("mcp_1", output="fine"),
            _call("mcp_2", error="boom", output=None),
            _call("mcp_3", output="also fine"),
        )
        uses = [
            b["id"]
            for m in body["messages"]
            if m["role"] == "assistant"
            for b in m["content"]
            if b["type"] == "tool_use"
        ]
        results = {
            b["tool_use_id"]: b
            for m in body["messages"]
            if m["role"] == "user" and isinstance(m["content"], list)
            for b in m["content"]
            if b["type"] == "tool_result"
        }
        assert len(uses) == 3 and set(uses) == set(results)
        failed = [b for b in results.values() if b.get("is_error")]
        assert len(failed) == 1 and "boom" in json.dumps(failed[0])

    def test_an_approval_pair_that_gated_the_call_is_consumed_silently(self) -> None:
        request = {
            "type": "mcp_approval_request",
            "id": "mcpr_1",
            "server_label": "wiki",
            "name": "ask",
            "arguments": "{}",
        }
        response = {
            "type": "mcp_approval_response",
            "approval_request_id": "mcpr_1",
            "approve": True,
        }
        ran = _call(output="a", approval_request_id="mcpr_1")
        body, pipe = _convert("messages", request, response, ran)
        assert "approval" not in json.dumps(body)
        assert not [w for w in pipe.warnings if "approval" in str(w)]

    def test_a_message_that_held_only_an_approval_part_is_removed_not_left_empty(
        self,
    ) -> None:
        response = {
            "type": "mcp_approval_response",
            "approval_request_id": "mcpr_1",
            "approve": True,
        }
        body, _ = _convert("chat_completions", response)
        assert [m["role"] for m in body["messages"]] == ["user"]


class TestAnApprovalNothingSettled:
    """Silence is for an approval whose call ran; any other one is reported."""

    REQUEST = {
        "type": "mcp_approval_request",
        "id": "mcpr_1",
        "server_label": "wiki",
        "name": "ask",
        "arguments": '{"q": "secret-argument"}',
    }

    def _response(self, approve: bool) -> dict[str, Any]:
        return {
            "type": "mcp_approval_response",
            "approval_request_id": "mcpr_1",
            "approve": approve,
            "reason": "no thanks",
        }

    def _warnings(self, *items: dict[str, Any]) -> list[str]:
        _, pipe = _convert("messages", *items)
        return [str(w) for w in pipe.warnings if "pproval" in str(w)]

    def test_a_denial_is_reported_by_server_and_tool(self) -> None:
        texts = self._warnings(self.REQUEST, self._response(False))
        assert any(
            "Denied approval" in t and "'ask'" in t and "'wiki'" in t for t in texts
        )
        assert not any("secret-argument" in t or "no thanks" in t for t in texts)

    def test_a_grant_whose_call_has_not_run_is_reported(self) -> None:
        texts = self._warnings(self.REQUEST, self._response(True))
        assert any("Granted approval" in t for t in texts)

    def test_a_grant_whose_call_ran_is_silent(self) -> None:
        ran = _call("mcp_9", output="a", approval_request_id="mcpr_1")
        assert self._warnings(self.REQUEST, self._response(True), ran) == []

    def test_a_grant_whose_call_failed_is_silent_too(self) -> None:
        failed = _call("mcp_9", error="boom", output=None, approval_request_id="mcpr_1")
        assert self._warnings(self.REQUEST, self._response(True), failed) == []

    def test_a_call_that_ran_for_another_approval_settles_nothing_here(self) -> None:
        other = _call("mcp_9", output="a", approval_request_id="mcpr_other")
        texts = self._warnings(self.REQUEST, self._response(True), other)
        assert any("Granted approval" in t for t in texts)
