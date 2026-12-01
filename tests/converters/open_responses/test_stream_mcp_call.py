"""A call the provider runs streams as an ``mcp_call``, not a function call (#1862 F).

The body leg writes ``mcp_call`` (``_restore_mcp_calls``); the stream leg wrote
a ``function_call`` for the same turn, so a streaming client saw a call it
never declared.  The real API's sequence (measured 2026-11-30):

    output_item.added (arguments "", status in_progress, server_label)
    response.mcp_call.in_progress
    response.mcp_call_arguments.delta
    response.mcp_call_arguments.done
    response.mcp_call.completed   (or .failed)
    output_item.done              (carrying output or error)

with no result item of its own: the result rides on the call.
"""

from __future__ import annotations

from typing import Any, cast

from llm_rosetta.converters.llm.open_responses import OpenAIResponsesConverter
from llm_rosetta.ir.model import IRResponse
from llm_rosetta.ir.primitives import expand_response


def _ir(*content: Any) -> dict[str, Any]:
    return {
        "type": "response",
        "id": "r",
        "model": "m",
        "created": 1,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": list(content)},
                "finish_reason": {"reason": "tool_calls"},
            }
        ],
    }


def _call(**extra: Any) -> dict[str, Any]:
    return {
        "type": "tool_call",
        "tool_call_id": "call_1",
        "tool_name": "read",
        "tool_type": "mcp",
        "tool_input": {"q": 1},
        "tool_group": "wiki",
        **extra,
    }


def _result(*, is_error: bool = False, result: Any = None) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_call_id": "call_1",
        "tool_type": "mcp",
        "result": [{"type": "text", "text": "answer"}] if result is None else result,
        **({"is_error": True} if is_error else {}),
    }


def _events(*content: Any) -> list[dict[str, Any]]:
    converter = OpenAIResponsesConverter()
    stream_context = converter.create_stream_context()
    out: list[dict[str, Any]] = []
    for event in expand_response(cast(IRResponse, _ir(*content))):
        written = converter.stream_response_to_provider(event, stream_context)
        out.extend(
            written if isinstance(written, list) else ([written] if written else [])
        )
    return out


def _kinds(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events if e]


def _completed(events: list[dict[str, Any]]) -> dict[str, Any]:
    (done,) = [e for e in events if e["type"] == "response.completed"]
    return done["response"]


class TestTheSequence:
    def test_the_call_streams_as_an_mcp_call(self):
        kinds = _kinds(_events(_call(), _result()))
        assert kinds == [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.mcp_call.in_progress",
            "response.mcp_call_arguments.delta",
            "response.mcp_call_arguments.done",
            "response.mcp_call.completed",
            "response.output_item.done",
            "response.completed",
        ]

    def test_the_added_item_is_the_servers_call(self):
        (added,) = [
            e
            for e in _events(_call(), _result())
            if e["type"] == "response.output_item.added"
        ]
        assert added["item"] == {
            "type": "mcp_call",
            "id": "call_1",
            "server_label": "wiki",
            "name": "read",
            "arguments": "",
            "status": "in_progress",
        }

    def test_the_done_item_carries_the_result(self):
        (done,) = [
            e
            for e in _events(_call(), _result())
            if e["type"] == "response.output_item.done"
        ]
        assert done["item"]["type"] == "mcp_call"
        assert done["item"]["status"] == "completed"
        assert done["item"]["output"] == "answer"
        assert done["item"]["arguments"] == '{"q": 1}'

    def test_the_completed_response_lists_it_with_its_output(self):
        output = _completed(_events(_call(), _result()))["output"]
        assert [(i["type"], i.get("status"), i.get("output")) for i in output] == [
            ("mcp_call", "completed", "answer")
        ]

    def test_no_result_item_is_written(self):
        added = [
            e
            for e in _events(_call(), _result())
            if e["type"] == "response.output_item.added"
        ]
        assert [e["item"]["type"] for e in added] == ["mcp_call"]


class TestAFailedCall:
    def test_the_step_says_failed(self):
        kinds = _kinds(_events(_call(), _result(is_error=True)))
        assert "response.mcp_call.failed" in kinds
        assert "response.mcp_call.completed" not in kinds

    def test_the_error_is_on_the_item(self):
        (done,) = [
            e
            for e in _events(_call(), _result(is_error=True))
            if e["type"] == "response.output_item.done"
        ]
        assert done["item"]["status"] == "failed"
        assert done["item"]["error"] == {
            "type": "mcp_tool_execution_error",
            "content": "answer",
        }

    def test_a_text_result_is_its_text_not_a_dump(self):
        (done,) = [
            e
            for e in _events(
                _call(),
                _result(
                    result=[
                        {"type": "text", "text": "a"},
                        {"type": "text", "text": "b"},
                    ]
                ),
            )
            if e["type"] == "response.output_item.done"
        ]
        assert done["item"]["output"] == "a\nb"


class TestTheArguments:
    def test_text_that_is_not_json_is_kept_as_the_model_wrote_it(self):
        call = _call(tool_input={}, raw_arguments="not json {")
        (done,) = [e for e in _events(call) if e["type"] == "response.output_item.done"]
        assert done["item"]["arguments"] == "not json {"


class TestOtherCalls:
    def test_a_function_call_is_unchanged(self):
        call = {
            "type": "tool_call",
            "tool_call_id": "c",
            "tool_name": "mine",
            "tool_input": {"a": 1},
        }
        kinds = _kinds(_events(call))
        assert "response.function_call_arguments.delta" in kinds
        assert not [k for k in kinds if k.startswith("response.mcp_call")]

    def test_the_approval_the_call_answered_is_carried(self):
        (added,) = [
            e
            for e in _events(_call(provider_metadata={"approval_request_id": "mcpr_1"}))
            if e["type"] == "response.output_item.added"
        ]
        assert added["item"]["approval_request_id"] == "mcpr_1"
