"""A history ``function_call`` keeps its ``fc_`` item id only beside its reasoning item.

The Responses API refuses a ``function_call`` that names its item id when the
``reasoning`` item the model produced beside it is not replayed (400 "was
provided without its required 'reasoning' item").  ``call_id`` alone pairs the
call with its output, so the id is written only while a reasoning item stands in
the same assistant turn.  Measured live against ``gpt-5-nano`` (#1862).
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.converters.llm.open_responses.converter import (
    OpenResponsesConverter,
    _without_orphan_item_ids,
)

_CALL_META = {"responses_item_id": "fc_real"}


def _history(*, reasoning: bool, item_id: bool) -> list[dict[str, Any]]:
    call: dict[str, Any] = {
        "type": "tool_call",
        "tool_call_id": "call_1",
        "tool_name": "get_weather",
        "tool_input": {"city": "Paris"},
    }
    if item_id:
        call["provider_metadata"] = dict(_CALL_META)
    assistant: list[dict[str, Any]] = [call]
    if reasoning:
        assistant.insert(
            0,
            {
                "type": "reasoning",
                "reasoning": "",
                "provider_metadata": {
                    "responses_reasoning_id": "rs_1",
                    "encrypted_content": "enc",
                },
            },
        )
    return [
        {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
        {"role": "assistant", "content": assistant},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_call_id": "call_1",
                    "result": "sunny",
                }
            ],
        },
    ]


def _write(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    request: Any = {"model": "m", "messages": messages}
    body = OpenResponsesConverter().request_to_provider(request)[0]
    return body["input"]


def _calls(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in items if i["type"] == "function_call"]


class TestWriter:
    def test_no_reasoning_writes_the_call_id_only(self) -> None:
        (call,) = _calls(_write(_history(reasoning=False, item_id=True)))
        assert "id" not in call
        assert call["call_id"] == "call_1"

    def test_a_derived_id_is_not_written_without_reasoning(self) -> None:
        (call,) = _calls(_write(_history(reasoning=False, item_id=False)))
        assert "id" not in call

    def test_reasoning_beside_the_call_keeps_the_item_id(self) -> None:
        items = _write(_history(reasoning=True, item_id=True))
        assert [i["type"] for i in items][:2] == ["message", "reasoning"]
        (call,) = _calls(items)
        assert call["id"] == "fc_real"
        assert call["call_id"] == "call_1"

    def test_the_output_still_pairs_by_call_id(self) -> None:
        items = _write(_history(reasoning=False, item_id=True))
        (out,) = [i for i in items if i["type"] == "function_call_output"]
        assert out["call_id"] == "call_1"


class TestRuns:
    @staticmethod
    def _items() -> list[dict[str, Any]]:
        return [
            {"type": "message", "role": "user"},
            {"type": "reasoning", "id": "rs_1"},
            {"type": "function_call", "id": "fc_a", "call_id": "c1"},
            {"type": "function_call", "id": "fc_b", "call_id": "c2"},
            {"type": "function_call_output", "call_id": "c1"},
            {"type": "function_call_output", "call_id": "c2"},
            {"type": "function_call", "id": "fc_c", "call_id": "c3"},
        ]

    def test_parallel_calls_after_one_reasoning_all_keep_their_ids(self) -> None:
        items = _without_orphan_item_ids(self._items())
        assert [i.get("id") for i in _calls(items)[:2]] == ["fc_a", "fc_b"]

    def test_a_later_turn_without_reasoning_loses_its_id(self) -> None:
        items = _without_orphan_item_ids(self._items())
        assert "id" not in _calls(items)[2]

    def test_an_assistant_message_does_not_end_the_run(self) -> None:
        items = [
            {"type": "reasoning", "id": "rs_1"},
            {"type": "message", "role": "assistant"},
            {"type": "function_call", "id": "fc_a", "call_id": "c1"},
        ]
        assert _calls(_without_orphan_item_ids(items))[0]["id"] == "fc_a"
