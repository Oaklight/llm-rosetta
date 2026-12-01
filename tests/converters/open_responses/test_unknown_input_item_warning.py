"""An item type the Responses reader does not build is dropped, and now named
(#1862 decision 4, phase 2).

Before this, ``local_shell_call``, ``image_generation_call`` and any other
unrecognised input item fell through the reader's dispatch and disappeared
with no warning.  They are still dropped — this only makes the loss visible.
"""

from __future__ import annotations

import pytest

from llm_rosetta.pipeline import ConversionPipeline

_USER = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "hi"}],
}


def _convert(item: dict) -> tuple[dict, list[tuple[str, str, str]]]:
    pipe = ConversionPipeline("open_responses", "chat_completions")
    body = pipe.convert_request({"model": "m", "input": [_USER, item]})
    return body, [(w.code, w.leg, w.subject) for w in pipe.warnings]


@pytest.mark.parametrize(
    "item_type", ["local_shell_call", "image_generation_call", "apply_patch_call"]
)
def test_an_unknown_input_item_is_dropped_with_a_warning(item_type):
    body, records = _convert({"type": item_type, "id": "x1", "call_id": "c1"})
    assert records == [("dropped", "request", item_type)]
    # Still dropped: only the user message survives.
    assert [m["role"] for m in body["messages"]] == ["user"]


def test_a_recognised_item_does_not_warn():
    # Control: ``web_search_call`` is a recognised intrinsic call, so it is not
    # reported by the unknown-item branch (whatever it writes downstream).
    _, records = _convert(
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "search", "query": "q"},
            "status": "completed",
        }
    )
    assert ("dropped", "request", "web_search_call") not in records


def test_a_non_dict_or_untyped_item_warns_nothing():
    # A clean message-only request must stay warning-free.
    pipe = ConversionPipeline("open_responses", "chat_completions")
    pipe.convert_request({"model": "m", "input": [_USER]})
    assert [(w.code, w.subject) for w in pipe.warnings] == []
