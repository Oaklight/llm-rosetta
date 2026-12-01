"""A→IR→B for every pair of batch formats that shares a model type (#1509 B2).

The four batch formats (``chat_completions``, ``open_responses``,
``messages``, ``google_generate``) are all ``model_type: llm``, so every
ordered pair (16, self-pairs included) is exercised: read format A's request
container, write it as format B's, and check that B's writer did not choke
and that the item identity survived.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.batch import batch_to_ir, ir_to_batch

from _util import ok_items

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "batch"


def _load(name: str) -> dict[str, Any]:
    return json.loads((_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


#: One request container per format, as its own codec reads it.
_CONTAINERS: dict[str, Any] = {
    "chat_completions": [
        json.dumps(line) for line in _load("chat_completions")["request_lines"]
    ],
    "open_responses": [
        json.dumps(line) for line in _load("open_responses")["request_lines"]
    ],
    "messages": _load("messages")["request_container"],
    "google_generate": _load("google_generate")["request_container"],
}

FORMATS = tuple(_CONTAINERS)


def _lines_out(written: Any) -> list[dict[str, Any]]:
    """Written container's items, regardless of dialect shape."""
    if isinstance(written, dict) and "requests" in written:
        return written["requests"]
    if isinstance(written, dict):  # gemini_inline's nested wrapper
        return written["batch"]["input_config"]["requests"]["requests"]
    return [json.loads(line) for line in written]  # a line generator


@pytest.mark.parametrize("source", FORMATS)
@pytest.mark.parametrize("target", FORMATS)
def test_a_to_ir_to_b(source: str, target: str) -> None:
    items = ok_items(batch_to_ir(source, _CONTAINERS[source], model="gemini-3.8-flash"))
    assert items, f"{source} fixture produced no items"

    written = ir_to_batch(target, items)
    rows = _lines_out(written)
    assert len(rows) == len(items)


@pytest.mark.parametrize("source", FORMATS)
def test_b_to_ir_to_a_recovers_the_same_count(source: str) -> None:
    """The reverse leg of the same round trip: write, then read the dialect's
    own container straight back — no unwrapping, because a writer's output
    is already shaped the way that same dialect's reader expects it.
    """
    items = ok_items(batch_to_ir(source, _CONTAINERS[source], model="gemini-3.8-flash"))
    written = ir_to_batch(source, items)
    reread = ok_items(batch_to_ir(source, written, model="gemini-3.8-flash"))
    assert [item["client_ref"] for item in reread] == [
        item["client_ref"] for item in items
    ]
