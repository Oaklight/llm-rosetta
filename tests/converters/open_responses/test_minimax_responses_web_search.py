"""MiniMax's Responses lane runs the declared web_search tool (#963).

Measured live 2026-12-26 against api.minimaxi.com/v1/responses: declaring
``{"type": "web_search"}`` returns a real ``web_search_call`` item on
MiniMax-M4, M4-Highspeed, M3.1-Flash, M3 and DeepSeek-Flash (and streaming
emits ``response.web_search_call.*`` plus the done item).  The captured shape
lives in ``tests/fixtures/minimax_responses_web_search_live.json``.

The lane's response is OpenAI-shaped, so the read path maps it to an intrinsic
``web_search`` call and a citation without a lane-specific reader; these tests
pin that and the declaration that lets the pipeline emit it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from llm_rosetta.converters.llm.open_responses import OpenResponsesConverter
from llm_rosetta.ir.tools.intrinsic import intrinsic_kind_of

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "minimax_responses_web_search_live.json"
    ).read_text(encoding="utf-8")
)


def test_the_live_response_reads_as_an_intrinsic_web_search() -> None:
    ir = OpenResponsesConverter().response_from_provider(_LIVE["response"])

    message = cast(dict[str, Any], ir["choices"][0]["message"])
    parts = cast(list[dict[str, Any]], message["content"])
    calls = [p for p in parts if p.get("tool_type") == "intrinsic"]
    assert len(calls) == 1
    assert intrinsic_kind_of(calls[0]) == "web_search"
    tool_input = cast(dict[str, Any], calls[0]["tool_input"])
    assert tool_input["query"] == (
        "Iceland current population Statistics Iceland latest 2026"
    )
    assert any(p.get("type") == "citation" for p in parts)


def test_the_live_response_round_trips_the_server_call() -> None:
    converter = OpenResponsesConverter()
    ir = converter.response_from_provider(_LIVE["response"])

    body = converter.response_to_provider(ir)

    calls = [o for o in body["output"] if o.get("type") == "web_search_call"]
    assert len(calls) == 1
    assert calls[0]["action"]["query"] == (
        "Iceland current population Statistics Iceland latest 2026"
    )
