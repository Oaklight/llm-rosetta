"""A Tool entry's keys the reader does not take are said, not dropped (#1862).

One generateContent ``Tool`` entry is read as one kind of tool.  The reader
used to drop any other key without a word: a ``urlContext`` or ``googleMaps``
the API accepts, and a typo the API would have refused.  Every key it does not
take is now reported by name (``DROPPED``).

What the API accepts comes from a live probe
(``tests/fixtures/google_generate_tool_keys_live.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.conversion_warnings import DROPPED, WarningSink, recording_to
from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.pipeline import ConversionPipeline

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "google_generate_tool_keys_live.json"
    ).read_text(encoding="utf-8")
)
_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in _LIVE["cases"]}

_USER = {"role": "user", "parts": [{"text": "hi"}]}
_DECLARATION = {
    "name": "get_weather",
    "description": "d",
    "parameters": {"type": "OBJECT", "properties": {"q": {"type": "STRING"}}},
}


def _read(tools: list[dict[str, Any]]) -> tuple[Any, WarningSink]:
    sink = WarningSink()
    with recording_to(sink):
        ir = GoogleGenerateConverter().request_from_provider(
            {"model": "m", "contents": [_USER], "tools": tools}
        )
    return ir, sink


def _subjects(sink: WarningSink) -> list[tuple[str, str]]:
    return [(w.code, w.subject) for w in sink]


class TestAnUnknownKey:
    def test_an_entry_with_only_an_unknown_key_is_reported(self):
        ir, sink = _read([_CASES["unknown key only"]["tool"]])

        assert ir["tools"] == []
        assert _subjects(sink) == [(DROPPED, "fooBar")]
        assert "Unknown name" in str(sink[0])

    def test_an_unknown_key_beside_declarations_is_reported_and_they_survive(self):
        tool = _CASES["unknown key beside functionDeclarations"]["tool"]

        ir, sink = _read([tool])

        assert [t["name"] for t in ir["tools"]] == ["f"]
        assert _subjects(sink) == [(DROPPED, "fooBar")]

    def test_the_api_refuses_what_is_reported_as_unknown(self):
        for name in ("unknown key only", "unknown key beside functionDeclarations"):
            assert _CASES[name]["status"] == 400
            assert "Unknown name" in _CASES[name]["error"]


class TestAKeyTheApiAccepts:
    @pytest.mark.parametrize(
        "name", ["urlContext", "googleMaps", "fileSearch", "computerUse"]
    )
    def test_an_accepted_tool_without_a_form_is_reported(self, name):
        assert _CASES[name]["status"] == 200

        ir, sink = _read([_CASES[name]["tool"]])

        assert ir["tools"] == []
        assert _subjects(sink) == [(DROPPED, name)]
        assert "no form for" in str(sink[0])

    @pytest.mark.parametrize("key", ["url_context", "google_maps", "computer_use"])
    def test_the_snake_case_spelling_is_reported_the_same_way(self, key):
        _, sink = _read([{key: {}}])

        assert _subjects(sink) == [(DROPPED, key)]

    def test_a_second_kind_in_one_entry_is_reported(self):
        tool = _CASES["googleSearch beside functionDeclarations"]["tool"]

        ir, sink = _read([tool])

        assert [t["name"] for t in ir["tools"]] == ["f"]
        assert _subjects(sink) == [(DROPPED, "googleSearch")]
        assert "one kind of tool" in str(sink[0])

    def test_a_second_intrinsic_in_one_entry_is_reported(self):
        _, sink = _read([{"googleSearch": {}, "codeExecution": {}}])

        assert _subjects(sink) == [(DROPPED, "codeExecution")]
        assert "one kind of tool" in str(sink[0])


class TestWhatIsNotReported:
    @pytest.mark.parametrize(
        "name",
        [
            "empty tool",
            "googleSearch",
            "codeExecution",
            "snake_case function_declarations",
        ],
    )
    def test_an_entry_read_whole_says_nothing(self, name):
        _, sink = _read([_CASES[name]["tool"]])

        assert _subjects(sink) == []

    def test_mcp_servers_are_read_and_not_reported(self):
        ir, sink = _read([_CASES["mcpServers"]["tool"]])

        assert "deepwiki" in ir["tool_groups"]
        assert _subjects(sink) == []

    def test_a_bare_function_declaration_says_nothing(self):
        ir, sink = _read([dict(_DECLARATION)])

        assert [t["name"] for t in ir["tools"]] == ["get_weather"]
        assert _subjects(sink) == []


class TestThroughThePipeline:
    @pytest.mark.parametrize("target", ["chat_completions", "messages"])
    def test_the_report_reaches_the_conversion_warnings(self, target):
        pipe = ConversionPipeline("google_generate", target, baseline=False)

        pipe.convert_request(
            {"model": "m", "contents": [_USER], "tools": [{"urlContext": {}}]}
        )

        assert [(w.code, w.subject) for w in pipe.warnings] == [(DROPPED, "urlContext")]
