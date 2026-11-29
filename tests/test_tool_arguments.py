"""A function call's arguments that are not a JSON object (#1862).

One fallback shape on every format: ``tool_input`` is ``{}``, the text rides
as ``raw_arguments``, and a DOWNGRADED loss names the tool and never holds the
text.  A string format writes the text back; an object format writes ``{}``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_rosetta.conversion_warnings import DOWNGRADED, WarningSink, recording_to
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.ir.tools import parse_tool_arguments

TARGETS = [
    "chat_completions",
    "open_responses",
    "messages",
    "google_generate",
    "google_interactions",
]
SECRET_TEXT = '{"password": "hunter2'


def _chat_request(arguments: str) -> dict[str, Any]:
    return {
        "model": "m",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": arguments},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
    }


def _written_arguments(body: dict[str, Any], target: str) -> Any:
    """The call's arguments as the target wrote them."""
    if target == "chat_completions":
        return body["messages"][1]["tool_calls"][0]["function"]["arguments"]
    if target == "open_responses":
        call = next(i for i in body["input"] if i.get("type") == "function_call")
        return call["arguments"]
    if target == "messages":
        blocks = body["messages"][1]["content"]
        return next(b for b in blocks if b["type"] == "tool_use")["input"]
    if target == "google_generate":
        parts = body["contents"][1]["parts"]
        return next(p for p in parts if "functionCall" in p)["functionCall"]["args"]
    step = next(s for s in body["input"] if s.get("type") == "function_call")
    return step["arguments"]


STRING_TARGETS = {"chat_completions", "open_responses"}

# (input text, what a string format writes, what an object format writes)
CASES = {
    "broken": ('{"a": 1', '{"a": 1', {}),
    "array": ("[1, 2]", "[1, 2]", {}),
    "string": ('"x"', '"x"', {}),
    "empty": ("", None, {}),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", list(CASES))
def test_one_fallback_shape_on_every_target(target: str, case: str) -> None:
    text, string_out, object_out = CASES[case]
    pipe = ConversionPipeline("chat_completions", target, baseline=False)
    body = pipe.convert_request(_chat_request(text))
    written = _written_arguments(body, target)
    if target in STRING_TARGETS:
        # A string format sends the text back as it came; an empty string was
        # never a failure and is written as the empty object.
        assert written == (string_out if string_out is not None else "{}")
    else:
        assert written == object_out


class TestReading:
    def test_failure_is_an_empty_object_plus_the_raw_text(self) -> None:
        sink = WarningSink()
        with recording_to(sink):
            parsed, raw = parse_tool_arguments(SECRET_TEXT, tool_name="login")
        assert parsed == {}
        assert raw == SECRET_TEXT
        assert len(sink) == 1
        assert sink[0].code == DOWNGRADED
        assert sink[0].subject == "login"
        assert "login" in str(sink[0])
        assert "hunter2" not in str(sink[0])

    def test_empty_text_is_an_empty_object_not_a_failure(self) -> None:
        sink = WarningSink()
        with recording_to(sink):
            assert parse_tool_arguments("", tool_name="f") == ({}, None)
            assert parse_tool_arguments("   ", tool_name="f") == ({}, None)
        assert len(sink) == 0

    def test_an_object_is_read_as_it_is(self) -> None:
        assert parse_tool_arguments('{"a": 1}', tool_name="f") == ({"a": 1}, None)


class TestTheLossNeverHoldsTheText:
    @pytest.mark.parametrize("target", TARGETS)
    def test_the_conversion_warnings_name_the_tool_only(self, target: str) -> None:
        pipeline = ConversionPipeline("chat_completions", target, baseline=False)
        pipeline.convert_request(_chat_request(SECRET_TEXT))
        texts = [str(w) for w in pipeline.warnings]
        assert any("'f'" in t for t in texts)
        assert not any("hunter2" in t for t in texts)

    @pytest.mark.parametrize("target", ["messages", "google_generate"])
    def test_an_object_target_records_that_the_text_was_not_written(
        self, target: str
    ) -> None:
        pipeline = ConversionPipeline("chat_completions", target, baseline=False)
        body = pipeline.convert_request(_chat_request(SECRET_TEXT))
        assert "hunter2" not in json.dumps(body)
        texts = [str(w) for w in pipeline.warnings]
        assert any("empty object" in t for t in texts)
