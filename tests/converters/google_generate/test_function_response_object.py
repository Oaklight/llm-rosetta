"""A ``functionResponse.response`` object survives whatever keys it uses (#1862).

Google's ``response`` is a free-form object.  The reader used to take only its
``output`` or ``error`` member, so a client that answered with
``{"result": "..."}`` (the shape Google's own SDK examples use) lost the whole
tool result on every target: the model was never told what the tool returned.

The rule pinned here: ``output`` and ``error`` keep their meaning, and a
response that has neither is kept as a whole -- the IR carries it as JSON text
(readable by every other dialect) and a Google target writes the original
object back, not ``{"output": "<json text>"}``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_rosetta import convert
from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.converters.llm.google_generate.tool_ops import (
    GoogleGenerateToolOps,
)

_OTHERS = (
    "chat_completions",
    "messages",
    "open_responses",
    "google_interactions",
)

_UNKNOWN_KEYS: list[dict[str, Any]] = [
    {"result": "It is 22 degrees and sunny."},
    {"temperature": 22, "unit": "C", "tags": ["sunny", "dry"]},
    {"result": {"city": "Paris", "ok": True}, "extra": None},
    {"answer": "naïve café ☀", "n": 1.5, "big": 12345678901234567890},
]


def _body(response: dict[str, Any], *, key: str = "functionResponse") -> dict:
    return {
        "contents": [
            {"role": "user", "parts": [{"text": "weather?"}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": "call_1",
                            "name": "get_weather",
                            "args": {"city": "Paris"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        key: {
                            "id": "call_1",
                            "name": "get_weather",
                            "response": response,
                        }
                    }
                ],
            },
        ]
    }


def _tool_text(target: str, converted: dict) -> str:
    """The tool result's text in *target*'s own request body."""
    if target == "chat_completions":
        return next(m["content"] for m in converted["messages"] if m["role"] == "tool")
    if target == "messages":
        for message in converted["messages"]:
            for block in message["content"]:
                if block.get("type") == "tool_result":
                    return block["content"]
    if target == "open_responses":
        return next(
            item["output"]
            for item in converted["input"]
            if item["type"] == "function_call_output"
        )
    if target == "google_interactions":
        return next(
            item["result"]
            for item in converted["input"]
            if item["type"] == "function_result"
        )
    raise AssertionError(target)


def _roundtrip(body: dict) -> dict:
    converter = GoogleGenerateConverter()
    ir_request = converter.request_from_provider(body)
    written, _ = converter.request_to_provider(ir_request)
    return written


def _response_of(written: dict) -> dict:
    for content in written["contents"]:
        for part in content["parts"]:
            if "functionResponse" in part:
                return part["functionResponse"]["response"]
    raise AssertionError("no functionResponse written")


class TestAnyResponseObjectIsKept:
    @pytest.mark.parametrize("response", _UNKNOWN_KEYS, ids=lambda r: ",".join(r))
    @pytest.mark.parametrize("target", _OTHERS)
    def test_every_other_dialect_gets_the_value(self, response, target):
        converted = convert(
            _body(response), source_provider="google_generate", target_provider=target
        )

        text = _tool_text(target, converted)
        assert text != ""
        assert json.loads(text) == response

    @pytest.mark.parametrize("response", _UNKNOWN_KEYS, ids=lambda r: ",".join(r))
    @pytest.mark.parametrize("key", ["functionResponse", "function_response"])
    def test_a_google_target_writes_the_original_object(self, response, key):
        written = _roundtrip(_body(response, key=key))

        assert _response_of(written) == response
        # The same object, byte for byte, not a string wrapped in ``output``.
        assert json.dumps(_response_of(written)) == json.dumps(response)

    @pytest.mark.parametrize("response", _UNKNOWN_KEYS, ids=lambda r: ",".join(r))
    def test_the_ir_carries_the_object_as_json_text(self, response):
        part = GoogleGenerateToolOps.p_tool_result_to_ir(
            {"functionResponse": {"id": "c", "name": "f", "response": response}}
        )

        assert json.loads(part["result"]) == response
        assert not part.get("is_error")


class TestOutputAndErrorKeepTheirMeaning:
    def test_output_is_the_result(self):
        part = GoogleGenerateToolOps.p_tool_result_to_ir(
            {"functionResponse": {"id": "c", "name": "f", "response": {"output": "x"}}}
        )
        assert part["result"] == "x"
        assert not part.get("is_error")

    def test_error_is_an_error(self):
        part = GoogleGenerateToolOps.p_tool_result_to_ir(
            {"functionResponse": {"id": "c", "name": "f", "response": {"error": "no"}}}
        )
        assert part["result"] == "no"
        assert part["is_error"] is True

    def test_output_with_other_keys_is_still_output(self):
        part = GoogleGenerateToolOps.p_tool_result_to_ir(
            {
                "functionResponse": {
                    "id": "c",
                    "name": "f",
                    "response": {"output": "x", "meta": 1},
                }
            }
        )
        assert part["result"] == "x"

    @pytest.mark.parametrize(
        "response", [{"output": "x"}, {"error": "no"}], ids=["output", "error"]
    )
    def test_an_output_or_error_response_roundtrips_as_before(self, response):
        assert _response_of(_roundtrip(_body(response))) == response

    def test_a_parts_list_output_is_not_disturbed(self):
        response = {"output": [{"text": "a line"}]}
        part = GoogleGenerateToolOps.p_tool_result_to_ir(
            {"functionResponse": {"id": "c", "name": "f", "response": response}}
        )
        assert part["result"] == [{"type": "text", "text": "a line"}]


class TestAForeignResultStaysAnOutput:
    """The object comes back only for a result that *was* one."""

    def test_a_json_text_from_another_dialect_is_still_wrapped(self):
        body = {
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"a": 1}'},
            ],
        }

        out = convert(
            body, source_provider="chat_completions", target_provider="google_generate"
        )

        assert _response_of(out) == {"output": '{"a": 1}'}

    def test_a_rewritten_result_falls_back_to_output(self):
        part = GoogleGenerateToolOps.p_tool_result_to_ir(
            {"functionResponse": {"id": "c", "name": "f", "response": {"result": "x"}}}
        )
        part["result"] = "not json any more"

        written = GoogleGenerateToolOps.ir_tool_result_to_p_named(part, "f")

        assert written["functionResponse"]["response"] == {
            "output": "not json any more"
        }

    def test_a_result_marked_as_an_error_is_written_as_an_error(self):
        part = GoogleGenerateToolOps.p_tool_result_to_ir(
            {"functionResponse": {"id": "c", "name": "f", "response": {"result": "x"}}}
        )
        part["is_error"] = True

        written = GoogleGenerateToolOps.ir_tool_result_to_p_named(part, "f")

        assert written["functionResponse"]["response"] == {
            "error": json.dumps({"result": "x"})
        }
