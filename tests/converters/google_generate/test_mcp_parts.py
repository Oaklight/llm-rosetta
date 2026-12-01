"""generateContent's MCP calls: ``toolCall`` / ``toolResponse`` parts (#1862).

The reader reported these parts as an unsupported part type and dropped them, so
a candidate lost the call Google ran and its answer.  They now read as an MCP
call with its inline result, the IR a Responses ``mcp_call`` is.

Writing follows what the API accepts (all measured, see
``tests/fixtures/google_generate_mcp_live.json``): a response carries the parts
like the real API, only for a client that set
``toolConfig.includeServerSideToolInvocations``; history cannot replay them (a
400), so it gets a ``functionCall`` named ``server:tool`` and its
``functionResponse``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.contracts.shim import ProviderShim, ToolsConfig
from llm_rosetta.conversion_warnings import DOWNGRADED, WarningSink, recording_to
from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.shims import register_shim, unregister_shim

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "google_generate_mcp_live.json"
    ).read_text(encoding="utf-8")
)
_REQUEST: dict[str, Any] = _LIVE["with_flag"]["request"]
_RESPONSE: dict[str, Any] = _LIVE["with_flag"]["response"]
_PARTS: list[dict[str, Any]] = _RESPONSE["candidates"][0]["content"]["parts"]
_CALL, _RESULT = _PARTS[0], _PARTS[1]
_NO_FLAG: dict[str, Any] = _LIVE["without_flag"]["response"]
_NAME = "deepwiki:read_wiki_structure"
_NATIVE = "__mcp_native_generate__"


@pytest.fixture()
def native_google():
    """A generateContent shim that takes MCP natively (Google's declares none yet)."""
    register_shim(
        ProviderShim(
            name=_NATIVE, format="google_generate", tools=ToolsConfig(mcp="native")
        )
    )
    yield _NATIVE
    unregister_shim(_NATIVE)


def _converter() -> GoogleGenerateConverter:
    return GoogleGenerateConverter()


def _ir_turn(body: dict[str, Any]) -> Any:
    ir: Any = _converter().response_from_provider(body)
    return ir["choices"][0]["message"]["content"]


def _history(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "gemini-test",
        "contents": [
            {"role": "user", "parts": [{"text": "read the react wiki structure"}]},
            {"role": "model", "parts": copy.deepcopy(parts)},
            {"role": "user", "parts": [{"text": "which section is the compiler?"}]},
        ],
    }


class TestTheReader:
    def test_a_live_candidate_reads_as_an_mcp_call_with_its_inline_result(self):
        content = _ir_turn(_RESPONSE)

        call, result, text = content[:3]
        assert call["type"] == "tool_call"
        assert call["tool_type"] == "mcp"
        assert call["tool_group"] == "deepwiki"
        assert call["tool_name"] == "read_wiki_structure"
        assert call["tool_input"] == {"repoName": "facebook/react"}
        assert call["tool_call_id"] == _CALL["toolCall"]["id"]
        assert result["type"] == "tool_result"
        assert result["tool_type"] == "mcp"
        assert result["tool_call_id"] == call["tool_call_id"]
        assert "React Repository Overview" in result["result"]
        assert not result.get("is_error")
        assert text["type"] == "text"

    def test_the_signatures_are_kept_under_the_mcp_key(self):
        content = _ir_turn(_RESPONSE)

        for part, source in zip(content[:2], (_CALL, _RESULT)):
            google = part["provider_metadata"]["google"]
            assert google["mcp_signature"] == source["thoughtSignature"]
            assert "thought_signature" not in google

    def test_nothing_is_reported_for_these_parts(self):
        sink = WarningSink()
        with recording_to(sink):
            _converter().response_from_provider(_RESPONSE)

        assert list(sink) == []

    def test_a_history_turn_reads_the_same_way(self):
        ir: Any = _converter().request_from_provider(_history(_PARTS))

        turn = next(m for m in ir["messages"] if m["role"] == "assistant")
        assert [p["type"] for p in turn["content"][:2]] == ["tool_call", "tool_result"]
        assert turn["content"][0]["tool_type"] == "mcp"

    def test_a_tool_name_without_a_server_has_no_group(self):
        part = {"toolCall": {"id": "c", "toolName": "echo", "args": {}}}

        (call,) = _ir_turn(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [part]},
                        "finishReason": "STOP",
                    }
                ]
            }
        )[:1]

        assert call["tool_name"] == "echo"
        assert "tool_group" not in call

    def test_is_error_in_the_result_json_is_the_error_flag(self):
        response = {
            "call_tool_result_json": json.dumps(
                {"isError": True, "content": [{"type": "text", "text": "boom"}]}
            )
        }
        parts = [
            {"toolCall": {"id": "c", "toolName": "ex:echo", "args": {}}},
            {"toolResponse": {"id": "c", "response": response}},
        ]

        content = _ir_turn(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": parts},
                        "finishReason": "STOP",
                    }
                ]
            }
        )

        assert content[1]["result"] == "boom"
        assert content[1]["is_error"] is True

    def test_the_snake_case_spelling_reads_too(self):
        parts = [
            {"tool_call": {"id": "c", "tool_name": "ex:echo", "args": {"a": 1}}},
            {"tool_response": {"id": "c", "response": {"result": "x"}}},
        ]

        content = _ir_turn(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": parts},
                        "finishReason": "STOP",
                    }
                ]
            }
        )

        assert content[0]["tool_group"] == "ex" and content[0]["tool_input"] == {"a": 1}
        assert content[1]["tool_type"] == "mcp"


class TestTheFlag:
    def test_the_flag_is_read_into_the_request_and_the_context(self):
        context = ConversionContext()

        ir: Any = _converter().request_from_provider(_REQUEST, context=context)

        assert ir["provider_extensions"]["include_server_side_tool_invocations"] is True
        assert ir["provider_extensions"]["_owner"] == "google_generate"
        assert context.options["include_server_side_tool_invocations"] is True

    def test_the_snake_case_spelling_is_read_too(self):
        body = {
            "contents": _REQUEST["contents"],
            "tool_config": {"include_server_side_tool_invocations": True},
        }
        context = ConversionContext()

        ir: Any = _converter().request_from_provider(body, context=context)

        assert ir["provider_extensions"]["include_server_side_tool_invocations"] is True
        assert context.options["include_server_side_tool_invocations"] is True

    def test_a_request_without_the_flag_has_none(self):
        body = {k: v for k, v in _REQUEST.items() if k != "toolConfig"}
        context = ConversionContext()

        ir: Any = _converter().request_from_provider(body, context=context)

        assert "provider_extensions" not in ir
        assert "include_server_side_tool_invocations" not in context.options

    def test_a_false_flag_does_not_expose_the_calls(self):
        body = dict(_REQUEST, toolConfig={"includeServerSideToolInvocations": False})
        context = ConversionContext()

        _converter().request_from_provider(body, context=context)

        assert "include_server_side_tool_invocations" not in context.options

    def test_a_google_target_writes_the_flag_into_tool_config(self):
        ir: Any = _converter().request_from_provider(_REQUEST)

        out, _ = _converter().request_to_provider(ir)

        config = out["config"]
        assert config["tool_config"]["include_server_side_tool_invocations"] is True
        assert "include_server_side_tool_invocations" not in config

    def test_another_target_reports_the_flag_instead_of_sending_it(self):
        pipe = ConversionPipeline("google_generate", "messages", baseline=False)

        out = pipe.convert_request(copy.deepcopy(_REQUEST))

        assert "include_server_side_tool_invocations" not in json.dumps(out)
        assert any(
            "include_server_side_tool_invocations" in str(w) for w in pipe.warnings
        )


class TestTheResponseLeg:
    @staticmethod
    def _write(body: dict[str, Any], *, flag: bool) -> list[dict[str, Any]]:
        converter = _converter()
        ir: Any = converter.response_from_provider(body)
        context = ConversionContext()
        if flag:
            context.options["include_server_side_tool_invocations"] = True
        out = converter.response_to_provider(ir, context=context)
        return out["candidates"][0]["content"]["parts"]

    def test_a_client_that_asked_gets_the_parts_like_the_real_api(self):
        parts = self._write(_RESPONSE, flag=True)

        assert [next(k for k in p if k != "thoughtSignature") for p in parts] == [
            "toolCall",
            "toolResponse",
            "text",
        ]
        assert parts[0]["toolCall"]["toolName"] == _NAME
        assert parts[0]["toolCall"]["id"] == _CALL["toolCall"]["id"]
        assert parts[0]["toolCall"]["args"] == {"repoName": "facebook/react"}
        assert parts[1]["toolResponse"]["id"] == _CALL["toolCall"]["id"]
        payload = json.loads(
            parts[1]["toolResponse"]["response"]["call_tool_result_json"]
        )
        assert "React Repository Overview" in payload["content"][0]["text"]
        assert parts[0]["thoughtSignature"] == _CALL["thoughtSignature"]
        assert parts[1]["thoughtSignature"] == _RESULT["thoughtSignature"]

    def test_a_client_that_did_not_ask_gets_text_only(self):
        parts = self._write(_RESPONSE, flag=False)

        assert [next(k for k in p if k != "thoughtSignature") for p in parts] == [
            "text"
        ]

    def test_the_text_only_turn_is_what_the_api_answers_without_the_flag(self):
        real = [p for p in _NO_FLAG["candidates"][0]["content"]["parts"]]
        assert all("text" in p for p in real)

        parts = self._write(_RESPONSE, flag=False)

        assert all("text" in p for p in parts)

    def test_a_call_without_a_result_is_written_alone(self):
        body = copy.deepcopy(_RESPONSE)
        del body["candidates"][0]["content"]["parts"][1]

        parts = self._write(body, flag=True)

        assert [next(k for k in p if k != "thoughtSignature") for p in parts] == [
            "toolCall",
            "text",
        ]

    def test_a_pipeline_gives_a_flagged_client_the_parts(self):
        body = {
            "id": "resp_1",
            "object": "response",
            "status": "completed",
            "model": "m",
            "output": [
                {
                    "type": "mcp_call",
                    "id": "mcp_1",
                    "server_label": "wiki",
                    "name": "search",
                    "arguments": '{"q": "x"}',
                    "output": "found",
                    "status": "completed",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        pipe = ConversionPipeline("google_generate", "open_responses")
        pipe.convert_request(copy.deepcopy(_REQUEST))

        out = pipe.convert_response(body)

        parts = out["candidates"][0]["content"]["parts"]
        assert [next(iter(p)) for p in parts] == ["toolCall", "toolResponse"]
        assert parts[0]["toolCall"]["toolName"] == "wiki:search"


class TestHistory:
    def test_a_turn_is_written_as_a_function_pair_with_the_colon_name(self):
        ir: Any = _converter().request_from_provider(_history(_PARTS))

        out, _ = _converter().request_to_provider(ir)

        contents = out["contents"]
        call = next(p for c in contents for p in c["parts"] if "functionCall" in p)
        answer = next(
            p for c in contents for p in c["parts"] if "functionResponse" in p
        )
        assert call["functionCall"]["name"] == _NAME
        assert call["functionCall"]["args"] == {"repoName": "facebook/react"}
        assert call["functionCall"]["id"] == _CALL["toolCall"]["id"]
        assert answer["functionResponse"]["name"] == _NAME
        assert answer["functionResponse"]["id"] == _CALL["toolCall"]["id"]
        response = answer["functionResponse"]["response"]
        assert list(response) == ["call_tool_result_json"]
        assert "React Repository Overview" in response["call_tool_result_json"]

    def test_the_call_and_its_answer_are_adjacent_turns(self):
        ir: Any = _converter().request_from_provider(_history(_PARTS))

        out, _ = _converter().request_to_provider(ir)

        kinds = [
            (c["role"], [next(iter(p)) for p in c["parts"]]) for c in out["contents"]
        ]
        model = next(i for i, (_, k) in enumerate(kinds) if "functionCall" in k)
        assert kinds[model + 1] == ("user", ["functionResponse"])

    def test_no_tool_call_or_tool_response_part_is_written_in_history(self):
        ir: Any = _converter().request_from_provider(_history(_PARTS))

        out, _ = _converter().request_to_provider(ir)

        text = json.dumps(out)
        assert "toolCall" not in text and "toolResponse" not in text

    def test_an_error_result_keeps_its_flag_in_the_json(self):
        ir: Any = _converter().request_from_provider(_history(_PARTS))
        result = next(
            p
            for m in ir["messages"]
            for p in m["content"]
            if p["type"] == "tool_result"
        )
        result["is_error"] = True

        out, _ = _converter().request_to_provider(ir)

        answer = next(
            p for c in out["contents"] for p in c["parts"] if "functionResponse" in p
        )
        payload = json.loads(
            answer["functionResponse"]["response"]["call_tool_result_json"]
        )
        assert payload["isError"] is True

    def test_a_call_that_names_no_server_is_reported(self):
        ir: Any = _converter().request_from_provider(_history(_PARTS))
        call = next(
            p for m in ir["messages"] for p in m["content"] if p["type"] == "tool_call"
        )
        del call["tool_group"]
        sink = WarningSink()

        with recording_to(sink):
            out, _ = _converter().request_to_provider(ir)

        fn = next(p for c in out["contents"] for p in c["parts"] if "functionCall" in p)
        assert fn["functionCall"]["name"] == "read_wiki_structure"
        assert [w.code for w in sink] == [DOWNGRADED]

    def test_a_native_pipeline_writes_the_colon_name(self, native_google):
        pipe = ConversionPipeline("google_generate", native_google, baseline=False)

        out = pipe.convert_request(_history(_PARTS))

        names = [
            p["functionCall"]["name"]
            for c in out["contents"]
            for p in c["parts"]
            if "functionCall" in p
        ]
        assert names == [_NAME]

    def test_a_target_without_mcp_gets_the_bare_function_pair(self):
        pipe = ConversionPipeline("google_generate", "google_generate", baseline=False)

        out = pipe.convert_request(_history(_PARTS))

        names = [
            p["functionCall"]["name"]
            for c in out["contents"]
            for p in c["parts"]
            if "functionCall" in p
        ]
        assert names == ["read_wiki_structure"]

    def test_a_responses_mcp_call_is_written_as_the_pair_for_a_native_shim(
        self, native_google
    ):
        body = {
            "model": "m",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {
                    "type": "mcp_call",
                    "id": "mcp_1",
                    "server_label": "wiki",
                    "name": "search",
                    "arguments": '{"q": "x"}',
                    "output": "found it",
                    "status": "completed",
                },
            ],
        }
        pipe = ConversionPipeline("open_responses", native_google, baseline=False)

        out = pipe.convert_request(body)

        parts = [p for c in out["contents"] for p in c["parts"]]
        call = next(p for p in parts if "functionCall" in p)
        answer = next(p for p in parts if "functionResponse" in p)
        assert call["functionCall"]["name"] == "wiki:search"
        assert answer["functionResponse"]["name"] == "wiki:search"
        payload = json.loads(
            answer["functionResponse"]["response"]["call_tool_result_json"]
        )
        assert payload["content"][0]["text"] == "found it"
