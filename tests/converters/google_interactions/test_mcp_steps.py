"""Interactions' ``mcp_server_tool_call`` and ``mcp_server_tool_result`` steps (#1862).

The reader used to drop both steps without a word (the pair left no trace in
the IR), so a history with an MCP call lost the call and its answer on every
target, and a reply lost them on the way out.  They now read as an MCP call
(``tool_type: "mcp"``, ``tool_group`` the server) with its inline result, the
IR a Responses ``mcp_call`` is, and an Interactions target gets the steps back.

The steps and the API's rules about them come from a live capture
(``tests/fixtures/google_interactions_mcp_live.json``).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.contracts.shim import ProviderShim, ToolsConfig
from llm_rosetta.conversion_warnings import (
    DOWNGRADED,
    DROPPED,
    WarningSink,
    recording_to,
)
from llm_rosetta.converters.llm.google_interactions import (
    GoogleInteractionsConverter,
)
from llm_rosetta.ir.context import StreamContext
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.shims import register_shim, unregister_shim

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
_LIVE = json.loads(
    (_FIXTURES / "google_interactions_mcp_live.json").read_text(encoding="utf-8")
)
_STREAM = json.loads(
    (_FIXTURES / "google_interactions_mcp_live_stream.json").read_text(encoding="utf-8")
)["events"]
_STEPS: list[dict[str, Any]] = _LIVE["response"]["steps"]
_CALL, _RESULT = _STEPS[0], _STEPS[1]

_NATIVE = "__mcp_native_interactions__"
_OPENAI = "openai--open_responses"


@pytest.fixture()
def native_interactions():
    """An Interactions shim that takes MCP natively (Google's declares none yet)."""
    register_shim(
        ProviderShim(
            name=_NATIVE, format="google_interactions", tools=ToolsConfig(mcp="native")
        )
    )
    yield _NATIVE
    unregister_shim(_NATIVE)


def _history(steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "gemini-test",
        "input": [
            {"type": "user_input", "content": [{"type": "text", "text": "read it"}]},
            *copy.deepcopy(steps),
            {"type": "user_input", "content": [{"type": "text", "text": "and?"}]},
        ],
    }


def _read(body: dict[str, Any]) -> Any:
    return GoogleInteractionsConverter().request_from_provider(body)


def _write(ir: Any) -> dict[str, Any]:
    out, _ = GoogleInteractionsConverter().request_to_provider(ir)
    return out


def _mcp_steps(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in body["input"] if s["type"].startswith("mcp_server_tool_")]


def _text_of(step: dict[str, Any]) -> str:
    payload = json.loads(step["result"]["call_tool_result_json"])
    return "\n".join(b["text"] for b in payload["content"])


class TestTheReader:
    def test_a_live_pair_reads_as_an_mcp_call_with_its_inline_result(self):
        ir = _read(_history(_STEPS))

        turn = next(m for m in ir["messages"] if m["role"] == "assistant")
        call, result = turn["content"][0], turn["content"][1]
        assert call["type"] == "tool_call"
        assert call["tool_type"] == "mcp"
        assert call["tool_group"] == "deepwiki"
        assert call["tool_name"] == "read_wiki_structure"
        assert call["tool_input"] == {"repoName": "facebook/react"}
        assert call["provider_metadata"]["google"]["mcp_signature"]
        assert "thought_signature" not in call["provider_metadata"]["google"]
        assert result["type"] == "tool_result"
        assert result["tool_type"] == "mcp"
        assert result["tool_call_id"] == call["tool_call_id"]
        assert "React Repository Overview" in result["result"]
        assert not result.get("is_error")

    def test_the_result_is_not_moved_into_a_tool_message(self):
        ir = _read(_history(_STEPS))

        assert "tool" not in [m["role"] for m in ir["messages"]]

    def test_an_is_error_result_keeps_its_flag(self):
        result = dict(
            _RESULT,
            result={
                "call_tool_result_json": json.dumps(
                    {"isError": True, "content": [{"type": "text", "text": "boom"}]}
                )
            },
        )

        ir = _read(_history([_CALL, result]))

        part = ir["messages"][1]["content"][1]
        assert part["result"] == "boom"
        assert part["is_error"] is True

    @pytest.mark.parametrize(
        "name",
        [
            "deepwiki:read_wiki_structure",
            "deepwiki_read_wiki_structure",
            "read_wiki_structure",
        ],
    )
    def test_every_spelling_of_the_name_reads_as_the_bare_tool(self, name):
        ir = _read(_history([dict(_CALL, name=name), dict(_RESULT, name=name)]))

        assert ir["messages"][1]["content"][0]["tool_name"] == "read_wiki_structure"

    def test_a_plain_string_result_is_kept_as_the_text(self):
        ir = _read(_history([_CALL, dict(_RESULT, result="4 React Compiler")]))

        assert ir["messages"][1]["content"][1]["result"] == "4 React Compiler"


class TestInteractionsToInteractions:
    def test_a_native_pipeline_writes_the_steps_back(self, native_interactions):
        pipe = ConversionPipeline(
            "google_interactions", native_interactions, baseline=False
        )

        out = pipe.convert_request(_history(_STEPS))

        call, result = _mcp_steps(out)
        assert call["type"] == "mcp_server_tool_call"
        assert call["name"] == "deepwiki:read_wiki_structure"
        assert call["server_name"] == "deepwiki"
        assert call["arguments"] == {"repoName": "facebook/react"}
        assert call["signature"] == _CALL["signature"]
        assert call["id"] == _CALL["id"]
        assert result["type"] == "mcp_server_tool_result"
        assert result["call_id"] == _CALL["id"]
        assert result["name"] == "deepwiki:read_wiki_structure"
        assert result["server_name"] == "deepwiki"
        assert result["signature"] == _RESULT["signature"]
        assert _text_of(result) == _text_of(_RESULT)

    def test_an_is_error_flag_is_written_back(self, native_interactions):
        result = dict(
            _RESULT,
            result={
                "call_tool_result_json": json.dumps(
                    {"isError": True, "content": [{"type": "text", "text": "boom"}]}
                )
            },
        )
        pipe = ConversionPipeline(
            "google_interactions", native_interactions, baseline=False
        )

        out = pipe.convert_request(_history([_CALL, result]))

        payload = json.loads(_mcp_steps(out)[1]["result"]["call_tool_result_json"])
        assert payload["isError"] is True

    def test_a_target_without_mcp_gets_a_function_pair(self):
        pipe = ConversionPipeline(
            "google_interactions", "google_interactions", baseline=False
        )

        out = pipe.convert_request(_history(_STEPS))

        assert _mcp_steps(out) == []
        kinds = [s["type"] for s in out["input"]]
        assert "function_call" in kinds and "function_result" in kinds
        call = next(s for s in out["input"] if s["type"] == "function_call")
        result = next(s for s in out["input"] if s["type"] == "function_result")
        assert call["name"] == "read_wiki_structure"
        assert result["call_id"] == call["id"] == _CALL["id"]
        assert result["name"] == "read_wiki_structure"

    def test_the_mcp_signature_is_not_replayed_on_a_function_call(self):
        """The API refuses an MCP step's signature on a ``function_call``.

        Measured: a rebuilt ``function_call`` carrying the MCP step's own
        signature is a 400 (``Request contains an invalid argument``); with the
        dummy signature the converter injects for a foreign one it is accepted.
        """
        pipe = ConversionPipeline(
            "google_interactions", "google_interactions", baseline=False
        )

        out = pipe.convert_request(_history(_STEPS))

        call = next(s for s in out["input"] if s["type"] == "function_call")
        assert call["signature"] != _CALL["signature"]
        assert call["signature"] == "skip_thought_signature_validator"

    def test_a_call_that_names_no_server_is_a_function_call_with_a_report(self):
        ir = _read(_history([_CALL, _RESULT]))
        for part in ir["messages"][1]["content"]:
            part.pop("tool_group", None)
        sink = WarningSink()

        with recording_to(sink):
            out = _write(ir)

        assert _mcp_steps(out) == []
        assert [w.code for w in sink] == [DOWNGRADED]
        assert "function_call" in [s["type"] for s in out["input"]]

    def test_a_result_that_cannot_be_named_is_dropped_with_a_report(self):
        """Past the pairing pass (a caller of the step writer), no name, no step."""
        from llm_rosetta.converters.llm.google_interactions.message_ops import (
            GoogleInteractionsMessageOps,
        )

        result = {
            "type": "tool_result",
            "tool_call_id": "c1",
            "result": "x",
            "tool_type": "mcp",
        }
        sink = WarningSink()

        with recording_to(sink):
            steps = GoogleInteractionsMessageOps().ir_messages_to_p_steps(
                [{"role": "assistant", "content": [result]}]
            )

        assert steps == []
        assert [w.code for w in sink] == [DROPPED]

    def test_a_non_text_result_block_is_written_as_text_with_a_report(self):
        ir = _read(_history([_CALL, _RESULT]))
        ir["messages"][1]["content"][1]["result"] = [
            {"type": "text", "text": "line"},
            {"type": "image", "image_url": "https://x/y.png"},
        ]
        sink = WarningSink()

        with recording_to(sink):
            out = _write(ir)

        payload = json.loads(_mcp_steps(out)[1]["result"]["call_tool_result_json"])
        assert [b["type"] for b in payload["content"]] == ["text", "text"]
        assert [w.code for w in sink] == [DOWNGRADED]


class TestAcrossFormats:
    def test_a_responses_mcp_call_is_written_as_the_steps(self, native_interactions):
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
        pipe = ConversionPipeline("open_responses", native_interactions, baseline=False)

        out = pipe.convert_request(body)

        call, result = _mcp_steps(out)
        assert call["name"] == "wiki:search"
        assert call["arguments"] == {"q": "x"}
        assert call["id"] == result["call_id"] == "mcp_1"
        assert _text_of(result) == "found it"

    def test_the_pair_reaches_a_responses_target_as_an_mcp_call(self):
        pipe = ConversionPipeline("google_interactions", _OPENAI, baseline=False)

        out = pipe.convert_request(_history(_STEPS))

        (call,) = [i for i in out["input"] if i.get("type") == "mcp_call"]
        assert call["server_label"] == "deepwiki"
        assert call["name"] == "read_wiki_structure"
        assert call["status"] == "completed"
        assert "React Repository Overview" in call["output"]

    def test_the_pair_reaches_a_target_without_mcp_with_no_orphan_output(self):
        pipe = ConversionPipeline(
            "google_interactions", "open_responses", baseline=False
        )

        out = pipe.convert_request(_history(_STEPS))

        calls = {i["call_id"] for i in out["input"] if i["type"] == "function_call"}
        outputs = [i for i in out["input"] if i["type"] == "function_call_output"]
        assert len(outputs) == 1 and outputs[0]["call_id"] in calls


class TestTheResponseLeg:
    @staticmethod
    def _reply(steps: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "id": "v1_x",
            "status": "completed",
            "model": "gemini-test",
            "steps": copy.deepcopy(steps),
            "usage": {"total_input_tokens": 1, "total_output_tokens": 1},
        }

    @staticmethod
    def _through(body: dict[str, Any]) -> dict[str, Any]:
        pipe = ConversionPipeline("google_interactions", "google_interactions")
        pipe.convert_request({"model": "m", "input": "q"})
        return pipe.convert_response(body)

    def test_a_live_reply_keeps_its_pair_and_stays_completed(self):
        out = self._through(self._reply(_STEPS))

        kinds = [s["type"] for s in out["steps"]]
        assert kinds[:2] == ["mcp_server_tool_call", "mcp_server_tool_result"]
        assert out["status"] == "completed"
        assert out["steps"][0]["name"] == "deepwiki:read_wiki_structure"

    def test_a_pending_call_is_written_as_the_call_alone_and_needs_action(self):
        reply = {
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
                    "arguments": "{}",
                    "status": "in_progress",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        pipe = ConversionPipeline("google_interactions", "open_responses")
        pipe.convert_request({"model": "m", "input": "q"})

        out = pipe.convert_response(reply)

        assert [s["type"] for s in out["steps"]] == ["mcp_server_tool_call"]
        assert out["steps"][0]["name"] == "wiki:search"
        assert out["status"] == "requires_action"

    def test_a_responses_reply_with_a_finished_call_is_completed(self):
        reply = {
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
                    "arguments": "{}",
                    "output": "found",
                    "status": "completed",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        pipe = ConversionPipeline("google_interactions", "open_responses")
        pipe.convert_request({"model": "m", "input": "q"})

        out = pipe.convert_response(reply)

        assert [s["type"] for s in out["steps"]] == [
            "mcp_server_tool_call",
            "mcp_server_tool_result",
        ]
        assert out["status"] == "completed"


class TestTheStream:
    def test_the_real_stream_carries_the_pair_and_nothing_is_reported(self):
        # Flipped (#1862): this test said the stream carried no arguments and no
        # result, from a capture read only to its first 300 characters.  The
        # payload rides each step's ``step.delta``; see ``test_stream_mcp.py``.
        converter = GoogleInteractionsConverter()
        context = StreamContext()
        sink = WarningSink()
        context.warnings = sink
        events: list[Any] = []
        for chunk in _STREAM:
            events.extend(
                converter.stream_response_from_provider(chunk, context=context)
            )

        assert [
            e["type"] for e in events if e["type"] in ("tool_call_delta", "tool_result")
        ] == [
            "tool_call_delta",
            "tool_result",
        ]
        assert list(sink) == []
