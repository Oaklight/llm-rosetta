"""Anthropic's MCP connector blocks in the IR and back (#1862).

``mcp_tool_use``, ``mcp_tool_result`` and ``mcp_tool_listing`` used to be read
as follows: the call was dropped without a word, the result became a built-in
server tool's result (``intrinsic``), and a Responses target wrote it as an
orphan ``function_call_output``.  They now read as an MCP call with its inline
result and a listing, the same IR a Responses ``mcp_call`` is, so every
dialect gets the call it can replay.

The blocks and the API's rules about them come from a live capture
(``tests/fixtures/anthropic_mcp_live.json``).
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
from llm_rosetta.converters.llm.messages import MessagesConverter
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.shims import register_shim, unregister_shim

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2] / "fixtures" / "anthropic_mcp_live.json"
    ).read_text(encoding="utf-8")
)
_WITH_LISTING: list[dict[str, Any]] = _LIVE["response_with_listing"]["content"]
_WITHOUT_LISTING: list[dict[str, Any]] = _LIVE["response_without_listing"]["content"]

_NATIVE = "__mcp_native_messages__"
_OPENAI = "openai--open_responses"


@pytest.fixture()
def native_messages():
    """A Messages shim that takes MCP natively (Anthropic's declares nothing yet)."""
    register_shim(
        ProviderShim(name=_NATIVE, format="messages", tools=ToolsConfig(mcp="native"))
    )
    yield _NATIVE
    unregister_shim(_NATIVE)


def _blocks(kind: str, content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [block for block in content if block["type"] == kind]


def _history(content: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "claude-test",
        "max_tokens": 100,
        "messages": [
            {"role": "user", "content": "read the react wiki structure"},
            {"role": "assistant", "content": copy.deepcopy(content)},
            {"role": "user", "content": "which section is the compiler?"},
        ],
    }


def _read(body: dict[str, Any]) -> Any:
    return MessagesConverter().request_from_provider(body)


def _write(ir: Any) -> dict[str, Any]:
    out, _ = MessagesConverter().request_to_provider(ir)
    return out


def _assistant(body: dict[str, Any]) -> list[dict[str, Any]]:
    return next(m for m in body["messages"] if m["role"] == "assistant")["content"]


class TestTheReader:
    def test_a_live_turn_reads_as_a_listing_a_call_and_its_inline_result(self):
        ir = _read(_history(_WITH_LISTING))

        turn = next(m for m in ir["messages"] if m["role"] == "assistant")
        kinds = [part["type"] for part in turn["content"]]
        assert kinds[:3] == ["mcp_listing", "tool_call", "tool_result"]
        listing, call, result = turn["content"][:3]
        assert listing["server"] == "deepwiki"
        assert {tool["name"] for tool in listing["tools"]} == {
            "ask_wiki_question",
            "read_wiki_contents",
            "read_wiki_structure",
        }
        assert call["tool_type"] == "mcp"
        assert call["tool_group"] == "deepwiki"
        assert call["tool_name"] == "read_wiki_structure"
        assert call["tool_input"] == {"repoName": "facebook/react"}
        assert result["tool_type"] == "mcp"
        assert result["tool_call_id"] == call["tool_call_id"]
        assert result["is_error"] is False

    def test_the_result_is_not_moved_out_of_the_turn(self):
        """Not a client result: no ``tool`` message is made for it."""
        ir = _read(_history(_WITHOUT_LISTING))

        assert [m["role"] for m in ir["messages"]] == ["user", "assistant", "user"]

    def test_the_result_is_not_a_built_in_server_tool_result(self):
        ir = _read(_history(_WITHOUT_LISTING))

        result = next(
            part
            for m in ir["messages"]
            for part in m["content"]
            if part["type"] == "tool_result"
        )
        assert result["tool_type"] == "mcp"
        assert "intrinsic_kind" not in result

    def test_an_error_result_keeps_its_flag(self):
        content = copy.deepcopy(_WITHOUT_LISTING)
        _blocks("mcp_tool_result", content)[0]["is_error"] = True

        ir = _read(_history(content))

        result = next(
            part
            for m in ir["messages"]
            for part in m["content"]
            if part["type"] == "tool_result"
        )
        assert result["is_error"] is True


class TestMessagesToMessages:
    def test_the_pair_is_written_back_as_it_was_read(self):
        written = _write(_read(_history(_WITHOUT_LISTING)))

        assert _assistant(written)[:2] == _WITHOUT_LISTING[:2]

    def test_the_text_after_the_pair_survives(self):
        written = _write(_read(_history(_WITHOUT_LISTING)))

        assert [b["type"] for b in _assistant(written)] == [
            b["type"] for b in _WITHOUT_LISTING
        ]

    def test_an_error_flag_is_written_back(self):
        content = copy.deepcopy(_WITHOUT_LISTING)
        _blocks("mcp_tool_result", content)[0]["is_error"] = True

        written = _write(_read(_history(content)))

        assert _blocks("mcp_tool_result", _assistant(written))[0]["is_error"] is True

    def test_a_listing_is_dropped_with_a_report(self):
        """The API refuses a listing block without the 2026-09-15 beta tag."""
        records = WarningSink()
        with recording_to(records):
            written = _write(_read(_history(_WITH_LISTING)))

        assert _blocks("mcp_tool_listing", _assistant(written)) == []
        assert [r.code for r in records if r.subject == "deepwiki"] == [DROPPED]

    def test_a_native_pipeline_writes_the_blocks(self, native_messages):
        pipe = ConversionPipeline("messages", native_messages, baseline=False)

        out = pipe.convert_request(_history(_WITHOUT_LISTING))

        assert _assistant(out)[:2] == _WITHOUT_LISTING[:2]

    def test_a_target_without_mcp_gets_a_function_pair(self):
        pipe = ConversionPipeline("messages", "messages", baseline=False)

        out = pipe.convert_request(_history(_WITHOUT_LISTING))

        assistant = _assistant(out)
        assert assistant[0]["type"] == "tool_use"
        assert assistant[0]["name"] == "read_wiki_structure"
        results = [
            block
            for message in out["messages"]
            for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result"
        ]
        assert [r["tool_use_id"] for r in results] == [assistant[0]["id"]]


class TestMessagesToResponses:
    def test_a_responses_target_that_takes_mcp_gets_an_mcp_call(self):
        pipe = ConversionPipeline("messages", _OPENAI, baseline=False)

        out = pipe.convert_request(_history(_WITH_LISTING))

        calls = [i for i in out["input"] if i.get("type") == "mcp_call"]
        assert len(calls) == 1
        assert calls[0]["server_label"] == "deepwiki"
        assert calls[0]["name"] == "read_wiki_structure"
        assert calls[0]["status"] == "completed"
        assert "React Repository Overview" in calls[0]["output"]
        listings = [i for i in out["input"] if i.get("type") == "mcp_list_tools"]
        assert [i["server_label"] for i in listings] == ["deepwiki"]

    def test_the_call_is_not_left_as_an_orphan_output(self):
        pipe = ConversionPipeline("messages", "open_responses", baseline=False)

        out = pipe.convert_request(_history(_WITH_LISTING))

        calls = {i["call_id"] for i in out["input"] if i["type"] == "function_call"}
        outputs = [i for i in out["input"] if i["type"] == "function_call_output"]
        assert len(outputs) == 1
        assert {o["call_id"] for o in outputs} <= calls

    def test_an_error_result_reaches_a_responses_target_as_an_error(self):
        content = copy.deepcopy(_WITHOUT_LISTING)
        _blocks("mcp_tool_result", content)[0]["is_error"] = True
        pipe = ConversionPipeline("messages", _OPENAI, baseline=False)

        out = pipe.convert_request(_history(content))

        (call,) = [i for i in out["input"] if i.get("type") == "mcp_call"]
        assert call["status"] == "failed"
        assert "error" in call

    def test_a_responses_mcp_call_is_written_as_the_blocks(self, native_messages):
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
        pipe = ConversionPipeline("open_responses", native_messages, baseline=False)

        out = pipe.convert_request(body)

        assistant = _assistant(out)
        assert assistant[0] == {
            "type": "mcp_tool_use",
            "id": "mcp_1",
            "name": "search",
            "server_name": "wiki",
            "input": {"q": "x"},
        }
        assert assistant[1]["type"] == "mcp_tool_result"
        assert assistant[1]["tool_use_id"] == "mcp_1"
        assert assistant[1]["content"] == "found it"


class TestWhatCannotBeWrittenNatively:
    """Anthropic refuses a half pair, and the call must name its server."""

    @staticmethod
    def _ir(*, group: str | None, with_result: bool) -> dict[str, Any]:
        call: dict[str, Any] = {
            "type": "tool_call",
            "tool_call_id": "c1",
            "tool_name": "search",
            "tool_input": {"q": "x"},
            "tool_type": "mcp",
        }
        if group:
            call["tool_group"] = group
        content: list[Any] = [call]
        if with_result:
            content.append(
                {
                    "type": "tool_result",
                    "tool_call_id": "c1",
                    "result": "found",
                    "tool_type": "mcp",
                }
            )
        return {
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": content},
            ],
        }

    def test_a_call_that_names_no_server_becomes_a_function_pair_with_a_report(self):
        records = WarningSink()
        with recording_to(records):
            written = _write(self._ir(group=None, with_result=True))

        blocks = [b for m in written["messages"] for b in m["content"]]
        assert "mcp_tool_use" not in {b["type"] for b in blocks}
        assert [b["type"] for b in blocks if b["type"] != "text"] == [
            "tool_use",
            "tool_result",
        ]
        assert [r.code for r in records] == [DOWNGRADED]

    def test_a_call_without_a_result_is_written_as_a_function_with_a_report(self):
        records = WarningSink()
        with recording_to(records):
            written = _write(self._ir(group="wiki", with_result=False))

        assert _assistant(written)[0]["type"] == "tool_use"
        assert [r.code for r in records] == [DOWNGRADED]

    def test_a_result_in_a_tool_message_is_moved_into_the_turn(self):
        ir = self._ir(group="wiki", with_result=False)
        ir["messages"].append(
            {
                "role": "tool",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_call_id": "c1",
                        "result": "found",
                        "tool_type": "mcp",
                    }
                ],
            }
        )

        written = _write(ir)

        assert [b["type"] for b in _assistant(written)] == [
            "mcp_tool_use",
            "mcp_tool_result",
        ]
        assert [m["role"] for m in written["messages"]] == ["user", "assistant"]


class TestTheResponseLeg:
    def test_a_response_with_mcp_blocks_reads_and_writes_them(self):
        converter = MessagesConverter()
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": copy.deepcopy(_WITHOUT_LISTING),
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

        ir: Any = converter.response_from_provider(body)
        out = converter.response_to_provider(ir)

        assert out["content"][:2] == _WITHOUT_LISTING[:2]
        assert [b["type"] for b in out["content"]] == [
            b["type"] for b in _WITHOUT_LISTING
        ]

    def test_the_listing_is_not_written_to_a_client_without_the_beta(self):
        converter = MessagesConverter()
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": copy.deepcopy(_WITH_LISTING),
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

        out = converter.response_to_provider(converter.response_from_provider(body))

        assert [b["type"] for b in out["content"]] == [
            b["type"] for b in _WITHOUT_LISTING
        ]


def _reply_through(pipe: ConversionPipeline, body: dict[str, Any]) -> dict[str, Any]:
    """Convert an upstream reply for a Messages client that asked something."""
    pipe.convert_request(
        {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "q"}]}
    )
    return pipe.convert_response(body)


class TestTheTurnEndsWhenItsCallWasRun:
    """A call run in the turn is not a ``tool_use`` the client must answer."""

    @staticmethod
    def _reply(content: list[dict[str, Any]], stop_reason: str) -> dict[str, Any]:
        return {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": copy.deepcopy(content),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    def test_messages_to_messages_stays_end_turn(self):
        pipe = ConversionPipeline("messages", "messages", baseline=False)

        out = _reply_through(pipe, self._reply(_WITHOUT_LISTING, "end_turn"))

        assert out["stop_reason"] == "end_turn"

    def test_a_responses_reply_with_an_mcp_call_is_end_turn_for_messages(self):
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
                    "arguments": "{}",
                    "output": "found",
                    "status": "completed",
                },
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        pipe = ConversionPipeline("messages", "open_responses", baseline=False)

        out = _reply_through(pipe, body)

        assert [b["type"] for b in out["content"]][:2] == [
            "mcp_tool_use",
            "mcp_tool_result",
        ]
        assert out["stop_reason"] == "end_turn"

    def test_a_plain_tool_use_beside_an_mcp_pair_still_stops_on_tool_use(self):
        content = [
            *copy.deepcopy(_WITHOUT_LISTING[:2]),
            {"type": "tool_use", "id": "toolu_1", "name": "get_time", "input": {}},
        ]
        pipe = ConversionPipeline("messages", "messages", baseline=False)

        out = _reply_through(pipe, self._reply(content, "tool_use"))

        assert out["stop_reason"] == "tool_use"


class TestACallStillToRunOnTheResponseLeg:
    """The gateway's loop finds a pending MCP call by its block (#1862).

    In history a call without its result is a 400 and is written as a plain
    function; in a response it is a call nobody ran yet, so it is written as a
    ``mcp_tool_use`` alone and the turn stays a ``tool_use`` stop.
    """

    @staticmethod
    def _pending_reply() -> dict[str, Any]:
        return {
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
                    "status": "in_progress",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }

    def test_a_call_without_a_result_is_written_as_a_bare_mcp_tool_use(self):
        pipe = ConversionPipeline("messages", "open_responses", baseline=False)

        out = _reply_through(pipe, self._pending_reply())

        # ``preserve`` mode may echo the source item's own keys (``status``)
        # onto the block by position; the block's fields are what is pinned.
        assert [b["type"] for b in out["content"]] == ["mcp_tool_use"]
        block = out["content"][0]
        assert {k: block[k] for k in ("id", "name", "server_name", "input")} == {
            "id": "mcp_1",
            "name": "search",
            "server_name": "wiki",
            "input": {"q": "x"},
        }

    def test_the_turn_still_stops_on_tool_use(self):
        pipe = ConversionPipeline("messages", "open_responses", baseline=False)

        out = _reply_through(pipe, self._pending_reply())

        assert out["stop_reason"] == "tool_use"

    def test_a_pending_call_beside_a_finished_pair_keeps_the_turn_open(self):
        converter = MessagesConverter()
        ir: Any = converter.response_from_provider(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": copy.deepcopy(_WITHOUT_LISTING[:2]),
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
        message = ir["choices"][0]["message"]
        message["content"].append(
            {
                "type": "tool_call",
                "tool_call_id": "pending",
                "tool_name": "search",
                "tool_input": {},
                "tool_type": "mcp",
                "tool_group": "wiki",
            }
        )
        ir["choices"][0]["finish_reason"] = {"reason": "tool_calls"}

        out = converter.response_to_provider(ir)

        assert [b["type"] for b in out["content"]] == [
            "mcp_tool_use",
            "mcp_tool_result",
            "mcp_tool_use",
        ]
        assert out["stop_reason"] == "tool_use"

    def test_a_pending_call_that_names_no_server_is_not_a_mcp_tool_use(self):
        converter = MessagesConverter()
        ir: Any = converter.response_from_provider(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [{"type": "text", "text": "x"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
        ir["choices"][0]["message"]["content"].append(
            {
                "type": "tool_call",
                "tool_call_id": "pending",
                "tool_name": "search",
                "tool_input": {},
                "tool_type": "mcp",
            }
        )

        out = converter.response_to_provider(ir)

        assert [b["type"] for b in out["content"]] == ["text", "tool_use"]
