"""Characterization of how the converters treat MCP today.

These tests pin what ``master`` does with MCP tool declarations, calls, results
and listings, so the tool-modelling fix (#1862) shows up as a deliberate diff in
this file and not as a surprise elsewhere.  They assert today's output,
including the behaviour that is known to be wrong or quiet:

* ``..._KNOWN_WRONG_...`` pins a defect.  The fix that corrects it must flip the
  assertion, not delete the test.
* ``..._KNOWN_QUIET_...`` pins a loss that records no warning.  A fix that makes
  the loss loud must flip it the same way.

Four areas, by wire format:

* (a) ``open_responses``: the ``mcp`` tool definition, ``mcp_call``,
  ``mcp_call_output``, ``mcp_list_tools`` and the approval items;
* (b) ``messages``: ``mcp_servers``, ``mcp_toolset``, ``mcp_tool_use`` and
  ``mcp_tool_result``;
* (c) ``chat_completions`` and the ACP lane: an ``mcp``-typed tool written as a
  plain function, and the ACP reader's ``mcp_<server>_`` prefix strip;
* (d) ``google_generate`` tool keys outside ``function_declarations``, and the
  ``google_interactions`` ``mcp_server`` tool and ``mcp_server_tool_*`` steps.

Not exercised, so nothing is asserted about them: the streaming path of every
MCP item, and a live upstream (every body below is hand-written).
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from llm_rosetta.converters.llm.acp.tool_ops import AcpToolOps
from llm_rosetta.converters.llm.chat_completions.tool_ops import ChatCompletionsToolOps
from llm_rosetta.converters.llm.open_responses.tool_ops import OpenResponsesToolOps
from llm_rosetta.pipeline import ConversionPipeline

# What the writer puts in place of a call whose result never arrived.
PLACEHOLDER_PREFIX = "[llm-rosetta: no tool output"

_RESPONSES_USER = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "hi"}],
}

#: One minimal request per source format, for the pipelines whose response leg
#: is under test (``convert_response`` needs ``convert_request`` first).
_REQUESTS: dict[str, dict[str, Any]] = {
    "open_responses": {"model": "m", "input": [_RESPONSES_USER]},
    "chat_completions": {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    "messages": {
        "model": "m",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "hi"}],
    },
    "google_interactions": {"model": "m", "input": "hi"},
}


def _request(src: str, dst: str, body: dict[str, Any]):
    pipe = ConversionPipeline(src, dst)
    return pipe, pipe.convert_request(copy.deepcopy(body))


def _response(src: str, dst: str, body: dict[str, Any]):
    """Convert *body*, a ``dst`` reply, back to the ``src`` format."""
    pipe = ConversionPipeline(src, dst)
    pipe.convert_request(copy.deepcopy(_REQUESTS[src]))
    return pipe, pipe.convert_response(copy.deepcopy(body))


def _records(pipe: ConversionPipeline) -> list[tuple[str, str, str]]:
    return [(w.code, w.leg, w.subject) for w in pipe.warnings]


def _types(items: list[dict[str, Any]]) -> list[str]:
    return [i.get("type", "") for i in items]


# ---------------------------------------------------------------------------
# (a) open_responses
# ---------------------------------------------------------------------------

MCP_TOOL = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "allowed_tools": ["ask_question"],
    "require_approval": "never",
}

MCP_CALL = {
    "type": "mcp_call",
    "id": "mcp_1",
    "server_label": "deepwiki",
    "name": "ask_question",
    "arguments": '{"q": 1}',
    "output": "answer",
    "status": "completed",
}
MCP_LIST = {
    "type": "mcp_list_tools",
    "id": "mcpl_1",
    "server_label": "deepwiki",
    "tools": [{"name": "ask_question", "input_schema": {"type": "object"}}],
}
MCP_APPROVAL = {
    "type": "mcp_approval_request",
    "id": "mcpr_1",
    "server_label": "deepwiki",
    "name": "ask_question",
    "arguments": "{}",
}
MCP_APPROVAL_RESPONSE = {
    "type": "mcp_approval_response",
    "approval_request_id": "mcpr_1",
    "approve": True,
}
MCP_CALL_OUTPUT = {"type": "mcp_call_output", "call_id": "mcp_1", "output": "answer"}

_ASSISTANT_MESSAGE = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "done", "annotations": []}],
}


def _responses_reply(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "m",
        "output": items,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def _history(*items: dict[str, Any]) -> dict[str, Any]:
    return {"model": "m", "input": [_RESPONSES_USER, *items]}


class TestOpenResponsesToolDefinition:
    @pytest.mark.parametrize(
        "dst", ["open_responses", "chat_completions", "messages"], ids=str
    )
    def test_a_server_mcp_tool_reads_into_a_tool_group_and_is_reported_unwritten(
        self, dst
    ):
        # Flipped (#1862 C1b): the declaration used to be dropped as a nameless
        # tool.  It is a group now; no writer carries it until C2, and says so.
        pipe, body = _request(
            "open_responses", dst, {"model": "m", "tools": [MCP_TOOL], "input": []}
        )
        assert "tools" not in body
        assert "tools" not in pipe.ir_request
        assert "deepwiki" in pipe.ir_request["tool_groups"]
        assert _records(pipe) == [("dropped", "request", "deepwiki")]

    def test_the_server_url_and_label_reach_the_ir_as_a_tool_group(self):
        # Flipped (#1862 C1b): the label, URL, allow-list and approval policy
        # have an IR home.
        pipe, _ = _request(
            "open_responses", "open_responses", {"model": "m", "tools": [MCP_TOOL]}
        )
        group = pipe.ir_request["tool_groups"]["deepwiki"]
        source = group["source"]
        assert source["origin"] == {"kind": "url", "value": MCP_TOOL["server_url"]}
        assert source["allowed_tools"] == ["ask_question"]
        assert source["approval"] == {"default": "never"}

    def test_a_named_mcp_tool_reads_as_an_ir_mcp_tool_without_its_label(self):
        ir: Any = OpenResponsesToolOps.p_tool_definition_to_ir(
            {"type": "mcp", "server_label": "label-s", "name": "echo"}
        )
        assert ir["type"] == "mcp"
        assert ir["name"] == "echo"
        assert "label-s" not in json.dumps(ir)

    def test_KNOWN_WRONG_a_named_mcp_tool_is_written_back_as_a_function(self):
        written = OpenResponsesToolOps.ir_tool_definition_to_p(
            {"type": "mcp", "name": "echo", "description": "d", "parameters": {}}
        )
        assert written["type"] == "function"
        assert written["name"] == "echo"
        assert "server_label" not in written


class TestOpenResponsesRequestHistory:
    def test_an_mcp_call_keeps_its_name_and_arguments(self):
        pipe, body = _request(
            "open_responses",
            "open_responses",
            _history(dict(MCP_CALL, output=None), MCP_CALL_OUTPUT),
        )
        # Flipped (#1862 E1a): a bare ``open_responses`` target cannot replay an
        # ``mcp_call``, so the call is rebuilt as the function call it amounts to.
        call = body["input"][1]
        assert call["type"] == "function_call"
        assert call["name"] == "ask_question"
        assert json.loads(call["arguments"]) == {"q": 1}
        assert pipe.ir_request["messages"][1]["content"][0]["tool_type"] == "function"

    def test_an_mcp_call_on_a_bare_target_is_a_function_call_without_a_server_label(
        self,
    ):
        _, body = _request(
            "open_responses",
            "open_responses",
            _history(dict(MCP_CALL, output=None), MCP_CALL_OUTPUT),
        )
        # Flipped (#1862 E1a): it used to come back as ``mcp_call`` labelled
        # ``default`` and ``calling``.
        call = body["input"][1]
        assert call["type"] == "function_call"
        assert (
            "server_label" not in call
            and "status" not in call
            or call["status"] != "calling"
        )

    def test_KNOWN_WRONG_an_mcp_call_output_comes_back_as_a_function_output(self):
        # The reader tags the result ``tool_type: mcp``; the writer has no
        # ``mcp_call_output`` branch.
        pipe, body = _request(
            "open_responses",
            "open_responses",
            _history(dict(MCP_CALL, output=None), MCP_CALL_OUTPUT),
        )
        assert pipe.ir_request["messages"][2]["content"][0]["tool_type"] == "mcp"
        assert body["input"][2]["type"] == "function_call_output"
        assert body["input"][2]["output"] == "answer"

    def test_the_inline_output_of_an_mcp_call_becomes_the_result_of_its_function_call(
        self,
    ):
        # Flipped (#1862 E1a): ``output`` on the call item is read as the
        # call's result, so no placeholder is made up and nothing is dropped.
        pipe, body = _request("open_responses", "open_responses", _history(MCP_CALL))
        assert [i["type"] for i in body["input"][1:]] == [
            "function_call",
            "function_call_output",
        ]
        assert body["input"][2]["output"] == "answer"
        assert PLACEHOLDER_PREFIX not in json.dumps(body)
        assert _records(pipe) == []

    def test_a_listing_in_history_is_read_and_written_back(self):
        # Flipped (#1862 C1c): it used to vanish from the history.
        # A target that takes MCP natively replays it; a bare one drops it.
        pipe, body = _request(
            "open_responses", "openai--open_responses", _history(MCP_LIST)
        )
        assert body["input"][-1]["type"] == "mcp_list_tools"
        assert _records(pipe) == []

        pipe, body = _request("open_responses", "open_responses", _history(MCP_LIST))
        assert "mcp_list_tools" not in json.dumps(body)
        assert _records(pipe) == [("dropped", "request", "deepwiki")]

    @pytest.mark.parametrize(
        "item",
        [MCP_APPROVAL, MCP_APPROVAL_RESPONSE],
        ids=["mcp_approval_request", "mcp_approval_response"],
    )
    def test_a_loose_approval_item_is_dropped_with_a_warning_by_a_target_that_cannot_replay_it(
        self, item
    ):
        # C1c read them as IR parts; E1a (#1862) drops them for a target that
        # does not take MCP natively.  With no call after them nothing settled
        # them, so the drop is reported (by server and tool, never arguments).
        # A settled approval goes silently, and a native target keeps them
        # (``tests/converters/test_mcp_call_items.py``).
        pipe, body = _request("open_responses", "open_responses", _history(item))
        assert _types(body["input"]) == ["message"]
        assert [r[0] for r in _records(pipe)] == ["dropped"]


class TestOpenResponsesResponseLeg:
    def test_an_mcp_call_item_is_read_back_as_an_mcp_call_with_its_output(self):
        # Flipped (#1862 E1b-2): it came back as a ``function_call`` and, since
        # E1a, a ``function_call_output`` beside it.  The call is MCP and the
        # Responses client gets it as one: its server, its arguments, its output.
        _, out = _response(
            "open_responses",
            "open_responses",
            _responses_reply([MCP_CALL, _ASSISTANT_MESSAGE]),
        )
        assert _types(out["output"]) == ["mcp_call", "message"]
        call = out["output"][0]
        assert call["name"] == "ask_question" and call["server_label"] == "deepwiki"
        assert json.loads(call["arguments"]) == {"q": 1}
        assert call["output"] == "answer" and call["status"] == "completed"

    def test_an_mcp_call_item_in_a_reply_is_read_and_written_without_a_warning(
        self,
    ):
        pipe, _ = _response(
            "open_responses",
            "open_responses",
            _responses_reply([MCP_CALL, _ASSISTANT_MESSAGE]),
        )
        assert _records(pipe) == []

    @pytest.mark.parametrize("src", ["chat_completions", "messages"])
    def test_an_mcp_call_reaches_another_format_as_an_ordinary_tool_call(self, src):
        pipe, out = _response(
            src, "open_responses", _responses_reply([MCP_CALL, _ASSISTANT_MESSAGE])
        )
        if src == "chat_completions":
            call = out["choices"][0]["message"]["tool_calls"][0]
            assert call["function"]["name"] == "ask_question"
        else:
            # Flipped (#1862): Messages has its own spelling of a call its
            # server ran, so it gets the connector's pair, not a ``tool_use``
            # the client would be asked to answer.
            call = next(b for b in out["content"] if b["type"] == "mcp_tool_use")
            assert call["name"] == "ask_question"
            assert call["server_name"] == "deepwiki"
            assert call["input"] == {"q": 1}
            result = next(b for b in out["content"] if b["type"] == "mcp_tool_result")
            assert result["tool_use_id"] == call["id"]
            assert out["stop_reason"] == "end_turn"
        assert _records(pipe) == []

    @pytest.mark.parametrize(
        "item", [MCP_LIST, MCP_APPROVAL], ids=["mcp_list_tools", "mcp_approval_request"]
    )
    def test_a_listing_or_approval_item_survives_a_same_format_round_trip(self, item):
        _, out = _response(
            "open_responses",
            "open_responses",
            _responses_reply([item, _ASSISTANT_MESSAGE]),
        )
        assert out["output"][0] == item

    @pytest.mark.parametrize("src", ["chat_completions", "messages"])
    @pytest.mark.parametrize(
        "item", [MCP_LIST, MCP_APPROVAL], ids=["mcp_list_tools", "mcp_approval_request"]
    )
    def test_a_listing_or_approval_item_is_dropped_for_another_format_with_a_warning(
        self, src, item
    ):
        pipe, out = _response(
            src, "open_responses", _responses_reply([item, _ASSISTANT_MESSAGE])
        )
        assert "mcp" not in json.dumps(out)
        # The subject is empty: the warning does not say what was dropped.
        # Flipped (#1862): a Messages client also hears about a listing by its
        # server, since the connector's listing block needs a beta header.
        expected = [("dropped", "response", "")]
        if src == "messages" and item is MCP_LIST:
            expected = [("dropped", "response", "deepwiki"), *expected]
        assert _records(pipe) == expected


class TestOpenResponsesCallWriter:
    def test_the_ir_server_name_becomes_the_label(self):
        # ``server_name`` is not a declared ``ToolCallPart`` key, so nothing
        # typed can set it; the writer still reads it.
        part: Any = {
            "type": "tool_call",
            "tool_call_id": "c1",
            "tool_name": "echo",
            "tool_input": {},
            "tool_type": "mcp",
            "server_name": "srv",
        }
        item = OpenResponsesToolOps.ir_client_call_to_p(part)
        assert item["type"] == "mcp_call"
        assert item["server_label"] == "srv"

    def test_the_label_the_reader_read_is_the_label_written(self):
        # Flipped (#1862 E1a): the label was always ``default``; it is the
        # call's ``tool_group`` now.
        part = OpenResponsesToolOps.p_tool_call_to_ir(MCP_CALL)
        assert part["tool_group"] == "deepwiki"
        assert part["tool_type"] == "mcp"
        item = OpenResponsesToolOps.ir_client_call_to_p(part)
        assert item["server_label"] == "deepwiki"

    def test_a_function_call_named_mcp_url_is_written_as_an_mcp_call(self):
        item = OpenResponsesToolOps.ir_client_call_to_p(
            {
                "type": "tool_call",
                "tool_call_id": "c1",
                "tool_name": "mcp://srv/echo",
                "tool_input": {},
                "tool_type": "function",
            }
        )
        assert item["type"] == "mcp_call"
        assert item["name"] == "mcp://srv/echo"
        assert item["server_label"] == "default"

    def test_the_invented_server_and_tool_spelling_is_no_longer_read(self):
        # Flipped (#1862 E1a): ``server``/``tool`` joined into ``mcp://srv/echo``
        # was never the spec's spelling (``server_label`` and ``name``).
        part = OpenResponsesToolOps.p_tool_call_to_ir(
            {"type": "mcp_call", "id": "m", "server": "srv", "tool": "echo"}
        )
        assert part["tool_name"] == ""


# ---------------------------------------------------------------------------
# (b) messages
# ---------------------------------------------------------------------------

_SERVER = {
    "type": "url",
    "url": "https://mcp.example.com/sse",
    "name": "example",
    "authorization_token": "secret-token-xyz",
}
_TOOLSET = {
    "type": "mcp_toolset",
    "mcp_server_name": "example",
    "default_config": {"enabled": True},
}
_FUNCTION = {
    "name": "get_weather",
    "description": "w",
    "input_schema": {"type": "object", "properties": {}},
}
_MCP_USE = {
    "type": "mcp_tool_use",
    "id": "mcptoolu_1",
    "name": "echo",
    "server_name": "example",
    "input": {"text": "x"},
}
_MCP_RESULT = {
    "type": "mcp_tool_result",
    "tool_use_id": "mcptoolu_1",
    "is_error": False,
    "content": [{"type": "text", "text": "x"}],
}


def _messages_history() -> dict[str, Any]:
    return {
        "model": "m",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [_MCP_USE, _MCP_RESULT, {"type": "text", "text": "done"}],
            },
            {"role": "user", "content": "more"},
        ],
    }


def _messages_history_ir() -> dict[str, Any]:
    """The IR the Messages reader makes of ``_messages_history()``."""
    from llm_rosetta.converters.llm.messages import MessagesConverter

    return dict(MessagesConverter().request_from_provider(_messages_history()))


class TestMessagesRequest:
    @pytest.mark.parametrize(
        "dst", ["messages", "open_responses", "chat_completions"], ids=str
    )
    def test_mcp_servers_is_read_into_a_tool_group_and_reported_unwritten(self, dst):
        pipe, body = _request(
            "messages",
            dst,
            {
                "model": "m",
                "max_tokens": 10,
                "mcp_servers": [_SERVER],
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        # Flipped (#1862 C1b): the server used to be read by nobody.
        source = pipe.ir_request["tool_groups"]["example"]["source"]
        assert source["origin"]["value"] == _SERVER["url"]
        assert source["auth"]["token"].reveal() == _SERVER["authorization_token"]
        assert "mcp.example.com" not in json.dumps(body)
        assert "secret-token-xyz" not in json.dumps(body)
        assert "secret-token-xyz" not in json.dumps(pipe.ir_request, default=str)
        assert _records(pipe) == [("dropped", "request", "example")]

    @pytest.mark.parametrize(
        "dst", ["messages", "open_responses", "chat_completions"], ids=str
    )
    def test_an_mcp_toolset_folds_into_its_server_and_siblings_survive(self, dst):
        pipe, body = _request(
            "messages",
            dst,
            {
                "model": "m",
                "max_tokens": 10,
                "mcp_servers": [_SERVER],
                "tools": [_TOOLSET, _FUNCTION],
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert [t["name"] for t in pipe.ir_request["tools"]] == ["get_weather"]
        # Flipped (#1862 C1b): the toolset used to be dropped with a warning
        # on ``tools``; it is part of its server's declaration now.
        assert "mcp_toolset" not in json.dumps(body)
        assert "example" not in json.dumps(body)
        assert (
            "allowed_tools" not in pipe.ir_request["tool_groups"]["example"]["source"]
        )
        assert _records(pipe) == [("dropped", "request", "example")]

    def test_an_mcp_tool_use_block_in_history_is_read_as_an_mcp_call(self):
        # Flipped (#1862, was ``KNOWN_QUIET``): nobody read the block.  It is
        # an MCP call of its server now, the IR a Responses ``mcp_call`` is.
        ir = _messages_history_ir()
        call = ir["messages"][1]["content"][0]
        assert call["type"] == "tool_call"
        assert call["tool_type"] == "mcp"
        assert call["tool_group"] == "example"
        assert call["tool_name"] == "echo"
        assert call["tool_input"] == {"text": "x"}

    def test_an_mcp_tool_result_block_is_read_as_an_mcp_result(self):
        # Flipped (#1862): it used to be read as a built-in server tool's
        # result (``tool_type: "intrinsic"``, kind ``mcp``).
        ir = _messages_history_ir()
        result = ir["messages"][1]["content"][1]
        assert result["type"] == "tool_result"
        assert result["tool_type"] == "mcp"
        assert "intrinsic_kind" not in result
        assert result["tool_call_id"] == "mcptoolu_1"
        assert result["is_error"] is False

    def test_the_mcp_pair_is_a_function_pair_on_a_messages_write_without_mcp(self):
        # Flipped (#1862): the result used to be dropped with a warning and
        # the call never read.  A Messages shim that does not declare MCP
        # gets the function pair the ``mcp_history`` pass rebuilds.
        pipe, body = _request("messages", "messages", _messages_history())
        assert [b["type"] for b in body["messages"][1]["content"]] == [
            "tool_use",
            "text",
        ]
        assert body["messages"][1]["content"][0]["name"] == "echo"
        assert body["messages"][2]["content"][0]["type"] == "tool_result"
        assert body["messages"][2]["content"][0]["tool_use_id"] == "mcptoolu_1"
        assert _records(pipe) == []

    def test_the_mcp_result_reaches_responses_beside_its_call(self):
        # Flipped (#1862, was ``KNOWN_WRONG``): the call was never read, so the
        # output answered nothing.  Now the call is written, with its output.
        pipe, body = _request("messages", "open_responses", _messages_history())
        assert _types(body["input"]) == [
            "message",
            "function_call",
            "message",
            "function_call_output",
            "message",
        ]
        assert body["input"][1]["call_id"] == "mcptoolu_1"
        assert body["input"][3]["call_id"] == "mcptoolu_1"
        assert _records(pipe) == []

    def test_the_mcp_pair_reaches_chat_as_a_tool_call_and_its_answer(self):
        # Flipped (#1862): the result used to be dropped with a warning.  Chat
        # writes an MCP call as the plain function it expands to (by design).
        pipe, body = _request("messages", "chat_completions", _messages_history())
        assert [m["role"] for m in body["messages"]] == [
            "user",
            "assistant",
            "tool",
            "user",
        ]
        assert body["messages"][1]["tool_calls"][0]["function"]["name"] == "echo"
        assert body["messages"][2]["tool_call_id"] == "mcptoolu_1"
        assert _records(pipe) == [("downgraded", "request", "part_order")]


class TestMessagesResponseLeg:
    _REPLY = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [_MCP_USE, _MCP_RESULT, {"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    def test_both_mcp_blocks_survive_a_messages_reply(self):
        # Flipped (#1862, was ``KNOWN_QUIET``): both blocks vanished.  The turn
        # also ends, because its call was run; it is not a ``tool_use`` stop.
        pipe, out = _response("messages", "messages", self._REPLY)
        assert [b["type"] for b in out["content"]] == [
            "mcp_tool_use",
            "mcp_tool_result",
            "text",
        ]
        assert out["content"][0]["server_name"] == "example"
        assert out["stop_reason"] == "end_turn"
        assert _records(pipe) == []

    def test_the_mcp_call_reaches_a_chat_reply_as_a_tool_call(self):
        # Flipped (#1862, was ``KNOWN_QUIET``): the call vanished.  Chat writes
        # it as the plain function it expands to (by design).
        pipe, out = _response("chat_completions", "messages", self._REPLY)
        message = out["choices"][0]["message"]
        assert message["content"] == "done"
        assert message["tool_calls"][0]["function"]["name"] == "echo"
        assert _records(pipe) == []

    def test_the_mcp_pair_reaches_a_responses_reply_as_an_mcp_call(self):
        # Flipped (#1862): the pair used to be dropped with a warning.
        pipe, out = _response("open_responses", "messages", self._REPLY)
        assert _types(out["output"]) == ["mcp_call", "message"]
        call = out["output"][0]
        assert call["server_label"] == "example" and call["name"] == "echo"
        assert call["status"] == "completed"
        assert _records(pipe) == []


# ---------------------------------------------------------------------------
# (c) chat_completions and the ACP lane
# ---------------------------------------------------------------------------

_IR_MCP_TOOL: Any = {
    "type": "mcp",
    "name": "echo",
    "description": "d",
    "parameters": {"type": "object", "properties": {}},
}


class TestChatAndAcpWriters:
    def test_KNOWN_WRONG_chat_writes_an_mcp_tool_as_a_plain_function(self):
        assert ChatCompletionsToolOps.ir_tool_definition_to_p(_IR_MCP_TOOL) == {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        }

    def test_KNOWN_WRONG_chat_keeps_an_mcp_url_name_as_the_function_name(self):
        tool: Any = dict(_IR_MCP_TOOL, name="mcp://srv/echo", server_name="srv")
        written = ChatCompletionsToolOps.ir_tool_definition_to_p(tool)
        assert written["function"]["name"] == "mcp://srv/echo"
        assert "srv" not in json.dumps(dict(written, function={}))

    def test_KNOWN_WRONG_acp_writes_an_mcp_tool_as_a_plain_declaration(self):
        # The item has the MCP ``tools/list`` shape, with no trace of the type.
        assert AcpToolOps.ir_tool_definition_to_p(_IR_MCP_TOOL) == {
            "name": "echo",
            "description": "d",
            "parameters": {"type": "object", "properties": {}},
        }

    @pytest.mark.parametrize(
        ("wire_name", "ir_name"),
        [
            ("mcp_srv_echo", "echo"),
            ("mcp__srv__echo", "echo"),
            ("mcpish", "mcpish"),
        ],
    )
    def test_acp_strips_an_mcp_server_prefix_from_a_call_name(self, wire_name, ir_name):
        call = AcpToolOps.p_tool_call_to_ir({"name": wire_name, "toolCallId": "c"})
        assert call["tool_name"] == ir_name
        assert call["tool_type"] == "function"

    def test_acp_keeps_an_underscored_tool_name_whole(self):
        # Flipped (#1862, was ``KNOWN_WRONG``): the name was cut at its last
        # underscore, so ``mcp_srv_get_weather`` became the tool ``weather``.
        call = AcpToolOps.p_tool_call_to_ir(
            {"name": "mcp_srv_get_weather", "toolCallId": "c"}
        )
        assert call["tool_name"] == "get_weather"


# ---------------------------------------------------------------------------
# (d) google_generate and google_interactions
# ---------------------------------------------------------------------------

_GOOGLE_USER = {"role": "user", "parts": [{"text": "hi"}]}
_DECLARATIONS = [
    {
        "name": "get_weather",
        "description": "w",
        "parameters": {"type": "OBJECT", "properties": {}},
    }
]
_MCP_SERVERS = [
    {"name": "ex", "streamableHttpTransport": {"url": "https://mcp.example.com"}}
]


class TestGoogleGenerateToolKeys:
    @pytest.mark.parametrize(
        "dst", ["google_generate", "chat_completions", "open_responses"], ids=str
    )
    def test_a_tool_entry_with_only_an_unknown_key_is_dropped_with_a_warning(self, dst):
        # Flipped (#1862, was ``KNOWN_QUIET``): the entry went without a word.
        pipe, body = _request(
            "google_generate",
            dst,
            {"model": "m", "contents": [_GOOGLE_USER], "tools": [{"fooBar": {}}]},
        )
        assert pipe.ir_request["tools"] == []
        assert "tools" not in body
        assert _records(pipe) == [("dropped", "request", "fooBar")]

    @pytest.mark.parametrize(
        "dst", ["google_generate", "chat_completions", "open_responses"], ids=str
    )
    def test_mcp_servers_read_into_a_tool_group_and_are_reported_unwritten(self, dst):
        # Flipped (#1862 C1b): ``mcpServers`` used to vanish as an unknown key.
        pipe, body = _request(
            "google_generate",
            dst,
            {
                "model": "m",
                "contents": [_GOOGLE_USER],
                "tools": [{"mcpServers": _MCP_SERVERS}],
            },
        )
        source = pipe.ir_request["tool_groups"]["ex"]["source"]
        assert source["origin"]["value"] == "https://mcp.example.com"
        assert "tools" not in body
        assert "mcp" not in json.dumps(body).lower()
        assert _records(pipe) == [("dropped", "request", "ex")]

    def test_a_server_without_a_transport_url_is_dropped_with_a_warning(self):
        pipe, _ = _request(
            "google_generate",
            "google_generate",
            {
                "model": "m",
                "contents": [_GOOGLE_USER],
                "tools": [{"mcp_servers": [{"name": "ex"}]}],
            },
        )
        assert "tool_groups" not in pipe.ir_request
        assert _records(pipe) == [("dropped", "request", "ex")]

    @pytest.mark.parametrize(
        "dst", ["google_generate", "chat_completions", "open_responses"], ids=str
    )
    def test_the_servers_are_taken_off_a_tool_that_also_declares_functions(self, dst):
        pipe, body = _request(
            "google_generate",
            dst,
            {
                "model": "m",
                "contents": [_GOOGLE_USER],
                "tools": [
                    {"function_declarations": _DECLARATIONS, "mcpServers": _MCP_SERVERS}
                ],
            },
        )
        assert [t["name"] for t in pipe.ir_request["tools"]] == ["get_weather"]
        assert "ex" in pipe.ir_request["tool_groups"]
        assert "mcp.example.com" not in json.dumps(body)

    @pytest.mark.parametrize(
        "dst", ["google_generate", "chat_completions", "open_responses"], ids=str
    )
    def test_an_unknown_key_beside_function_declarations_is_reported_and_dropped(
        self, dst
    ):
        # Flipped (#1862, was ``KNOWN_QUIET``): the key went without a word.
        pipe, body = _request(
            "google_generate",
            dst,
            {
                "model": "m",
                "contents": [_GOOGLE_USER],
                "tools": [{"function_declarations": _DECLARATIONS, "fooBar": {}}],
            },
        )
        assert [t["name"] for t in pipe.ir_request["tools"]] == ["get_weather"]
        assert "fooBar" not in json.dumps(body)
        assert _records(pipe) == [("dropped", "request", "fooBar")]


_MCP_SERVER_TOOL = {
    "type": "mcp_server",
    "name": "ex",
    "url": "https://mcp.example.com",
    "headers": {"Authorization": "Bearer x"},
    "allowed_tools": {"mode": "auto", "tools": ["echo"]},
}
_STEP_CALL = {
    "type": "mcp_server_tool_call",
    "id": "mc1",
    "name": "echo",
    "server_name": "ex",
    "arguments": {"text": "x"},
}
_STEP_RESULT = {
    "type": "mcp_server_tool_result",
    "call_id": "mc1",
    "name": "echo",
    "server_name": "ex",
    "result": "x",
}


class TestGoogleInteractionsMcp:
    def test_an_mcp_server_tool_reads_into_a_tool_group_with_its_url(self):
        pipe, _ = _request(
            "google_interactions",
            "google_interactions",
            {"model": "m", "input": "hi", "tools": [_MCP_SERVER_TOOL]},
        )
        # Flipped (#1862 C1b): it was an IR ``mcp`` tool carrying the URL in
        # its metadata; it is a group now, and its headers are secrets.
        assert "tools" not in pipe.ir_request
        source = pipe.ir_request["tool_groups"]["ex"]["source"]
        assert source["origin"] == {"kind": "url", "value": "https://mcp.example.com"}
        assert source["auth"]["headers"]["Authorization"].reveal() == "Bearer x"
        assert source["allowed_tools"] == ["echo"]

    @pytest.mark.parametrize(
        "dst",
        ["google_interactions", "open_responses", "chat_completions", "messages"],
        ids=str,
    )
    def test_the_mcp_server_tool_is_reported_unwritten_not_written_as_a_function(
        self, dst
    ):
        pipe, body = _request(
            "google_interactions",
            dst,
            {"model": "m", "input": "hi", "tools": [_MCP_SERVER_TOOL]},
        )
        # Flipped (#1862 C1b): it used to be written as a function named ``ex``.
        assert "tools" not in body
        assert "mcp.example.com" not in json.dumps(body)
        assert "Bearer" not in json.dumps(body)
        assert _records(pipe) == [("dropped", "request", "ex")]

    @pytest.mark.parametrize(
        "dst", ["google_interactions", "open_responses", "chat_completions"], ids=str
    )
    def test_mcp_steps_in_request_history_reach_a_target_without_mcp_as_a_pair(
        self, dst
    ):
        # Flipped (#1862, was ``KNOWN_QUIET``): both steps vanished.  The pair
        # is one MCP call now; a target that does not take MCP natively gets
        # the function call and its result, as the ``mcp_history`` pass builds.
        user = {"type": "user_input", "content": [{"type": "text", "text": "hi"}]}
        more = {"type": "user_input", "content": [{"type": "text", "text": "more"}]}
        model = {"type": "model_output", "content": [{"type": "text", "text": "done"}]}
        pipe, body = _request(
            "google_interactions",
            dst,
            {"model": "m", "input": [user, _STEP_CALL, _STEP_RESULT, model, more]},
        )
        assert [m["role"] for m in pipe.ir_request["messages"]] == [
            "user",
            "assistant",
            "tool",
            "user",
        ]
        assistant = pipe.ir_request["messages"][1]["content"]
        assert [p["type"] for p in assistant] == ["tool_call", "text"]
        assert assistant[0]["tool_call_id"] == "mc1"
        assert assistant[0]["tool_type"] == "function"
        assert "mc1" in json.dumps(body)
        assert "mcp_server_tool" not in json.dumps(body)
        expected = [("downgraded", "request", "part_order")]
        assert _records(pipe) == (expected if dst == "chat_completions" else [])

    @pytest.mark.parametrize(
        "src", ["google_interactions", "chat_completions", "open_responses"]
    )
    def test_mcp_steps_in_a_reply_reach_the_client_as_its_own_mcp_call(self, src):
        # Flipped (#1862, was ``KNOWN_QUIET``): both steps vanished from the
        # reply.  Each client gets the call its own dialect has: Interactions
        # its steps, Responses an ``mcp_call``, Chat the plain function it
        # expands to (by design).
        reply = {
            "id": "i1",
            "status": "completed",
            "model": "m",
            "steps": [
                _STEP_CALL,
                _STEP_RESULT,
                {"type": "model_output", "content": [{"type": "text", "text": "done"}]},
            ],
            "usage": {"total_input_tokens": 1, "total_output_tokens": 1},
        }
        pipe, out = _response(src, "google_interactions", reply)
        text = json.dumps(out)
        assert "done" in text
        assert "echo" in text
        if src == "google_interactions":
            assert [s["type"] for s in out["steps"]] == [
                "mcp_server_tool_call",
                "mcp_server_tool_result",
                "model_output",
            ]
            assert out["steps"][0]["name"] == "ex:echo"
            assert out["status"] == "completed"
        elif src == "open_responses":
            assert [i["type"] for i in out["output"]] == ["mcp_call", "message"]
            assert out["output"][0]["server_label"] == "ex"
            assert out["output"][0]["output"] == "x"
        else:
            call = out["choices"][0]["message"]["tool_calls"][0]
            assert call["function"]["name"] == "echo"
        assert _records(pipe) == []
