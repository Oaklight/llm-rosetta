"""Streamed Interactions MCP steps through the IR and back (#1862).

A real MCP turn streams as: a ``step.start`` naming the step (``id`` or
``call_id``, ``name`` as ``server:tool``, ``server_name``), one ``step.delta``
under the step's own type carrying the payload (``arguments`` for a call,
``result`` for a result), and a ``step.stop``.  The reader used to open no tool
call for such a step, and the writer wrote an MCP call as a ``function_call``
with an arguments delta and no result, ending ``requires_action``.

The events are a real capture
(``tests/fixtures/google_interactions_mcp_live_stream.json``); the Messages
capture of #1902 supplies a turn to write
(``tests/fixtures/anthropic_mcp_live_stream.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_rosetta.conversion_warnings import DOWNGRADED, DROPPED, WarningSink
from llm_rosetta.converters.llm.google_interactions import (
    GoogleInteractionsConverter,
)
from llm_rosetta.converters.llm.messages import MessagesConverter
from llm_rosetta.ir.context import StreamContext

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
_REAL: list[dict[str, Any]] = json.loads(
    (_FIXTURES / "google_interactions_mcp_live_stream.json").read_text(encoding="utf-8")
)["events"]
_MESSAGES: list[dict[str, Any]] = json.loads(
    (_FIXTURES / "anthropic_mcp_live_stream.json").read_text(encoding="utf-8")
)["events"]


def _flat(result: Any) -> list[dict[str, Any]]:
    if not result:
        return []
    items = result if isinstance(result, list) else [result]
    return [item for item in items if item]


def _read(events: list[dict[str, Any]]) -> tuple[list[Any], WarningSink]:
    converter = GoogleInteractionsConverter()
    context = StreamContext()
    sink = WarningSink()
    context.warnings = sink
    ir: list[Any] = []
    for chunk in events:
        ir.extend(converter.stream_response_from_provider(chunk, context=context))
    return ir, sink


def _write(ir: list[Any]) -> tuple[list[dict[str, Any]], WarningSink]:
    converter = GoogleInteractionsConverter()
    context = StreamContext()
    sink = WarningSink()
    context.warnings = sink
    out: list[dict[str, Any]] = []
    for event in ir:
        out.extend(_flat(converter.stream_response_to_provider(event, context=context)))
    return out, sink


def _from_messages() -> list[Any]:
    """IR events of the real Messages MCP turn (listing swallowed)."""
    converter = MessagesConverter()
    context = StreamContext()
    ir: list[Any] = []
    for chunk in _MESSAGES:
        ir.extend(converter.stream_response_from_provider(chunk, context=context))
    return ir


class TestTheReaderOnARealStream:
    def test_the_call_step_opens_an_mcp_call_of_its_server(self):
        ir, _ = _read(_REAL)

        (start,) = [e for e in ir if e["type"] == "tool_call_start"]
        assert start["tool_type"] == "mcp"
        assert start["tool_group"] == "deepwiki"
        assert start["tool_name"] == "read_wiki_structure"

    def test_its_delta_is_the_calls_arguments(self):
        ir, _ = _read(_REAL)

        (delta,) = [e for e in ir if e["type"] == "tool_call_delta"]
        assert json.loads(delta["arguments_delta"]) == {"repoName": "facebook/react"}
        start = next(e for e in ir if e["type"] == "tool_call_start")
        assert delta["tool_call_id"] == start["tool_call_id"]

    def test_the_result_step_is_an_mcp_result_with_its_text(self):
        ir, _ = _read(_REAL)

        (result,) = [e for e in ir if e["type"] == "tool_result"]
        assert result["tool_type"] == "mcp"
        assert "React Repository Overview" in result["result"]
        start = next(e for e in ir if e["type"] == "tool_call_start")
        assert result["tool_call_id"] == start["tool_call_id"]

    def test_a_real_stream_says_nothing_is_missing(self):
        _, sink = _read(_REAL)

        assert list(sink) == []

    def test_a_step_that_stops_without_its_payload_is_reported(self):
        stripped = [
            e
            for e in _REAL
            if e.get("event_type") != "step.delta" or e["index"] not in (0, 1)
        ]

        _, sink = _read(stripped)

        assert [(w.code, w.subject) for w in sink] == [
            (DROPPED, "deepwiki"),
            (DROPPED, "deepwiki"),
        ]
        assert "arguments" in str(sink[0]) and "result" in str(sink[1])

    def test_a_payload_on_the_start_itself_is_read_too(self):
        events = [
            {
                "event_type": "interaction.created",
                "interaction": {"id": "i", "model": "m"},
            },
            {
                "event_type": "step.start",
                "index": 0,
                "step": {
                    "type": "mcp_server_tool_call",
                    "id": "c1",
                    "name": "ex:echo",
                    "server_name": "ex",
                    "arguments": {"text": "x"},
                },
            },
            {"event_type": "step.stop", "index": 0},
            {
                "event_type": "step.start",
                "index": 1,
                "step": {
                    "type": "mcp_server_tool_result",
                    "call_id": "c1",
                    "name": "ex:echo",
                    "server_name": "ex",
                    "result": "x",
                },
            },
            {"event_type": "step.stop", "index": 1},
        ]

        ir, sink = _read(events)

        assert [
            e["type"] for e in ir if e["type"] in ("tool_call_delta", "tool_result")
        ] == [
            "tool_call_delta",
            "tool_result",
        ]
        assert list(sink) == []


class TestTheWriter:
    def test_a_messages_mcp_turn_is_written_as_mcp_steps(self):
        written, _ = _write(_from_messages())

        starts = [e["step"] for e in written if e["event_type"] == "step.start"]
        kinds = [s["type"] for s in starts]
        assert kinds[:2] == ["mcp_server_tool_call", "mcp_server_tool_result"]
        assert "function_call" not in kinds
        call = starts[0]
        assert call["name"] == "deepwiki:read_wiki_structure"
        assert call["server_name"] == "deepwiki"
        assert call["id"].startswith("mcptoolu_")
        assert starts[1]["call_id"] == call["id"]

    def test_the_payloads_ride_the_deltas_as_on_the_real_stream(self):
        written, _ = _write(_from_messages())

        deltas = [
            e["delta"]
            for e in written
            if e["event_type"] == "step.delta"
            and e["delta"]["type"].startswith("mcp_server_tool_")
        ]
        assert [d["type"] for d in deltas] == [
            "mcp_server_tool_call",
            "mcp_server_tool_result",
        ]
        assert deltas[0]["arguments"] == {"repoName": "facebook/react"}
        payload = json.loads(deltas[1]["result"]["call_tool_result_json"])
        assert "React Repository Overview" in payload["content"][0]["text"]

    def test_the_interaction_is_completed(self):
        written, _ = _write(_from_messages())

        (done,) = [e for e in written if e["event_type"] == "interaction.completed"]
        assert done["interaction"]["status"] == "completed"

    def test_a_finish_that_says_tool_calls_still_completes(self):
        ir = _from_messages()
        for event in ir:
            if event["type"] == "finish":
                event["finish_reason"] = {"reason": "tool_calls"}

        written, _ = _write(ir)

        (done,) = [e for e in written if e["event_type"] == "interaction.completed"]
        assert done["interaction"]["status"] == "completed"

    def test_what_is_written_reads_back_to_the_same_call(self):
        written, _ = _write(_from_messages())

        ir, sink = _read(written)

        (start,) = [e for e in ir if e["type"] == "tool_call_start"]
        assert (start["tool_type"], start["tool_group"], start["tool_name"]) == (
            "mcp",
            "deepwiki",
            "read_wiki_structure",
        )
        (result,) = [e for e in ir if e["type"] == "tool_result"]
        assert result["tool_call_id"] == start["tool_call_id"]
        assert "React Repository Overview" in result["result"]
        assert list(sink) == []

    def test_a_pending_call_needs_action(self):
        ir = [e for e in _from_messages() if e["type"] != "tool_result"]
        for event in ir:
            if event["type"] == "finish":
                event["finish_reason"] = {"reason": "tool_calls"}

        written, _ = _write(ir)

        kinds = [e["step"]["type"] for e in written if e["event_type"] == "step.start"]
        assert "mcp_server_tool_call" in kinds
        assert "mcp_server_tool_result" not in kinds
        (done,) = [e for e in written if e["event_type"] == "interaction.completed"]
        assert done["interaction"]["status"] == "requires_action"

    def test_a_call_that_names_no_server_is_a_function_call_with_a_report(self):
        ir = _from_messages()
        for event in ir:
            if event["type"] == "tool_call_start":
                del event["tool_group"]

        written, sink = _write(ir)

        kinds = [e["step"]["type"] for e in written if e["event_type"] == "step.start"]
        assert "function_call" in kinds and "mcp_server_tool_call" not in kinds
        assert DOWNGRADED in [w.code for w in sink]


class TestARealStreamRoundTrips:
    def test_the_mcp_steps_come_back_with_the_same_shape_and_signatures(self):
        ir, _ = _read(_REAL)

        written, _ = _write(ir)

        def mcp_deltas(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                e["delta"]
                for e in events
                if e["event_type"] == "step.delta"
                and e["delta"].get("type", "").startswith("mcp_server_tool_")
            ]

        real, back = mcp_deltas(_REAL), mcp_deltas(written)
        assert [sorted(d) for d in back] == [sorted(d) for d in real]
        assert [d["signature"] for d in back] == [d["signature"] for d in real]
        assert [d["name"] for d in back] == [d["name"] for d in real]
        assert back[0]["arguments"] == real[0]["arguments"]
        assert (
            json.loads(back[1]["result"]["call_tool_result_json"])["content"][0]["text"]
            == json.loads(real[1]["result"]["call_tool_result_json"])["content"][0][
                "text"
            ]
        )

    def test_the_step_sequence_and_status_are_the_real_ones(self):
        ir, _ = _read(_REAL)

        written, _ = _write(ir)

        def shape(events: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
            return [
                (e["event_type"], e.get("index"), e.get("step", {}).get("type"))
                for e in events
                if e["event_type"] in ("step.start", "step.stop")
            ]

        assert shape(written) == shape(_REAL)
        (done,) = [e for e in written if e["event_type"] == "interaction.completed"]
        assert done["interaction"]["status"] == "completed"


def _body(*steps: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "i1",
        "status": "completed",
        "model": "m",
        "steps": list(steps),
        "usage": {"total_input_tokens": 1, "total_output_tokens": 1, "total_tokens": 2},
    }


_CALL = {
    "type": "mcp_server_tool_call",
    "id": "c1",
    "name": "ex:echo",
    "server_name": "ex",
    "arguments": {"text": "x"},
}
_RESULT = {
    "type": "mcp_server_tool_result",
    "call_id": "c1",
    "name": "ex:echo",
    "server_name": "ex",
    "result": {
        "call_tool_result_json": json.dumps(
            {"content": [{"type": "text", "text": "x"}]}
        )
    },
}
_TEXT = {"type": "model_output", "content": [{"type": "text", "text": "done"}]}


def _shape(chunks: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = []
    for chunk in chunks:
        kind = chunk["event_type"]
        if kind == "step.start":
            out.append((kind, chunk["index"], chunk["step"]["type"]))
        elif kind in ("step.stop", "step.delta"):
            out.append((kind, chunk["index"]))
    return out


class TestAReplayedBody:
    """A finished body expanded into events has no block events for a call or a result."""

    def test_each_step_has_its_own_index_and_its_own_stop(self):
        chunks = GoogleInteractionsConverter().replay_response_stream(
            _body(_CALL, _RESULT, _TEXT)
        )

        assert _shape(chunks) == [
            ("step.start", 0, "mcp_server_tool_call"),
            ("step.delta", 0),
            ("step.stop", 0),
            ("step.start", 1, "mcp_server_tool_result"),
            ("step.delta", 1),
            ("step.stop", 1),
            ("step.start", 2, "model_output"),
            ("step.delta", 2),
            ("step.stop", 2),
        ]

    def test_the_stream_has_the_shape_of_the_real_one(self):
        replayed = GoogleInteractionsConverter().replay_response_stream(
            _body(_CALL, _RESULT, _TEXT)
        )

        def mcp_only(chunks: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
            return [s for s in _shape(chunks) if s[1] in (0, 1)]

        assert mcp_only(replayed) == mcp_only(_REAL)

    def test_the_interaction_completes(self):
        chunks = GoogleInteractionsConverter().replay_response_stream(
            _body(_CALL, _RESULT, _TEXT)
        )

        assert chunks[-1]["event_type"] == "interaction.completed"
        assert chunks[-1]["interaction"]["status"] == "completed"

    def test_two_calls_are_numbered_in_order(self):
        second_call = dict(_CALL, id="c2")
        second_result = dict(_RESULT, call_id="c2")

        chunks = GoogleInteractionsConverter().replay_response_stream(
            _body(_CALL, _RESULT, second_call, second_result, _TEXT)
        )

        starts = [(s[1], s[2]) for s in _shape(chunks) if s[0] == "step.start"]
        assert starts == [
            (0, "mcp_server_tool_call"),
            (1, "mcp_server_tool_result"),
            (2, "mcp_server_tool_call"),
            (3, "mcp_server_tool_result"),
            (4, "model_output"),
        ]
        stops = [s[1] for s in _shape(chunks) if s[0] == "step.stop"]
        assert stops == [0, 1, 2, 3, 4]

    def test_calls_whose_arguments_never_come_are_all_stopped_before_the_end(self):
        def call(call_id: str, index: int) -> dict[str, Any]:
            return {
                "type": "tool_call_start",
                "tool_call_id": call_id,
                "tool_name": "echo",
                "tool_type": "mcp",
                "tool_group": "ex",
                "tool_call_index": index,
            }

        events: list[Any] = [
            {"type": "stream_start", "response_id": "i1", "model": "m"},
            call("c1", 0),
            call("c2", 1),
            {"type": "finish", "finish_reason": {"reason": "tool_calls"}},
            {"type": "stream_end"},
        ]

        written, _ = _write(events)

        assert _shape(written) == [
            ("step.start", 0, "mcp_server_tool_call"),
            ("step.start", 1, "mcp_server_tool_call"),
            ("step.stop", 0),
            ("step.stop", 1),
        ]
        assert written[-1]["event_type"] == "interaction.completed"
        assert written[-1]["interaction"]["status"] == "requires_action"

    def test_every_started_step_is_stopped_exactly_once(self):
        chunks = GoogleInteractionsConverter().replay_response_stream(
            _body(_CALL, _RESULT, _TEXT)
        )

        starts = [s[1] for s in _shape(chunks) if s[0] == "step.start"]
        stops = [s[1] for s in _shape(chunks) if s[0] == "step.stop"]
        assert sorted(starts) == sorted(stops)

    def test_a_stream_read_from_a_provider_keeps_the_provider_indexes(self):
        """With block events the stops come from them, not from the writer."""
        ir, _ = _read(_REAL)

        written, _ = _write(ir)

        stops = [c["index"] for c in written if c["event_type"] == "step.stop"]
        assert stops == [0, 1, 2, 3]
