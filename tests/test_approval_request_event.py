"""An approval request is a typed part on the response and on the stream (#1862).

``mcp_approval_request`` used to cross the stream as an opaque
``provider_passthrough`` frame that only a Responses writer could replay.  It is
now the IR event ``approval_request`` (the streaming half of
``ApprovalRequestPart``), read from the item, folded into the part, expanded
from the part, and written as the item by Responses; every other dialect
reports that it has no form for it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

from llm_rosetta import get_converter_for_provider
from llm_rosetta.conversion_warnings import DROPPED
from llm_rosetta.ir.primitives import expand_response, fold_response_events

ITEM: dict[str, Any] = {
    "type": "mcp_approval_request",
    "id": "mcpr_1",
    "server_label": "wiki",
    "name": "read_wiki_structure",
    "arguments": '{"repoName":"a/b"}',
}


def _frames(
    item: dict[str, Any] = ITEM, *, added: bool = True, done: bool = True
) -> list[dict[str, Any]]:
    envelope = {"id": "resp_1", "object": "response", "model": "m"}
    frames: list[dict[str, Any]] = [
        {"type": "response.created", "response": {**envelope, "status": "in_progress"}}
    ]
    if added:
        frames.append(
            {"type": "response.output_item.added", "output_index": 0, "item": item}
        )
    if done:
        frames.append(
            {"type": "response.output_item.done", "output_index": 0, "item": item}
        )
    frames.append(
        {
            "type": "response.completed",
            "response": {
                **envelope,
                "status": "completed",
                "output": [item],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        }
    )
    return frames


def _read(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converter = get_converter_for_provider("open_responses")
    context = converter.create_stream_context()
    events: list[dict[str, Any]] = []
    for frame in frames:
        out = converter.stream_response_from_provider(frame, context)
        events.extend(out if isinstance(out, list) else [out])
    return [e for e in events if e]


def _write(
    events: list[dict[str, Any]], provider: str = "open_responses"
) -> tuple[list[dict[str, Any]], Any]:
    converter = get_converter_for_provider(provider)
    context = converter.create_stream_context()
    frames: list[dict[str, Any]] = []
    for event in events:
        out = converter.stream_response_to_provider(event, context)
        frames.extend(out if isinstance(out, list) else [out])
    return [f for f in frames if f], context


def _of_type(events: Sequence[Any], kind: str) -> list[dict[str, Any]]:
    return [e for e in events if e.get("type") == kind]


class TestReadingTheStream:
    def test_the_item_is_one_typed_event_not_a_passthrough(self) -> None:
        events = _read(_frames())
        assert not _of_type(events, "provider_passthrough")
        (event,) = _of_type(events, "approval_request")
        assert event["approval_id"] == "mcpr_1"
        assert event["tool_name"] == "read_wiki_structure"
        assert event["tool_input"] == {"repoName": "a/b"}
        assert event["tool_group"] == "wiki"
        assert event["block_index"] == 0

    def test_added_and_done_make_one_event(self) -> None:
        assert len(_of_type(_read(_frames()), "approval_request")) == 1

    def test_a_stream_that_only_says_done_still_asks(self) -> None:
        events = _read(_frames(added=False))
        assert len(_of_type(events, "approval_request")) == 1

    def test_the_question_waits_for_the_done_frame(self) -> None:
        # Both frames carry the whole item; one event comes from ``done`` so
        # it is one whatever context the caller keeps.
        assert not _of_type(_read(_frames(done=False)), "approval_request")

    def test_arguments_that_are_not_an_object_are_kept_as_raw(self) -> None:
        events = _read(_frames({**ITEM, "arguments": "[1, 2]"}))
        (event,) = _of_type(events, "approval_request")
        assert event["tool_input"] == {} and event["raw_arguments"] == "[1, 2]"


class TestWritingTheStream:
    def test_the_event_is_the_item_announced_whole(self) -> None:
        frames, _ = _write(_read(_frames()))
        kinds = [f["type"] for f in frames]
        assert kinds.count("response.output_item.added") == 1
        assert kinds.count("response.output_item.done") == 1
        added = _of_type(frames, "response.output_item.added")[0]
        assert added["output_index"] == 0
        assert added["item"]["type"] == "mcp_approval_request"
        assert added["item"]["id"] == "mcpr_1"
        assert added["item"]["server_label"] == "wiki"
        assert added["item"]["name"] == "read_wiki_structure"
        assert json.loads(added["item"]["arguments"]) == {"repoName": "a/b"}

    def test_the_completed_response_lists_it_once(self) -> None:
        frames, _ = _write(_read(_frames()))
        (completed,) = _of_type(frames, "response.completed")
        output = completed["response"]["output"]
        assert [i["type"] for i in output] == ["mcp_approval_request"]
        assert output[0]["id"] == "mcpr_1"

    def test_a_raw_argument_text_is_written_as_it_came(self) -> None:
        events = _read(_frames({**ITEM, "arguments": "[1, 2]"}))
        frames, _ = _write(events)
        added = _of_type(frames, "response.output_item.added")[0]
        assert added["item"]["arguments"] == "[1, 2]"

    def test_an_event_with_no_index_gets_the_next_one(self) -> None:
        event = {
            "type": "approval_request",
            "approval_id": "mcpr_9",
            "tool_name": "t",
            "tool_input": {},
        }
        frames, _ = _write([event])
        assert frames[0]["output_index"] == 0


class TestOtherDialects:
    @pytest.mark.parametrize(
        "provider",
        ["chat_completions", "messages", "google_generate", "google_interactions"],
    )
    def test_a_dialect_without_the_item_reports_the_loss(self, provider: str) -> None:
        events = _of_type(_read(_frames()), "approval_request")
        frames, context = _write(events, provider)
        assert frames == []
        lost = [w for w in context.warnings if w.code == DROPPED]
        assert lost and "approval" in str(lost[0])


class TestFoldAndExpand:
    def test_the_stream_folds_to_the_part(self) -> None:
        response = fold_response_events(_read(_frames()))
        content = response["choices"][0]["message"]["content"]
        assert content == [
            {
                "type": "approval_request",
                "approval_id": "mcpr_1",
                "tool_name": "read_wiki_structure",
                "tool_input": {"repoName": "a/b"},
                "tool_group": "wiki",
            }
        ]

    def test_the_part_expands_to_the_event_and_back(self) -> None:
        converter = get_converter_for_provider("open_responses")
        body = {
            "id": "resp_1",
            "object": "response",
            "model": "m",
            "status": "completed",
            "created_at": 1,
            "output": [ITEM],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        ir = converter.response_from_provider(body)
        events = expand_response(ir)
        (event,) = _of_type(events, "approval_request")
        assert event["approval_id"] == "mcpr_1" and event["tool_group"] == "wiki"
        folded = fold_response_events(events)
        written = converter.response_to_provider(folded)["output"]
        assert [i["type"] for i in written] == ["mcp_approval_request"]
        assert written[0]["id"] == "mcpr_1"
