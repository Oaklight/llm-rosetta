"""Aggregate-only miss diagnostics for the private-body replay harness."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest


_SCRIPT = (
    Path(__file__).parents[1] / "benchmarks" / "conversion_cpu" / "replay_dumps.py"
)
_SPEC = importlib.util.spec_from_file_location("replay_dumps", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
replay_dumps = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replay_dumps)


def _body(messages: int = 10, **changes):
    body = {
        "model": "m",
        "system": "be brief",
        "tools": [],
        "messages": [
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"message {i}",
            }
            for i in range(messages)
        ],
    }
    body.update(changes)
    return body


def _classify(**changes):
    args = {
        "cursor_present": True,
        "cursor_seeded": True,
        "context_changed": False,
        "cursor_body": _body(),
        "body": _body(12),
        "covered": 10,
        "matched": 10,
        "reusable": 0,
    }
    args.update(changes)
    return replay_dumps.classify_miss(**args)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"cursor_present": False}, "warm_up"),
        ({"cursor_present": False, "evicted": True}, "other"),
        ({"cursor_seeded": False}, "seed"),
        (
            {"body": _body(12, tools=[{"name": "new"}]), "context_changed": True},
            "tool_change",
        ),
        (
            {
                "body": _body(12, metadata={"request": "new"}),
                "context_changed": True,
            },
            "metadata_change",
        ),
        ({"body": _body(12, system="new"), "context_changed": True}, "context_change"),
        (
            {
                "body": _body(
                    12,
                    context_management={"edits": [{"type": "compact_20260112"}]},
                ),
                "context_changed": True,
            },
            "compaction",
        ),
        (
            {
                "cursor_body": _body(
                    context_management={"edits": [{"type": "compact_20260112"}]}
                ),
                "context_changed": True,
            },
            "context_change",
        ),
    ],
)
def test_miss_reason_uses_observed_state(changes, reason):
    assert _classify(**changes)[0] == reason


def test_context_fields_compare_with_cursor_creation_request():
    current = _body(12, system="intermediate", tools=[{"name": "intermediate"}])
    reason, detail = _classify(
        cursor_body=_body(tools=[{"name": "intermediate"}]),
        body=current,
        context_changed=True,
    )
    assert reason == "context_change"
    assert "system" in detail
    assert "tools" not in detail


def test_history_rewrite_is_not_called_compaction_without_an_explicit_edit():
    previous = _body()
    current = copy.deepcopy(previous)
    current["messages"][0]["content"] = "a different opening"
    reason, detail = _classify(cursor_body=previous, body=current, matched=0)
    assert reason == "history_rewrite"
    assert "message 0" in detail
    assert "compaction" not in reason


def test_history_rewrite_takes_precedence_over_an_unseeded_cursor():
    previous = _body()
    current = copy.deepcopy(previous)
    current["messages"][2]["content"] = "edited before seeding"
    reason, _ = _classify(
        cursor_body=previous,
        body=current,
        cursor_seeded=False,
        matched=2,
    )
    assert reason == "history_rewrite"


def test_unexplained_zero_reuse_stays_other():
    reason, detail = _classify(matched=10, reusable=0)
    assert reason == "other"
    assert "matched 10" in detail


def _records(bodies):
    return [
        {
            "idx": i,
            "src": "messages",
            "tgt": "chat_completions",
            "fmt": "chat_completions",
            "sess": "synthetic-session",
            "raw": json.dumps(body).encode(),
        }
        for i, body in enumerate(bodies)
    ]


def test_run_variant_labels_misses_and_preserves_output(tmp_path, monkeypatch):
    from llm_rosetta.pipeline import prefix_cache

    monkeypatch.setattr(prefix_cache, "MIN_HISTORY", 4)
    changed_tools = _body(16, tools=[{"name": "new", "input_schema": {}}])
    reset = _body(20, tools=changed_tools["tools"])
    reset["messages"][0]["content"] = "reset opening"
    bodies = [
        _body(10),
        _body(12),
        _body(14),
        changed_tools,
        _body(18, tools=changed_tools["tools"]),
        _body(20, tools=changed_tools["tools"]),
        reset,
    ]
    records = _records(bodies)
    outputs = {}
    for variant in ("master", "s3"):
        path = tmp_path / f"{variant}.jsonl"
        replay_dumps.run_variant(records, variant, str(path))
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        outputs[variant] = lines[1:]
        assert "reset opening" not in path.read_text()

    assert [row["digest"] for row in outputs["master"]] == [
        row["digest"] for row in outputs["s3"]
    ]
    cached = outputs["s3"]
    assert [row["hit"] for row in cached] == [
        False,
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    assert [row.get("miss_reason") for row in cached] == [
        "warm_up",
        "seed",
        None,
        "tool_change",
        "seed",
        None,
        "history_rewrite",
    ]
    assert [row["replay_turn"] for row in cached] == list(range(len(bodies)))


def test_sessionless_requests_are_reported_as_other(tmp_path, monkeypatch):
    from llm_rosetta.pipeline import prefix_cache

    monkeypatch.setattr(prefix_cache, "MIN_HISTORY", 4)
    records = _records([_body(10)])
    records[0]["sess"] = None
    path = tmp_path / "s3.jsonl"
    replay_dumps.run_variant(records, "s3", str(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()][1:]
    assert [row["miss_reason"] for row in rows] == ["other"]
    assert rows[0]["miss_detail"] == "no declared session id"


def test_unsafe_history_is_warm_up_then_reported_as_skip(tmp_path, monkeypatch):
    from llm_rosetta.pipeline import prefix_cache

    monkeypatch.setattr(prefix_cache, "MIN_HISTORY", 4)
    unsafe = _body(10)
    unsafe["messages"].insert(0, {"role": "system", "content": "leading"})
    records = _records([unsafe, unsafe])
    path = tmp_path / "s3.jsonl"
    replay_dumps.run_variant(records, "s3", str(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()][1:]
    assert [row["miss_reason"] for row in rows] == ["warm_up", "other"]
    assert rows[1]["miss_detail"] == "cache declined the request: skip"


def test_warm_up_partition_counts_eligible_requests_per_session():
    rows = [
        {"session_ordinal": 1, "n_msgs": 10},
        {"session_ordinal": 2, "n_msgs": 130},
        {"session_ordinal": 1, "n_msgs": 140},
        {"session_ordinal": 2, "n_msgs": 150},
        {"session_ordinal": 1, "n_msgs": 160},
        {"session_ordinal": 2, "n_msgs": 170},
    ]
    initial, later = replay_dumps._request_phases(rows)
    assert [row["n_msgs"] for row in initial] == [10, 130, 140, 150]
    assert [row["n_msgs"] for row in later] == [160, 170]


def test_conversion_errors_are_reported_without_body_content(tmp_path, monkeypatch):
    from llm_rosetta import ConversionPipeline

    def fail(*args, **kwargs):
        raise ValueError("private failure detail")

    monkeypatch.setattr(ConversionPipeline, "read_request", fail)
    path = tmp_path / "s3.jsonl"
    replay_dumps.run_variant(_records([_body(10)]), "s3", str(path))
    text = path.read_text()
    row = json.loads(text.splitlines()[1])
    assert row["miss_reason"] == "other"
    assert row["miss_detail"] == "conversion error: ValueError"
    assert "private failure detail" not in text
