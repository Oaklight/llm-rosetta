"""The verified-prefix conversion cache (#1274 S3 experiment).

Every test compares the cached output with a plain pipeline run on the same
body: a hit must never change a byte, and every kind of change between two
turns must either miss or still equal the uncached output.
"""

from __future__ import annotations

import copy
import json
import time

import pytest

from llm_rosetta import ConversionPipeline
from llm_rosetta.pipeline import prefix_cache as pc

SESSION = "11111111-2222-4333-8444-555555555555"


def _tools(names=("read", "write", "grep")):
    return [
        {
            "name": n,
            "description": f"{n} tool",
            "input_schema": {
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
        }
        for n in names
    ]


def _history(pairs: int, *, tag: str = "a") -> list[dict]:
    """user, then ``pairs`` of (assistant tool_use, user tool_result)."""
    msgs: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    for i in range(pairs):
        tid = f"toolu_{tag}{i:04d}"
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"step {i} {tag}"},
                    {
                        "type": "tool_use",
                        "id": tid,
                        "name": "read" if i % 2 else "grep",
                        "input": {"arg": f"file{i}"},
                    },
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tid,
                        "content": [{"type": "text", "text": f"result {i} " * 20}],
                    }
                ],
            }
        )
    return msgs


def _body(msgs, *, tools=None, **extra) -> dict:
    return {
        "model": "claude-sonnet-5-5",
        "max_tokens": 1000,
        "system": [{"type": "text", "text": "be brief"}],
        "tools": tools if tools is not None else _tools(),
        "messages": msgs,
        **extra,
    }


def _run(body: dict, *, target: str = "chat_completions") -> dict:
    pipe = ConversionPipeline(
        "messages", target, upstream_model="m", log_warnings=False
    )
    return pipe.write_request(pipe.read_request(copy.deepcopy(body)))


def _cached(body, session, store, *, extra=b"x", info=None):
    return pc.convert_messages_request(
        copy.deepcopy(body),
        session,
        lambda b: _run(b),
        extra=extra,
        cache=store,
        info=info,
    )


def _prime(body, session, store, *, extra=b"x"):
    """Two identical requests: the first leaves a key chain, the second seeds."""
    _cached(body, session, store, extra=extra)
    _cached(body, session, store, extra=extra)


def _same(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@pytest.fixture(autouse=True)
def _small_threshold(monkeypatch):
    # The shipped threshold is 128 messages; the tests use short histories.
    monkeypatch.setattr(pc, "MIN_HISTORY", 12)


@pytest.fixture
def store():
    return pc.PrefixCache()


def test_a_history_below_the_threshold_is_converted_whole(store, monkeypatch):
    monkeypatch.setattr(pc, "MIN_HISTORY", 128)
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store)
    info: dict = {}
    got = _cached(_body(msgs), SESSION, store, info=info)
    assert len(store) == 0 and not info["hit"]
    assert _same(got, _run(_body(msgs)))


def test_a_hit_is_byte_identical_and_reuses_the_prefix(store):
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store)
    info: dict = {}
    got = _cached(_body(msgs), SESSION, store, info=info)
    assert info["hit"] and info["reused"] >= 30
    assert _same(got, _run(_body(msgs)))


def _with_late_system(msgs: list[dict], every: int = 6) -> list[dict]:
    out: list[dict] = []
    for i, m in enumerate(msgs):
        out.append(m)
        if m["role"] == "assistant" and i % every == 3:
            out.append({"role": "system", "content": f"reminder {i}"})
    return out


def test_late_system_messages_are_converted_in_place_and_stay_identical(store):
    msgs = _with_late_system(_history(30))
    assert any(m["role"] == "system" for m in msgs)
    _prime(_body(msgs[:45]), SESSION, store)
    info: dict = {}
    got = _cached(_body(msgs), SESSION, store, info=info)
    assert info["hit"] and info["reused"] >= 30
    assert _same(got, _run(_body(msgs)))


def test_a_leading_system_message_is_never_cut(store):
    msgs = [{"role": "system", "content": "lead"}, *_history(30)]
    _prime(_body(msgs[:41]), SESSION, store)
    info: dict = {}
    got = _cached(_body(msgs), SESSION, store, info=info)
    assert not info["hit"]
    assert _same(got, _run(_body(msgs)))


def test_no_session_converts_whole_and_stores_nothing(store):
    msgs = _history(30)
    info: dict = {}
    got = _cached(_body(msgs), None, store, info=info)
    assert not info["hit"] and len(store) == 0
    assert _same(got, _run(_body(msgs)))


def test_a_short_history_is_converted_whole(store):
    msgs = _history(3)
    got = _cached(_body(msgs), SESSION, store)
    assert len(store) == 0
    assert _same(got, _run(_body(msgs)))


def test_renaming_a_tool_never_serves_the_old_conversion(store):
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store)
    renamed = _tools(("read_file", "write", "grep"))
    for m in msgs:  # the history follows the rename
        for b in m["content"]:
            if b.get("name") == "read":
                b["name"] = "read_file"
    info: dict = {}
    got = _cached(_body(msgs, tools=renamed), SESSION, store, info=info)
    assert not info["hit"]
    assert _same(got, _run(_body(msgs, tools=renamed)))


@pytest.mark.parametrize(
    "change",
    [
        {"tool_choice": {"type": "any"}},
        {"model": "claude-opus-5-5"},
        {"system": [{"type": "text", "text": "different system"}]},
        {"metadata": {"user_id": "someone_else"}},
        {"temperature": 0.2},
    ],
)
def test_a_changed_request_context_misses(store, change):
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store)
    info: dict = {}
    got = _cached(_body(msgs, **change), SESSION, store, info=info)
    assert not info["hit"]
    assert _same(got, _run(_body(msgs, **change)))


def test_changed_pipeline_options_miss(store):
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store, extra=b"one")
    info: dict = {}
    _cached(_body(msgs), SESSION, store, extra=b"two", info=info)
    assert not info["hit"]


def test_a_moved_cache_control_still_equals_uncached(store):
    msgs = _history(30)
    first = copy.deepcopy(msgs[:41])
    first[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
    _prime(_body(first), SESSION, store)
    second = copy.deepcopy(msgs)
    second[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
    info: dict = {}
    got = _cached(_body(second), SESSION, store, info=info)
    assert info["hit"]
    assert _same(got, _run(_body(second)))


def test_editing_an_old_message_ends_the_reuse_there(store):
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store)
    edited = copy.deepcopy(msgs)
    edited[10]["content"][0]["text"] = "an old message was edited"
    info: dict = {}
    got = _cached(_body(edited), SESSION, store, info=info)
    assert info["reused"] < 10
    assert _same(got, _run(_body(edited)))


def test_a_compaction_is_a_miss_and_equals_uncached(store):
    msgs = _history(30)
    _prime(_body(msgs), SESSION, store)
    summary = {"role": "user", "content": [{"type": "text", "text": "summary"}]}
    compacted = [summary] + msgs[-21:]
    if compacted[1]["role"] != "assistant":
        compacted = [summary] + msgs[-20:]
    info: dict = {}
    got = _cached(_body(compacted), SESSION, store, info=info)
    assert not info["hit"]
    assert _same(got, _run(_body(compacted)))


def test_two_sessions_never_share_a_cursor(store):
    msgs = _history(30)
    other = "99999999-2222-4333-8444-555555555555"
    _prime(_body(msgs), SESSION, store)
    info: dict = {}
    got = _cached(_body(msgs), other, store, info=info)
    assert not info["hit"]
    assert _same(got, _run(_body(msgs)))


def test_a_reused_id_with_another_conversation_misses(store):
    _prime(_body(_history(30, tag="a")), SESSION, store)
    other = _history(30, tag="b")
    info: dict = {}
    got = _cached(_body(other), SESSION, store, info=info)
    assert info["reused"] == 0
    assert _same(got, _run(_body(other)))


def test_an_open_tool_call_is_never_a_boundary():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}],
        },
        {"role": "user", "content": [{"type": "text", "text": "no result yet"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    ]
    # the only user-then-assistant boundary after the call is open (t1 pending)
    scanned = pc.closed_ends(msgs, 0, len(msgs))
    assert scanned is not None and scanned[0] == [1]


def test_a_result_without_its_call_in_the_segment_is_unsafe():
    msgs = _history(5)
    assert pc.closed_ends(msgs, 2, len(msgs)) is None  # starts on a result


def test_the_store_never_exceeds_its_byte_budget():
    small = pc.PrefixCache(max_bytes=1)
    for n in range(3):
        body = _body(_history(30, tag=str(n)))
        for _ in range(2):
            info: dict = {}
            got = _cached(body, f"s{n}", small, info=info)
            assert not info["hit"]
            assert _same(got, _run(body))
    assert len(small) == 0
    assert small.bytes_used == 0
    assert small.stats["evict"] == 6


def _sized_cursor(size: int) -> pc._Cursor:
    return pc._Cursor(
        fp=b"",
        keys=[],
        out=[],
        ends=[],
        call_ids=[],
        call_sigs=[],
        size=size,
    )


def test_an_exact_fit_cursor_stays_and_an_oversize_replacement_is_dropped():
    small = pc.PrefixCache(max_bytes=10)
    small.put("s", _sized_cursor(10))
    assert small.bytes_used == 10 and len(small) == 1
    small.put("s", _sized_cursor(11))
    assert small.bytes_used == 0 and len(small) == 0
    assert small.stats["evict"] == 1


def test_the_store_expires_an_idle_session(store):
    store.ttl_s = 0.05
    _prime(_body(_history(30)), SESSION, store)
    assert len(store) == 1
    time.sleep(0.1)
    assert store.get(SESSION) is None


def test_a_server_tool_block_makes_the_segment_uncuttable():
    msgs = _history(5)
    msgs[2]["content"].append(
        {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}}
    )
    assert pc.closed_ends(msgs, 0, len(msgs)) is None


def _run_with_metadata(body: dict, meta: dict) -> dict:
    """Pipeline run that injects ``meta[tool_call_id]`` the way the gateway does."""

    def hook(ir):
        for message in ir["messages"]:
            for part in message.get("content", []):
                if part.get("type") == "tool_call" and part["tool_call_id"] in meta:
                    part["provider_metadata"] = {
                        "google": {"thought_signature": meta[part["tool_call_id"]]}
                    }

    pipe = ConversionPipeline(
        "messages", "chat_completions", upstream_model="m", log_warnings=False
    )
    ir = pipe.read_request(copy.deepcopy(body), on_ir_ready=hook)
    return pipe.write_request(ir)


def test_a_metadata_entry_that_arrives_late_is_not_served_stale(store):
    msgs = _history(30)
    meta: dict[str, str] = {}

    def convert(body):
        return pc.convert_messages_request(
            copy.deepcopy(body),
            SESSION,
            lambda b: _run_with_metadata(b, meta),
            cache=store,
            resolver=lambda ids: [meta.get(i) for i in ids],
        )

    convert(_body(msgs[:41]))
    convert(_body(msgs[:41]))
    meta["toolu_a0003"] = "late-signature"  # an old call gains metadata
    info: dict = {}
    got = pc.convert_messages_request(
        copy.deepcopy(_body(msgs)),
        SESSION,
        lambda b: _run_with_metadata(b, meta),
        cache=store,
        resolver=lambda ids: [meta.get(i) for i in ids],
        info=info,
    )
    assert info["reused"] < 12  # the reuse stops before the changed call
    assert _same(got, _run_with_metadata(_body(msgs), meta))


def _convert_meta(body, meta, store, info=None):
    return pc.convert_messages_request(
        copy.deepcopy(body),
        SESSION,
        lambda b: _run_with_metadata(b, meta),
        cache=store,
        resolver=lambda ids: [meta.get(i) for i in ids],
        info=info,
    )


def test_an_expired_metadata_entry_is_not_served_stale(store):
    msgs = _history(30)
    meta = {"toolu_a0002": "sig"}
    for _ in range(2):
        _convert_meta(_body(msgs[:41]), meta, store)
    del meta["toolu_a0002"]  # the store's TTL dropped it
    got = _convert_meta(_body(msgs), meta, store)
    assert _same(got, _run_with_metadata(_body(msgs), meta))


def test_unchanged_metadata_keeps_the_reuse(store):
    msgs = _history(30)
    meta = {"toolu_a0002": "sig"}
    for _ in range(2):
        _convert_meta(_body(msgs[:41]), meta, store)
    info: dict = {}
    got = _convert_meta(_body(msgs), meta, store, info=info)
    assert info["reused"] >= 30
    assert _same(got, _run_with_metadata(_body(msgs), meta))


def test_the_first_request_leaves_a_key_chain_and_converts_whole(store):
    msgs = _history(30)
    info: dict = {}
    got = _cached(_body(msgs[:41]), SESSION, store, info=info)
    assert info["segments"] == 1 and not info["hit"]
    cursor = store.get(SESSION)
    assert len(store) == 1 and cursor is not None and cursor.out is None
    assert _same(got, _run(_body(msgs[:41])))


def test_a_context_change_every_turn_never_seeds(store):
    msgs = _history(30)
    for i in range(4):
        info: dict = {}
        got = _cached(
            _body(msgs[: 41 + 2 * i], temperature=0.1 * (i + 1)),
            SESSION,
            store,
            info=info,
        )
        assert info["segments"] == 1 and not info["hit"]
        cursor = store.get(SESSION)
        assert cursor is not None and cursor.out is None
        assert _same(got, _run(_body(msgs[: 41 + 2 * i], temperature=0.1 * (i + 1))))


def test_editing_the_returned_system_message_does_not_reach_the_cursor(store):
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store)
    first = _cached(_body(msgs), SESSION, store)
    assert first["messages"][0]["role"] == "system"
    first["messages"][0]["content"] = "edited by a caller"
    again = _cached(_body(msgs), SESSION, store)
    assert _same(again, _run(_body(msgs)))


# -- what a caller needs to finish a request that ran on the tail only ----------


def _noted(body, session, store, *, notes, info):
    """Run with a ``record`` hook that reports one note per segment run."""
    calls = []

    def run(b):
        calls.append(len(b["messages"]))
        return _run(b)

    def record():
        return ((f"warned-{len(calls)}",), f"head-{len(calls)}")

    out = pc.convert_messages_request(
        copy.deepcopy(body),
        session,
        run,
        extra=b"x",
        cache=store,
        info=info,
        record=record,
    )
    notes.append(list(calls))
    return out


def test_a_hit_hands_back_the_prefix_warnings_and_head(store):
    msgs = _history(40)
    notes: list = []
    for n in (41, 61, 71):
        info: dict = {}
        _noted(_body(msgs[:n]), SESSION, store, notes=notes, info=info)
    info = {}
    got = _noted(_body(msgs), SESSION, store, notes=notes, info=info)
    assert _same(got, _run(_body(msgs)))
    assert info["hit"] and info["covered"] >= info["reused"] > 0
    assert info["head"] is not None and info["head"].startswith("head-")
    assert info["replay"] and all(w.startswith("warned-") for w in info["replay"])


def _ledger(notes):
    return pc._Cursor(
        fp=b"",
        keys=[],
        out=[],
        ends=[(10, 10, 0), (20, 20, 0), (30, 30, 0), (40, 40, 0)],
        call_ids=[],
        call_sigs=[],
        size=0,
        notes=notes,
    )


def test_a_cut_inside_a_segment_that_warned_backs_off_to_its_start():
    warned = _ledger([(20, ()), (40, ("lost something",))])
    assert pc._snap_to_segment(warned, (30, 30, 0)) == (20, 20, 0)
    # A cut on a segment end is not inside one.
    assert pc._snap_to_segment(warned, (40, 40, 0)) == (40, 40, 0)
    assert pc._snap_to_segment(warned, (20, 20, 0)) == (20, 20, 0)


def test_a_cut_inside_a_clean_segment_stays_where_it_is():
    clean = _ledger([(20, ()), (40, ())])
    assert pc._snap_to_segment(clean, (30, 30, 0)) == (30, 30, 0)


def test_a_url_image_is_never_cut(store):
    msgs = _history(30)
    msgs[0]["content"] = [
        {"type": "image", "source": {"type": "url", "url": "http://x.invalid/a.png"}},
        {"type": "text", "text": "go"},
    ]
    assert pc.closed_ends(msgs, 0, len(msgs) - 4) is None


def test_the_scope_guard_names_what_it_refuses(monkeypatch):
    ok = _body(_history(3))
    assert pc.scope_refusal(ok, source="messages", target="chat_completions") is None
    assert pc.scope_refusal(ok, source="messages", target="messages")
    assert pc.scope_refusal(ok, source="chat_completions", target="chat_completions")
    mcp = {**ok, "mcp_servers": [{"name": "s"}]}
    assert pc.scope_refusal(mcp, source="messages", target="chat_completions")
    server_tool = {**ok, "tools": [{"type": "web_search_20250305", "name": "w"}]}
    assert pc.scope_refusal(server_tool, source="messages", target="chat_completions")

    class _Global:
        def __repr__(self) -> str:
            return "truncate_images(3)"

    class _Shim:
        ir_transforms = (_Global(),)
        pre_ir_transforms = ()
        post_ir_transforms = ()

    import llm_rosetta.contracts.resolver as resolver

    monkeypatch.setattr(resolver, "resolve_shim", lambda s: _Shim())
    why = pc.scope_refusal(
        ok, source="messages", target="chat_completions", shim="anything"
    )
    assert why and "whole request" in why


def test_the_snapshot_reports_counters_and_size(store):
    msgs = _history(30)
    _prime(_body(msgs[:41]), SESSION, store)
    _cached(_body(msgs), SESSION, store)
    snap = store.snapshot()
    assert snap["hit"] >= 1 and snap["bytes"] > 0 and snap["sessions"] == 1
    assert {"miss", "skip", "refused", "evict", "msgs_reused", "max_bytes"} <= set(snap)
