"""Unit tests for the per-entry LRU cache infrastructure."""

import subprocess
import sys
from unittest.mock import patch

from llm_rosetta.converters.base.helpers.cache import (
    DEFAULT_TTL,
    LRUCache,
    _SENTINEL,
    _canonical_json_bytes,
    cache_info,
    clear_all_caches,
    entry_cache_key,
    get_cached_tool,
    get_cached_tool_with_key,
    is_ir_validated,
    mark_ir_validated,
    put_cached_tool,
    schema_cache_key,
)


# ---------------------------------------------------------------------------
# _canonical_json_bytes
# ---------------------------------------------------------------------------


class TestCanonicalJsonBytes:
    def test_sort_keys(self):
        """Dict key order should not affect output."""
        a = _canonical_json_bytes({"b": 2, "a": 1})
        b = _canonical_json_bytes({"a": 1, "b": 2})
        assert a == b

    def test_compact_separators(self):
        result = _canonical_json_bytes({"key": "value"})
        assert b" " not in result  # no whitespace


# ---------------------------------------------------------------------------
# entry_cache_key
# ---------------------------------------------------------------------------


class TestEntryCacheKey:
    def test_deterministic(self):
        tool = {"name": "foo", "type": "function"}
        k1 = entry_cache_key("test:from_p", tool)
        k2 = entry_cache_key("test:from_p", tool)
        assert k1 == k2

    def test_varies_by_tag(self):
        tool = {"name": "foo", "type": "function"}
        k1 = entry_cache_key("anthropic:from_p", tool)
        k2 = entry_cache_key("openai_chat:from_p", tool)
        assert k1 != k2

    def test_varies_by_direction(self):
        tool = {"name": "foo", "type": "function"}
        k1 = entry_cache_key("anthropic:from_p", tool)
        k2 = entry_cache_key("anthropic:to_p", tool)
        assert k1 != k2

    def test_varies_by_content(self):
        tool_a = {"name": "foo", "type": "function"}
        tool_b = {"name": "bar", "type": "function"}
        assert entry_cache_key("t", tool_a) != entry_cache_key("t", tool_b)

    def test_order_independent_within_dict(self):
        """Same dict content with different key order → same key."""
        tool_a = {"type": "function", "name": "foo"}
        tool_b = {"name": "foo", "type": "function"}
        assert entry_cache_key("t", tool_a) == entry_cache_key("t", tool_b)


# ---------------------------------------------------------------------------
# schema_cache_key
# ---------------------------------------------------------------------------


class TestSchemaCacheKey:
    def test_deterministic(self):
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        assert schema_cache_key(schema) == schema_cache_key(schema)

    def test_extra_strip_keys_affects_key(self):
        schema = {"type": "object"}
        k1 = schema_cache_key(schema, None)
        k2 = schema_cache_key(schema, frozenset({"additionalProperties"}))
        assert k1 != k2


# ---------------------------------------------------------------------------
# LRUCache
# ---------------------------------------------------------------------------


class TestLRUCache:
    def test_basic_get_put(self):
        cache = LRUCache(maxsize=4)
        cache.put(1, "one")
        assert cache.get(1) == "one"

    def test_miss_returns_sentinel(self):
        cache = LRUCache(maxsize=4)
        assert cache.get(999) is _SENTINEL

    def test_eviction_at_maxsize(self):
        cache = LRUCache(maxsize=2)
        cache.put(1, "a")
        cache.put(2, "b")
        cache.put(3, "c")  # evicts key=1
        assert cache.get(1) is _SENTINEL
        assert cache.get(2) == "b"
        assert cache.get(3) == "c"

    def test_move_to_end_on_access(self):
        cache = LRUCache(maxsize=2)
        cache.put(1, "a")
        cache.put(2, "b")
        cache.get(1)  # access 1 → moves to end
        cache.put(3, "c")  # should evict 2 (now LRU), not 1
        assert cache.get(1) == "a"
        assert cache.get(2) is _SENTINEL
        assert cache.get(3) == "c"

    def test_update_existing_key(self):
        cache = LRUCache(maxsize=4)
        cache.put(1, "old")
        cache.put(1, "new")
        assert cache.get(1) == "new"
        assert cache.info()["currsize"] == 1

    def test_clear_resets_all(self):
        cache = LRUCache(maxsize=4)
        cache.put(1, "a")
        cache.get(1)  # 1 hit
        cache.get(2)  # 1 miss
        cache.clear()
        assert cache.get(1) is _SENTINEL
        info = cache.info()
        assert info["hits"] == 0
        assert info["misses"] == 1  # the miss from get(1) after clear

    def test_info_counters(self):
        cache = LRUCache(maxsize=4)
        cache.put(1, "a")
        cache.get(1)  # hit
        cache.get(1)  # hit
        cache.get(2)  # miss
        info = cache.info()
        assert info["hits"] == 2
        assert info["misses"] == 1
        assert info["currsize"] == 1
        assert info["maxsize"] == 4

    def test_check_integrity_clean(self):
        """check_integrity returns empty list when nothing is mutated."""
        cache = LRUCache(maxsize=4, ttl=None)
        cache.put(1, [{"name": "foo"}])
        cache.put(2, [{"name": "bar"}])
        assert cache.check_integrity() == []

    def test_check_integrity_detects_mutation(self):
        """check_integrity catches in-place mutation of cached values."""
        cache = LRUCache(maxsize=4, ttl=None)
        original = [{"name": "foo", "params": {"type": "object"}}]
        cache.put(1, original)
        original[0]["name"] = "MUTATED"
        assert cache.check_integrity() == [1]

    def test_check_integrity_detects_deep_mutation(self):
        """check_integrity catches nested dict mutation."""
        cache = LRUCache(maxsize=4, ttl=None)
        data = [{"name": "foo", "params": {"type": "object", "props": {}}}]
        cache.put(1, data)
        data[0]["params"]["props"]["new_key"] = "injected"
        assert cache.check_integrity() == [1]

    def test_verify_mode_evicts_mutated_on_get(self):
        """With verify=True, get() detects mutation and returns miss."""
        cache = LRUCache(maxsize=4, ttl=None, verify=True)
        data = [{"name": "foo"}]
        cache.put(1, data)
        assert cache.get(1) == data  # hit
        data[0]["name"] = "MUTATED"
        assert cache.get(1) is _SENTINEL  # self-healed miss
        assert cache.info()["corruptions"] == 1
        assert cache.info()["currsize"] == 0

    def test_verify_off_by_default(self):
        """With default verify=False, get() does not check fingerprint."""
        cache = LRUCache(maxsize=4, ttl=None)
        data = [{"name": "foo"}]
        cache.put(1, data)
        data[0]["name"] = "MUTATED"
        result = cache.get(1)
        assert result[0]["name"] == "MUTATED"
        assert cache.info()["corruptions"] == 0

    def test_no_ttl(self):
        """ttl=None disables expiry — entries live until LRU-evicted."""
        cache = LRUCache(maxsize=4, ttl=None)
        cache.put(1, "a")
        assert cache.get(1) == "a"
        assert cache.info()["ttl"] is None

    def test_ttl_expiry(self):
        """Entry should expire after TTL elapses with no intervening access."""
        cache = LRUCache(maxsize=4, ttl=10.0)
        base_time = 1000.0
        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time,
        ):
            cache.put(1, "a")

        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time + 10.0,
        ):
            assert cache.get(1) is _SENTINEL

        assert cache.info()["expirations"] == 1
        assert cache.info()["currsize"] == 0

    def test_put_resets_ttl(self):
        """Re-putting the same key should reset the TTL deadline."""
        cache = LRUCache(maxsize=4, ttl=10.0)
        base_time = 1000.0
        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time,
        ):
            cache.put(1, "a")

        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time + 8.0,
        ):
            cache.put(1, "b")

        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time + 15.0,
        ):
            assert cache.get(1) == "b"

    def test_get_refreshes_ttl(self):
        """Reading an entry should refresh its TTL deadline."""
        cache = LRUCache(maxsize=4, ttl=10.0)
        base_time = 1000.0
        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time,
        ):
            cache.put(1, "a")

        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time + 8.0,
        ):
            assert cache.get(1) == "a"

        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time + 15.0,
        ):
            assert cache.get(1) == "a"

        with patch(
            "llm_rosetta.converters.base.helpers.cache.time.monotonic",
            return_value=base_time + 26.0,
        ):
            assert cache.get(1) is _SENTINEL

    def test_default_ttl(self):
        """Module-level singletons should use DEFAULT_TTL."""
        assert DEFAULT_TTL == 1800.0
        cache = LRUCache(maxsize=4)
        assert cache.info()["ttl"] == DEFAULT_TTL


# ---------------------------------------------------------------------------
# Per-entry tool helpers
# ---------------------------------------------------------------------------


class TestToolEntryHelpers:
    def test_get_put_roundtrip(self):
        clear_all_caches()
        put_cached_tool(
            "test:from_p", {"name": "foo"}, {"type": "function", "name": "foo"}
        )
        result = get_cached_tool("test:from_p", {"name": "foo"})
        assert result == {"type": "function", "name": "foo"}

    def test_miss_returns_sentinel(self):
        clear_all_caches()
        assert get_cached_tool("test:from_p", {"name": "missing"}) is _SENTINEL

    def test_different_tags_dont_collide(self):
        clear_all_caches()
        tool = {"name": "foo"}
        put_cached_tool("anthropic:from_p", tool, "anthropic_result")
        put_cached_tool("openai_chat:from_p", tool, "openai_result")
        assert get_cached_tool("anthropic:from_p", tool) == "anthropic_result"
        assert get_cached_tool("openai_chat:from_p", tool) == "openai_result"


# ---------------------------------------------------------------------------
# Unified IR validation helpers
# ---------------------------------------------------------------------------


class TestIRValidationHelpers:
    def test_not_validated_initially(self):
        clear_all_caches()
        msg = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        assert is_ir_validated("ir.message", msg) is False

    def test_mark_and_check(self):
        clear_all_caches()
        msg = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        mark_ir_validated("ir.message", msg)
        assert is_ir_validated("ir.message", msg) is True

    def test_different_entries_independent(self):
        clear_all_caches()
        msg1 = {"role": "user", "content": [{"type": "text", "text": "hello"}]}
        msg2 = {"role": "user", "content": [{"type": "text", "text": "world"}]}
        mark_ir_validated("ir.message", msg1)
        assert is_ir_validated("ir.message", msg1) is True
        assert is_ir_validated("ir.message", msg2) is False

    def test_dict_key_order_dependent(self):
        """pickle-based validation keys are key-order dependent.

        Different key order → cache miss → re-validate (safe).
        """
        clear_all_caches()
        msg1 = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        msg2 = {"content": [{"type": "text", "text": "hi"}], "role": "user"}
        mark_ir_validated("ir.message", msg1)
        assert is_ir_validated("ir.message", msg2) is False

    def test_different_tags_independent(self):
        """Same content with different tags should not collide."""
        clear_all_caches()
        entry = {"name": "foo", "type": "function"}
        mark_ir_validated("ir.tool", entry)
        assert is_ir_validated("ir.tool", entry) is True
        assert is_ir_validated("ir.message", entry) is False

    def test_cross_converter_sharing(self):
        """IR validation is converter-agnostic — no converter tag."""
        clear_all_caches()
        tool = {"type": "function", "name": "foo", "description": "d", "parameters": {}}
        mark_ir_validated("ir.tool", tool)
        # Same IR tool, different "converter" — should still hit
        assert is_ir_validated("ir.tool", tool) is True


# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------


class TestModuleSingletons:
    def test_clear_all_caches(self):
        from llm_rosetta.converters.base.helpers.cache import (
            ir_validation_cache,
            sanitize_cache,
            tool_entry_cache,
        )

        tool_entry_cache.put(1, "x")
        sanitize_cache.put(2, "y")
        ir_validation_cache.put(3, True)

        clear_all_caches()

        assert tool_entry_cache.get(1) is _SENTINEL
        assert sanitize_cache.get(2) is _SENTINEL
        assert ir_validation_cache.get(3) is _SENTINEL

    def test_cache_info_structure(self):
        info = cache_info()
        assert set(info.keys()) == {"tool_entry", "sanitize", "ir_validation"}
        for v in info.values():
            assert "hits" in v
            assert "misses" in v
            assert "expirations" in v
            assert "corruptions" in v
            assert "currsize" in v
            assert "maxsize" in v
            assert "ttl" in v


# ---------------------------------------------------------------------------
# _content_hash_bytes (pickle-based, Layer 1)
# ---------------------------------------------------------------------------


class TestContentHashBytes:
    def test_deterministic(self):
        from llm_rosetta.converters.base.helpers.cache import _content_hash_bytes

        obj = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        assert _content_hash_bytes(obj) == _content_hash_bytes(obj)

    def test_different_content_different_bytes(self):
        from llm_rosetta.converters.base.helpers.cache import _content_hash_bytes

        a = _content_hash_bytes({"text": "hello"})
        b = _content_hash_bytes({"text": "world"})
        assert a != b

    def test_key_order_dependent(self):
        """pickle is key-order dependent — this is the trade-off for speed."""
        from llm_rosetta.converters.base.helpers.cache import _content_hash_bytes

        a = _content_hash_bytes({"a": 1, "b": 2})
        b = _content_hash_bytes({"b": 2, "a": 1})
        assert a != b

    def test_faster_than_json(self):
        """pickle should be meaningfully faster than json for nested dicts."""
        import json
        import time

        from llm_rosetta.converters.base.helpers.cache import _content_hash_bytes

        obj = {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello " * 50},
                {
                    "type": "tool_call",
                    "tool_call_id": "tc_1",
                    "tool_name": "fn",
                    "input": {"arg": "value " * 20},
                },
            ],
        }

        n = 1000
        t0 = time.perf_counter()
        for _ in range(n):
            _content_hash_bytes(obj)
        t_pickle = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(n):
            json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
        t_json = time.perf_counter() - t0

        speedup = t_json / t_pickle
        assert speedup > 2.0, f"Expected >2x speedup, got {speedup:.1f}x"


# ---------------------------------------------------------------------------
# GenerationalSet (Layer 2)
# ---------------------------------------------------------------------------


class TestGenerationalSet:
    def test_put_and_get(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet()
        gs.put(42, True)
        assert gs.get(42) is True

    def test_miss_returns_sentinel(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet()
        assert gs.get(999) is _SENTINEL

    def test_clear(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet()
        gs.put(1, True)
        gs.put(2, True)
        gs.clear()
        assert gs.get(1) is _SENTINEL
        assert gs.get(2) is _SENTINEL

    def test_rotation_evicts_old_generation(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet(rotate_interval=3600.0)
        gs.put(1, True)
        assert gs.get(1) is True

        # Force first rotation
        gs._last_rotate -= 7200.0
        gs._maybe_rotate()
        # Entry moved to previous generation — should still be findable
        assert gs.get(1) is True

        # Force second rotation — entry was promoted by get(),
        # so it survives this rotation too
        gs._last_rotate -= 7200.0
        gs._maybe_rotate()
        assert gs.get(1) is True

        # Now don't access it, force two rotations
        gs._last_rotate -= 7200.0
        gs._maybe_rotate()
        gs._last_rotate -= 7200.0
        gs._maybe_rotate()
        assert gs.get(1) is _SENTINEL

    def test_get_promotes_to_current(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet(rotate_interval=3600.0)
        gs.put(1, True)
        # Force rotation
        gs._last_rotate -= 7200.0
        gs._maybe_rotate()
        # Entry is in previous, get() should promote to current
        assert gs.get(1) is True
        assert 1 in gs._current

    def test_info_structure(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet()
        gs.put(1, True)
        gs.get(1)  # hit
        gs.get(2)  # miss
        info = gs.info()
        assert info["hits"] == 1
        assert info["misses"] == 1
        assert info["currsize"] == 1
        assert "ttl" in info

    def test_check_integrity_always_empty(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet()
        gs.put(1, True)
        assert gs.check_integrity() == []

    def test_hit_miss_counters(self):
        from llm_rosetta.converters.base.helpers.cache import GenerationalSet

        gs = GenerationalSet()
        gs.put(10, True)
        gs.get(10)
        gs.get(10)
        gs.get(99)  # miss
        info = gs.info()
        assert info["hits"] == 2
        assert info["misses"] == 1


# ---------------------------------------------------------------------------
# Epoch guard (_entry_signal + the per-session key chain, Layer 3)
# ---------------------------------------------------------------------------


class TestEntrySignal:
    def test_text_part(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        sig = _entry_signal({"type": "text", "text": "hello world"})
        assert isinstance(sig, int)
        # Same input → same signal
        assert sig == _entry_signal({"type": "text", "text": "hello world"})
        # Different text → different signal
        assert sig != _entry_signal({"type": "text", "text": "goodbye world"})

    def test_tool_call_part(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        tc = {
            "type": "tool_call",
            "tool_call_id": "tc_1",
            "tool_name": "read_file",
            "input": {"path": "/tmp/x"},
        }
        sig = _entry_signal(tc)
        assert isinstance(sig, int)
        # Different tool → different signal
        tc2 = {**tc, "tool_name": "write_file"}
        assert sig != _entry_signal(tc2)

    def test_tool_result_part(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        tr = {"type": "tool_result", "tool_call_id": "tc_1", "result": "output text"}
        sig = _entry_signal(tr)
        assert isinstance(sig, int)

    def test_reasoning_part(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        r = {"type": "reasoning", "reasoning": "Let me think..."}
        sig = _entry_signal(r)
        assert isinstance(sig, int)

    def test_tool_definition(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        td = {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
        sig = _entry_signal(td)
        assert isinstance(sig, int)
        # Different tool → different signal
        td2 = {**td, "name": "write_file"}
        assert sig != _entry_signal(td2)

    def test_message_envelope(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        msg = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        sig = _entry_signal(msg)
        assert isinstance(sig, int)

    def test_image_part(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        img = {"type": "image", "image_url": "https://example.com/img.png"}
        sig = _entry_signal(img)
        assert isinstance(sig, int)

    def test_citation_part(self):
        from llm_rosetta.converters.base.helpers.cache import _entry_signal

        cit = {"type": "citation", "url": "https://example.com/doc"}
        sig = _entry_signal(cit)
        assert isinstance(sig, int)


class TestEpochChain:
    """The per-session key chain: what may skip verification, and what may not."""

    def _entries(self, texts: list[str]) -> list[dict]:
        return [
            {"role": "user", "content": [{"type": "text", "text": t}]} for t in texts
        ]

    def test_same_list_is_fully_covered(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        msgs = self._entries(["hi", "hello", "again"])
        record_epoch("s", "messages", "ir.message", msgs)
        assert epoch_prefix("s", "messages", "ir.message", msgs) == len(msgs)

    def test_an_unknown_session_is_not_covered(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix

        msgs = self._entries(["hi"])
        assert epoch_prefix("nobody", "messages", "ir.message", msgs) == 0

    def test_different_content_is_not_covered(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        record_epoch("s", "messages", "ir.message", self._entries(["hi"]))
        assert epoch_prefix("s", "messages", "ir.message", self._entries(["bye"])) == 0

    def test_an_append_covers_the_old_prefix(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        old = self._entries(["hi", "hello"])
        record_epoch("s", "messages", "ir.message", old)
        grown = self._entries(["hi", "hello", "new"])
        assert epoch_prefix("s", "messages", "ir.message", grown) == 2

    def test_a_shorter_verified_prefix_is_covered(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        record_epoch("s", "messages", "ir.message", self._entries(["hi", "hello"]))
        shorter = self._entries(["hi"])
        assert epoch_prefix("s", "messages", "ir.message", shorter) == 1

    def test_empty_list(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix

        assert epoch_prefix("s", "messages", "ir.message", []) == 0

    def test_different_tag_is_not_covered(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        msgs = self._entries(["hi"])
        record_epoch("s", "messages", "ir.message", msgs)
        assert epoch_prefix("s", "messages", "ir.tool", msgs) == 0

    def test_different_field_is_not_covered(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        msgs = self._entries(["hi"])
        record_epoch("s", "messages", "ir.message", msgs)
        assert epoch_prefix("s", "tools", "ir.message", msgs) == 0

    def test_a_mutation_at_any_position_is_detected(self):
        """The chain stops at the first entry that changed."""
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        msgs = self._entries([f"msg {i}" for i in range(10)])
        record_epoch("s", "messages", "ir.message", msgs)

        for pos in [0, 3, 5, 9]:
            modified = self._entries([f"msg {i}" for i in range(10)])
            modified[pos]["content"] = [{"type": "text", "text": "CHANGED"}]
            assert epoch_prefix("s", "messages", "ir.message", modified) == pos, (
                f"Mutation at position {pos} not detected"
            )

    def test_a_middle_reorder_is_detected(self):
        """The old XOR aggregate was order-insensitive; the chain is not."""
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        record_epoch("s", "messages", "ir.message", self._entries(["a", "b", "c"]))
        reordered = self._entries(["a", "c", "b"])
        assert epoch_prefix("s", "messages", "ir.message", reordered) == 1

    def test_insertion_is_detected(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        record_epoch("s", "messages", "ir.message", self._entries(["a", "b"]))
        inserted = self._entries(["a", "x", "b"])
        assert epoch_prefix("s", "messages", "ir.message", inserted) == 1

    def test_removal_is_detected(self):
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        record_epoch("s", "messages", "ir.message", self._entries(["a", "b", "c"]))
        removed = self._entries(["a", "c"])
        assert epoch_prefix("s", "messages", "ir.message", removed) == 1

    def test_two_interleaved_conversations_keep_their_own_chain(self):
        """Interleaving must not evict either conversation's cursor (#1274 S2)."""
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        a = self._entries(["a1", "a2", "a3"])
        b = self._entries(["b1", "b2", "b3"])
        record_epoch("A", "messages", "ir.message", a)
        record_epoch("B", "messages", "ir.message", b)

        assert epoch_prefix("A", "messages", "ir.message", a) == len(a)
        assert epoch_prefix("B", "messages", "ir.message", b) == len(b)

    def test_a_reused_id_with_a_different_prefix_misses(self):
        """A client that reuses an id for another conversation is not believed."""
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        record_epoch("s", "messages", "ir.message", self._entries(["one", "two"]))
        other = self._entries(["different one", "different two"])
        assert epoch_prefix("s", "messages", "ir.message", other) == 0

    def test_the_same_length_and_content_boundaries_do_not_fool_it(self):
        """Equal length, equal first and last, different middle: still a miss."""
        from llm_rosetta.converters.base.helpers.cache import epoch_prefix, record_epoch

        record_epoch(
            "s", "messages", "ir.message", self._entries(["same", "old", "same2"])
        )
        other = self._entries(["same", "new", "same2"])
        assert epoch_prefix("s", "messages", "ir.message", other) == 1

    def test_a_chain_is_cut_at_the_cap(self, monkeypatch):
        """Beyond the cap the prefix is what was stored; the tail is re-checked."""
        import llm_rosetta.converters.base.helpers.cache as cache_module

        monkeypatch.setattr(cache_module, "_EPOCH_CHAIN_MAX", 2)
        msgs = self._entries(["a", "b", "c", "d"])
        cache_module.record_epoch("s", "messages", "ir.message", msgs)
        assert cache_module.epoch_prefix("s", "messages", "ir.message", msgs) == 2

    def test_the_store_is_bounded(self, monkeypatch):
        import llm_rosetta.converters.base.helpers.cache as cache_module

        monkeypatch.setattr(cache_module, "_EPOCH_CHAIN_KEYS", 2)
        msgs = self._entries(["a"])
        for session in ("s1", "s2", "s3"):
            cache_module.record_epoch(session, "messages", "ir.message", msgs)
        assert len(cache_module._epoch_cache) == 2
        # The oldest session was evicted, so it misses.
        assert cache_module.epoch_prefix("s1", "messages", "ir.message", msgs) == 0


class TestEpochCacheIntegration:
    """Test that the session cursor correctly skips per-entry validation."""

    def test_epoch_cache_cleared_on_clear_all(self):
        from llm_rosetta.converters.base.helpers.cache import _epoch_cache

        clear_all_caches()
        _epoch_cache[("test", "field", "tag")] = (42,)
        clear_all_caches()
        assert len(_epoch_cache) == 0

    def _request(self, texts: list[str]) -> dict:
        return {
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": t}]}
                for t in texts
            ],
        }

    def _convert(self, texts: list[str], session: str | None):
        import copy

        from llm_rosetta.ir.context import ConversionContext
        from llm_rosetta.converters.llm.messages import MessagesConverter

        converter = MessagesConverter()
        ctx = ConversionContext(session_key=session)
        return converter.request_from_provider(
            copy.deepcopy(self._request(texts)), context=ctx
        )

    def _count_entry_checks(self, monkeypatch) -> list[str]:
        """Record every per-entry lookup the cursor failed to skip.

        ``is_ir_validated`` is imported inside the converter method, so the
        patch on the cache module is what the next conversion sees.  Counting
        the calls, not cache misses, is what keeps these tests honest: a
        second pass over already-validated entries misses nothing either way.
        """
        import llm_rosetta.converters.base.helpers.cache as cache_module

        real = cache_module.is_ir_validated
        calls: list[str] = []

        def counting(tag, entry):
            calls.append(tag)
            return real(tag, entry)

        monkeypatch.setattr(cache_module, "is_ir_validated", counting)
        return calls

    def test_second_call_skips_per_entry_via_epoch(self, monkeypatch):
        """On second call with same data, the cursor short-circuits the list."""
        clear_all_caches()
        texts = ["hello", "hi", "how are you?"]
        ir1 = self._convert(texts, "s")

        calls = self._count_entry_checks(monkeypatch)
        ir2 = self._convert(texts, "s")

        assert calls == [], f"the warm cursor still ran {len(calls)} per-entry checks"
        assert ir1["messages"] == ir2["messages"]

    def test_a_request_without_a_session_still_hits_the_shared_cursor(
        self, monkeypatch
    ):
        clear_all_caches()
        texts = ["hello", "hi"]
        self._convert(texts, None)
        calls = self._count_entry_checks(monkeypatch)
        self._convert(texts, None)
        assert calls == []

    def test_interleaved_conversations_each_skip_per_entry_work(self, monkeypatch):
        """A and B alternating must both stay warm (#1274 S2)."""
        clear_all_caches()
        a = ["a1", "a2", "a3"]
        b = ["b1", "b2", "b3"]
        self._convert(a, "A")
        self._convert(b, "B")

        calls = self._count_entry_checks(monkeypatch)

        self._convert(a, "A")
        after_a = len(calls)
        self._convert(b, "B")

        assert after_a == 0, f"A ran {after_a} per-entry checks after B took a turn"
        assert calls == [], f"B ran {len(calls)} per-entry checks after A took a turn"

    def test_a_per_request_pipeline_still_hits_the_session_cursor(self, monkeypatch):
        """The gateway builds one pipeline per request; the cursor must span them.

        ``ConversionPipeline`` is one-shot by contract, so the warm path has to
        live outside it.  Two pipelines carrying the same session key are the
        production shape (#1274 S2).
        """
        from llm_rosetta.pipeline.chat import ConversionPipeline

        clear_all_caches()
        first = ConversionPipeline("messages", "chat_completions", session_key="S")
        first.convert_request(self._request(["hello", "hi"]))
        assert first.context.session_key == "S"

        calls = self._count_entry_checks(monkeypatch)
        second = ConversionPipeline("messages", "chat_completions", session_key="S")
        second.convert_request(self._request(["hello", "hi"]))

        assert calls == [], f"the second pipeline ran {len(calls)} per-entry checks"

    def test_a_reused_id_with_a_different_prefix_is_verified(self):
        """Same session id, different history: the cursor must not skip it."""
        clear_all_caches()
        self._convert(["one", "two"], "S")
        warm = cache_info()["ir_validation"]["misses"]

        self._convert(["other one", "other two"], "S")
        after = cache_info()["ir_validation"]["misses"]
        assert after > warm

    def test_a_failed_validation_records_no_chain(self, monkeypatch):
        """A chain stored before validation would skip the check that failed."""
        import pytest

        from llm_rosetta.converters.base import converter as converter_module
        from llm_rosetta.converters.base.helpers.cache import _epoch_cache

        def refuse(data):
            raise ValueError("malformed IR")

        clear_all_caches()
        monkeypatch.setattr(converter_module, "validate_ir_request", refuse)
        with pytest.raises(ValueError, match="malformed IR"):
            self._convert(["hello"], "S")
        assert ("S", "messages", "ir.message") not in _epoch_cache


# ---------------------------------------------------------------------------
# #1420 — one key per get+put pair, and fingerprints only where they are read
# ---------------------------------------------------------------------------


def _count_entry_cache_key(monkeypatch):
    """Replace ``entry_cache_key`` with a counting wrapper, and return the log."""
    from llm_rosetta.converters.base.helpers import cache as cache_module

    real = cache_module.entry_cache_key
    calls: list[str] = []

    def counting(tag, entry):
        calls.append(tag)
        return real(tag, entry)

    monkeypatch.setattr(cache_module, "entry_cache_key", counting)
    return calls


class TestOneKeyPerGetPutPair:
    """The miss path must serialize the tool once, not twice (#1420)."""

    def test_the_helper_pair_computes_the_key_once(self, monkeypatch):
        calls = _count_entry_cache_key(monkeypatch)
        tool = {"name": "foo", "description": "bar", "parameters": {"type": "object"}}

        key, cached = get_cached_tool_with_key("test:from_p", tool)
        assert cached is _SENTINEL
        put_cached_tool("test:from_p", tool, {"ir": True}, key=key)

        assert len(calls) == 1
        assert get_cached_tool("test:from_p", tool) == {"ir": True}

    def test_a_cold_converter_pass_computes_one_key_per_tool(self, monkeypatch):
        """The real call site: five tools on a cold cache cost five keys.

        The provider→IR leg stopped being cached in #1410, so the remaining
        cached direction is IR→provider; it is the one this pins.
        """
        from llm_rosetta.converters import ChatCompletionsConverter

        clear_all_caches()
        ir_tools = [
            {
                "name": f"tool_{i}",
                "description": f"tool number {i}",
                "parameters": {"type": "object", "properties": {}},
            }
            for i in range(5)
        ]
        conv = ChatCompletionsConverter()
        calls = _count_entry_cache_key(monkeypatch)

        written = conv._get_cached_ir_tools_to_p(ir_tools)

        assert len(written) == len(ir_tools)
        assert len(calls) == len(ir_tools)


class TestFingerprintsAreOptIn:
    """The mutation fingerprint is recorded only where something reads it."""

    def test_put_records_no_fingerprint_when_the_switch_is_off(self, monkeypatch):
        from llm_rosetta.converters.base.helpers import cache as cache_module

        real = cache_module._canonical_json_bytes
        serialized: list[object] = []

        def counting(value):
            serialized.append(value)
            return real(value)

        monkeypatch.setattr(cache_module, "_canonical_json_bytes", counting)
        monkeypatch.setattr(cache_module, "RECORD_FINGERPRINTS", False)
        cache = LRUCache(maxsize=4, ttl=None)

        cache.put(1, [{"name": "foo"}])

        assert serialized == []
        assert cache._fingerprints == {}
        assert cache.check_integrity() == []

    def test_verify_mode_fingerprints_on_its_own(self, monkeypatch):
        """``verify=True`` compares per hit, so it must record even when off."""
        from llm_rosetta.converters.base.helpers import cache as cache_module

        monkeypatch.setattr(cache_module, "RECORD_FINGERPRINTS", False)
        cache = LRUCache(maxsize=4, ttl=None, verify=True)
        data = [{"name": "foo"}]

        cache.put(1, data)
        assert cache.check_integrity() == []
        data[0]["name"] = "MUTATED"
        assert cache.check_integrity() == [1]
        assert cache.get(1) is _SENTINEL

    def test_check_integrity_skips_entries_stored_with_recording_off(self, monkeypatch):
        """Switching recording on later must not invent corruption.

        ``_fingerprints.get(key)`` would answer ``None`` for an entry stored
        while the switch was off, and ``None != hash(...)`` reported it as
        mutated — a false alarm for an entry that was simply never recorded.
        """
        from llm_rosetta.converters.base.helpers import cache as cache_module

        monkeypatch.setattr(cache_module, "RECORD_FINGERPRINTS", False)
        cache = LRUCache(maxsize=4, ttl=None)
        data = [{"name": "foo"}]
        cache.put(1, data)

        monkeypatch.setattr(cache_module, "RECORD_FINGERPRINTS", True)
        assert cache.check_integrity() == []

        # It stays outside the check, by the same rule: no fingerprint, no
        # verdict.  The suite never relies on this — it records from the start.
        data[0]["name"] = "MUTATED"
        assert cache.check_integrity() == []

    def test_the_default_is_off_in_a_fresh_interpreter(self):
        """The conftest cannot testify for the default: it sets the switch.

        A separate interpreter imports the module as production does, so this
        pins the source default rather than this session's state.  Without it,
        flipping ``RECORD_FINGERPRINTS`` to ``True`` at the definition quietly
        gives the performance win back and every test still passes.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from llm_rosetta.converters.base.helpers import cache; "
                "assert cache.RECORD_FINGERPRINTS is False, cache.RECORD_FINGERPRINTS",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_the_suite_turns_recording_on(self):
        """The conftest switch is what keeps the teardown check alive."""
        from llm_rosetta.converters.base.helpers import cache as cache_module

        assert cache_module.RECORD_FINGERPRINTS is True
