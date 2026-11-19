"""Process-level LRU caching for tool conversion, schema sanitization,
and message validation.

Uses **per-entry** caching: each tool definition, schema, and message is
cached individually by content hash.  This enables:

- **Partial hit**: 30/31 tools unchanged → 30 hits + 1 miss
- **Cross-agent sharing**: two agents sharing 25 tools → 25 shared entries
- **Sliding context window**: old messages TTL-expire, new ones added,
  overlapping ones hit cache

All caches are module-level singletons (converters are recreated per
request, so instance-level caching would be useless).

Thread safety: not needed — the gateway runs a single-threaded async
event loop.

Mutation safety: cached values are returned **without deep copy**.
The conversion pipeline is read-only after each stage produces its
output.  :meth:`LRUCache.check_integrity` (called by the test conftest
on teardown) catches code bugs that accidentally mutate cached objects.
It compares against a fingerprint recorded at ``put()`` time, and that
recording is **off** unless :data:`RECORD_FINGERPRINTS` is set (the test
conftest does) or the cache was built with ``verify=True`` — production
does not pay a serialization per insert for a check it never runs.

Cache keys: tool entries are keyed by canonical JSON + ``hash()``
(#1415).  #1419 closed the search for a faster zero-dependency canonical
key, and #1420 measured the alternatives on production payloads: a
pickle key costs ~64% less to compute (37.4 → 13.5 µs per tool) but
partitions the cache by dict key order — two clients ordering one
374-tool request differently overflow ``maxsize=512`` and evict each
other completely (87.5% → 0% hit rate, +37 ms per request, against the
3–4 ms saved).  32-bit hashes collide (8 crc32 collisions over 300k
client-controlled nonces) and a collision is silent: the slot is
overwritten, so a later ``get`` returns another tool's result.  Keep
canonical JSON; what is worth removing is redundant work on the miss
path, not the serializer.
"""

from __future__ import annotations

import json
import pickle
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

_SENTINEL = object()
"""Cache miss sentinel — distinct from any valid cached value."""

_MISSING = object()
"""Fingerprint sentinel — "no fingerprint recorded", distinct from any hash."""

# Default TTL: 30 minutes.  Long enough to cover most agent sessions
# without a miss; short enough that idle entries don't linger for days.
# The miss penalty is ~2ms, so even aggressive TTL is harmless.
DEFAULT_TTL: float = 1800.0

#: Record a canonical-JSON fingerprint of every value ``LRUCache.put`` stores,
#: so :meth:`LRUCache.check_integrity` can detect a mutated entry.
#:
#: Off in production: the fingerprint is a full serialization of the converted
#: result on every insert, for a check only the test suite runs.  ``tests/
#: conftest.py`` turns it on for the session; ``LRUCache(verify=True)`` implies
#: it, because the per-hit guard compares against the stored fingerprint.
RECORD_FINGERPRINTS: bool = False


# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------


def _content_hash_bytes(obj: Any) -> bytes:
    """Serialize *obj* to bytes for the IR validation key.

    ``pickle.dumps(protocol=5)`` is much faster than canonical JSON.  This key
    feeds :class:`GenerationalSet`, a validation-status set, where a key-order
    divergence costs a re-validation and never a wrong answer.

    It is key-order dependent, and the older note here claimed every converter
    produced identical IR key order.  #1420 measured that this is false:
    ``messages`` propagates the source key order into IR, so this key
    partitions by source format.  Accepted for a status set; the tool key does
    not take this route — see :func:`entry_cache_key`.
    """
    return pickle.dumps(obj, protocol=5)


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize *obj* to deterministic JSON bytes (slow path).

    Only used for mutation-detection fingerprints in :class:`LRUCache`
    where key-order independence across sessions matters.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def entry_cache_key(tag: str, entry: Any) -> int:
    """Compute a cache key for a single entry (tool, message, schema, etc.).

    The key incorporates *tag* (so different converters / directions
    never collide) and canonical JSON bytes of *entry*.  Uses Python's
    built-in ``hash()`` on bytes — 64-bit SipHash, collision probability
    ~10⁻¹⁵ at n=512 entries, more than sufficient for a bounded LRU.

    The serializer stays ``json.dumps(sort_keys=True)`` even though pickle is
    2.8–3.6x faster.  Pickle bytes depend on dict key order and on object identity
    — a shared container is written once and referenced back — so two
    structurally identical requests can serialize differently.  On this path
    the back-reference is what bites: of 93 equal-content IR tool pairs from
    consecutive requests, all had identical key order, all 93 pickled to
    different bytes, and all 93 pickled equal again after a JSON round-trip
    (which keeps key order and drops shared identity).  Pickle's memo can be
    switched off — a C ``_pickle.Pickler`` with ``fast=True`` removes the
    back-reference, 2.09/3.97 µs per key against 6.88/14.39 µs for canonical
    JSON at 93 tools — but it exposes no hook that could impose dict order, so
    key order still changes the bytes and pickle cannot be made canonical
    (#1419).  That is also why the provider→IR cache stays removed rather than
    returning with a faster key: a key has to land in 0.23–0.92 µs to pay for
    itself, against a 0.51 µs LRU hit and a 0.74–1.43 µs conversion per tool
    (#1419).  Under pickle keys, 31 of the 186 tool lookups per request (93
    tools, both directions) became re-conversions (#1410).  The split — pickle for the IR-validation key,
    canonical JSON for entry keys — was set in #842 / #847 and is deliberate.

    #1420 measured this key again on production payloads and kept it: 37.4 µs
    per real tool (median 944 B) against 13.5 µs for a pickle key, and a
    key-order permutation changes the pickle bytes of 620 of 621 real tools —
    two clients that order one 374-tool request differently overflow
    ``maxsize=512`` and evict each other completely (87.5% → 0% hit rate).
    Re-run that measurement before replacing the serializer.

    Args:
        tag: Namespace string (e.g. ``"anthropic:from_p"``).
        entry: The dict/object to hash.

    Returns:
        Integer hash suitable as an LRU cache key.
    """
    return hash(tag.encode() + b"\x00" + _canonical_json_bytes(entry))


def schema_cache_key(
    schema: dict[str, Any],
    extra_strip_keys: frozenset[str] | None = None,
) -> int:
    """Compute a cache key for a single JSON Schema dict.

    Args:
        schema: The JSON Schema to hash.
        extra_strip_keys: Additional provider-specific keys to strip
            (e.g. Google's ``{"additionalProperties"}``).

    Returns:
        Integer hash suitable as an LRU cache key.
    """
    blob = _canonical_json_bytes(schema)
    if extra_strip_keys:
        blob += b"\x00" + ",".join(sorted(extra_strip_keys)).encode()
    return hash(blob)


# ---------------------------------------------------------------------------
# LRU cache with TTL
# ---------------------------------------------------------------------------


class LRUCache:
    """Bounded LRU cache with per-entry TTL.

    Each entry expires *ttl* seconds after it was last **accessed**
    (read or written).  Expired entries are evicted lazily on ``get``
    (treated as a miss).

    **Mutation contract**: cached values are returned by reference.
    Callers **must not** mutate the returned objects — doing so silently
    corrupts the cache for all subsequent requests.  Use
    :meth:`check_integrity` (called by the test conftest on teardown) to
    detect violations; it needs fingerprints, which are recorded only when
    :data:`RECORD_FINGERPRINTS` is on or *verify* is set.  Production
    therefore stores values only, and ``check_integrity`` there answers
    "nothing recorded" rather than "clean".

    Not thread-safe (single-threaded async event loop assumed).

    Args:
        maxsize: Maximum number of entries before LRU eviction.
        ttl: Time-to-live in seconds for each entry.  ``None`` disables
            expiry (entries live until LRU-evicted or cleared).
        verify: When ``True``, ``get()`` re-hashes the cached value on
            every hit and evicts it if mutated (self-healing but ~265µs
            overhead per hit).  Default ``False`` — use
            :meth:`check_integrity` in tests instead.
    """

    __slots__ = (
        "_cache",
        "_fingerprints",
        "_maxsize",
        "_ttl",
        "_verify",
        "_hits",
        "_misses",
        "_expirations",
        "_corruptions",
    )

    def __init__(
        self,
        maxsize: int = 16,
        ttl: float | None = DEFAULT_TTL,
        verify: bool = False,
    ) -> None:
        # value storage: key → (value, deadline)
        self._cache: OrderedDict[int, tuple[Any, float]] = OrderedDict()
        # mutation detection: key → content hash at put() time
        self._fingerprints: dict[int, int] = {}
        self._maxsize = maxsize
        self._ttl = ttl
        self._verify = verify
        self._hits = 0
        self._misses = 0
        self._expirations = 0
        self._corruptions = 0

    def get(self, key: int) -> Any:
        """Return cached value, or :data:`_SENTINEL` on miss.

        Checks key existence and TTL expiry.  On hit the entry is moved
        to the end (most-recently-used) and its TTL deadline is
        refreshed — so an actively-used entry never expires mid-session.

        When *verify* mode is enabled, also re-hashes the value to
        detect in-place mutation — corrupted entries are evicted and
        treated as misses.
        """
        try:
            value, deadline = self._cache[key]
        except KeyError:
            self._misses += 1
            return _SENTINEL

        if self._ttl is not None and time.monotonic() >= deadline:
            del self._cache[key]
            self._fingerprints.pop(key, None)
            self._expirations += 1
            self._misses += 1
            return _SENTINEL

        # Optional mutation guard (off by default, enable for debugging).
        if self._verify:
            current_fp = hash(_canonical_json_bytes(value))
            if current_fp != self._fingerprints.get(key):
                del self._cache[key]
                self._fingerprints.pop(key, None)
                self._corruptions += 1
                self._misses += 1
                return _SENTINEL

        # Refresh TTL on access so active sessions don't see spurious expiry.
        if self._ttl is not None:
            self._cache[key] = (value, time.monotonic() + self._ttl)
        self._cache.move_to_end(key)
        self._hits += 1
        return value

    def put(self, key: int, value: Any) -> None:
        """Store *value* under *key*, evicting the LRU entry if full.

        The TTL deadline is set (or reset) on every ``put``.  A content
        fingerprint is recorded only when :data:`RECORD_FINGERPRINTS` is on
        or the cache was built with ``verify=True``: the serialization is
        paid per insert and only :meth:`check_integrity` / the verify guard
        ever read it.
        """
        deadline = (time.monotonic() + self._ttl) if self._ttl is not None else 0.0
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = (value, deadline)
            self._record_fingerprint(key, value)
            return
        if len(self._cache) >= self._maxsize:
            evicted_key, _ = self._cache.popitem(last=False)  # evict oldest
            self._fingerprints.pop(evicted_key, None)
        self._cache[key] = (value, deadline)
        self._record_fingerprint(key, value)

    def _fingerprinting(self) -> bool:
        """Whether this put/get needs a mutation fingerprint."""
        return RECORD_FINGERPRINTS or self._verify

    def _record_fingerprint(self, key: int, value: Any) -> None:
        """Store or drop the fingerprint for *key*, following the switch.

        Dropping matters when the switch is flipped mid-session (a test that
        disables recording must not leave stale fingerprints behind for
        :meth:`check_integrity` to compare against).
        """
        if self._fingerprinting():
            self._fingerprints[key] = hash(_canonical_json_bytes(value))
        else:
            self._fingerprints.pop(key, None)

    def clear(self) -> None:
        """Remove all entries and reset counters."""
        self._cache.clear()
        self._fingerprints.clear()
        self._hits = 0
        self._misses = 0
        self._expirations = 0
        self._corruptions = 0

    def check_integrity(self) -> list[int]:
        """Verify that no cached value has been mutated since ``put()``.

        Re-hashes every live entry and compares against the fingerprint
        recorded at insertion time.  Returns a list of keys whose values
        have changed — an empty list means the cache is clean.

        **Not called in the hot path.**  Designed for the test conftest
        teardown to catch code bugs that accidentally mutate cached
        objects.  Production ``get()`` does not check — mutations are a
        code bug (users never touch Python objects), not a runtime event.

        With fingerprint recording off (the production default, see
        :data:`RECORD_FINGERPRINTS`) there is nothing to compare, so this
        returns an empty list: "nothing recorded", not "verified clean".

        An entry stored while recording was off is skipped for the same
        reason, so turning the switch on later cannot report it as corrupted.
        The cost is that such an entry is never checked; the test suite turns
        recording on before the first ``put``, so in the suite every entry is.
        """
        if not self._fingerprinting():
            return []
        corrupted: list[int] = []
        for key, (value, _deadline) in self._cache.items():
            recorded = self._fingerprints.get(key, _MISSING)
            if recorded is _MISSING:
                # Not recorded is not modified — and hashing a value we have
                # nothing to compare against would only cost time.
                continue
            if hash(_canonical_json_bytes(value)) != recorded:
                corrupted.append(key)
        return corrupted

    def info(self) -> dict[str, Any]:
        """Return cache statistics."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "expirations": self._expirations,
            "corruptions": self._corruptions,
            "currsize": len(self._cache),
            "maxsize": self._maxsize,
            "ttl": self._ttl,
            "verify": self._verify,
        }


# ---------------------------------------------------------------------------
# Generational set — lightweight eviction for boolean caches
# ---------------------------------------------------------------------------


class GenerationalSet:
    """Two-generation set with time-based rotation for boolean caches.

    Stores only keys (no values) — designed for caches that record
    ``True``/``False`` status (e.g. "has this IR entry been validated?").
    Lookup checks both current and previous generations (two O(1) set
    lookups).  Rotation drops the oldest generation without per-entry
    bookkeeping.

    Provides the same public interface as :class:`LRUCache` (``get``,
    ``put``, ``clear``, ``info``, ``check_integrity``) so it can be
    used as a drop-in replacement for boolean-only caches.

    Size is bounded by rotation interval, not by count.  Each
    generation's set grows without limit between rotations.  Since
    entries are just ``int`` keys (~28 bytes each on CPython), even
    100k entries is ~2.8MB — negligible for a long-running gateway.

    Args:
        rotate_interval: Seconds between generation rotations.
            Entries from sessions ended more than ``rotate_interval``
            seconds ago naturally age out.
    """

    __slots__ = (
        "_current",
        "_previous",
        "_rotate_interval",
        "_last_rotate",
        "_hits",
        "_misses",
        "_rotations",
    )

    def __init__(self, rotate_interval: float = DEFAULT_TTL) -> None:
        self._current: set[int] = set()
        self._previous: set[int] = set()
        self._rotate_interval = rotate_interval
        self._last_rotate = time.monotonic()
        self._hits = 0
        self._misses = 0
        self._rotations = 0

    def _maybe_rotate(self) -> None:
        now = time.monotonic()
        if now - self._last_rotate >= self._rotate_interval:
            self._previous = self._current
            self._current = set()
            self._last_rotate = now
            self._rotations += 1

    def get(self, key: int) -> Any:
        """Return ``True`` on hit, :data:`_SENTINEL` on miss."""
        self._maybe_rotate()
        if key in self._current or key in self._previous:
            self._current.add(key)
            self._hits += 1
            return True
        self._misses += 1
        return _SENTINEL

    def put(self, key: int, value: Any) -> None:
        """Record *key* in the current generation (value is ignored)."""
        self._maybe_rotate()
        self._current.add(key)

    def clear(self) -> None:
        """Remove all entries and reset counters."""
        self._current.clear()
        self._previous.clear()
        self._last_rotate = time.monotonic()
        self._hits = 0
        self._misses = 0
        self._rotations = 0

    def check_integrity(self) -> list[int]:
        """Always returns empty — boolean values cannot be mutated."""
        return []

    def info(self) -> dict[str, Any]:
        """Return cache statistics."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "expirations": 0,
            "corruptions": 0,
            "currsize": len(self._current) + len(self._previous),
            "maxsize": None,
            "ttl": self._rotate_interval,
            "verify": False,
            "rotations": self._rotations,
        }


# ---------------------------------------------------------------------------
# Epoch guard — list-level change detection for fast skip
# ---------------------------------------------------------------------------


def _sig_text(entry: dict[str, Any]) -> int:
    text = entry.get("text", "")
    return hash(("text", len(text), text[:16], text[-16:]))


def _sig_tool_call(entry: dict[str, Any]) -> int:
    inp = entry.get("input", {})
    first_key = next(iter(inp), "") if isinstance(inp, dict) else ""
    return hash(
        (
            "tool_call",
            entry.get("tool_call_id", ""),
            entry.get("tool_name", ""),
            len(inp) if isinstance(inp, (dict, str)) else 0,
            first_key,
        )
    )


def _sig_tool_result(entry: dict[str, Any]) -> int:
    result = entry.get("result")
    if isinstance(result, str):
        rsig = hash(("s", len(result), result[:16], result[-16:]))
    elif isinstance(result, list):
        rsig = hash(("l", len(result)))
    else:
        rsig = hash(type(result))
    return hash(("tool_result", entry.get("tool_call_id", ""), rsig))


def _sig_reasoning(entry: dict[str, Any]) -> int:
    r = entry.get("reasoning", "")
    s = entry.get("signature", "")
    return hash(
        (
            "reasoning",
            len(r),
            r[:16] if r else "",
            r[-16:] if r else "",
            len(s) if s else 0,
            s[:16] if s else "",
            s[-16:] if s else "",
        )
    )


def _sig_refusal(entry: dict[str, Any]) -> int:
    r = entry.get("refusal", "")
    return hash(("refusal", len(r), r[:16], r[-16:]))


def _sig_media(entry: dict[str, Any]) -> int:
    t = entry["type"]
    url = entry.get(f"{t}_url") or entry.get("url", "")
    if url:
        return hash((t, url[:16], url[-16:]))
    data = entry.get("data", "")
    return hash((t, len(data) if data else 0, entry.get("media_type", "")))


def _sig_citation(entry: dict[str, Any]) -> int:
    url = entry.get("url", "")
    if url:
        return hash(("citation", url[:64]))
    return hash(("citation", (entry.get("cited_text", "") or "")[:32]))


_SIGNAL_DISPATCH: dict[str, Any] = {
    "text": _sig_text,
    "tool_call": _sig_tool_call,
    "tool_result": _sig_tool_result,
    "reasoning": _sig_reasoning,
    "refusal": _sig_refusal,
    "image": _sig_media,
    "file": _sig_media,
    "audio": _sig_media,
    "citation": _sig_citation,
}


def _entry_signal(entry: Any) -> int:
    """Compute a lightweight per-entry signal for epoch detection.

    O(1) per entry — field access only, no serialization.  Covers all
    9 IR content part types plus ToolDefinition.
    """
    if not isinstance(entry, dict):
        return hash(type(entry))

    t = entry.get("type", "")
    handler = _SIGNAL_DISPATCH.get(t)
    if handler is not None:
        return handler(entry)

    # ToolDefinition (no "type" field — keyed by "name")
    name = entry.get("name")
    if name is not None:
        desc = entry.get("description", "")
        params = entry.get("parameters", {})
        n_props = len(params.get("properties", {})) if isinstance(params, dict) else 0
        n_req = len(params.get("required", [])) if isinstance(params, dict) else 0
        return hash(("tool_def", name, len(desc) if desc else 0, n_props, n_req))

    # Message envelope (role + content)
    role = entry.get("role")
    if role is not None:
        content = entry.get("content", [])
        if isinstance(content, list):
            parts_sig = 0
            for part in content:
                parts_sig ^= _entry_signal(part)
            return hash((role, len(content), parts_sig))
        return hash((role, hash(content)))

    return hash(pickle.dumps(entry, protocol=5))


#: Distinct ``(session, field, tag)`` chains the epoch store keeps.  A session
#: holds one chain per list field it sends (messages, tools).  Bounded here
#: only so a process that sees unbounded distinct sessions does not grow
#: without limit; #1274 S4 replaces this with a byte budget and an idle TTL.
_EPOCH_CHAIN_KEYS = 2048

#: Most entries one chain keeps.  A history longer than this matches on the
#: stored prefix and re-checks the entries beyond it per entry — the same
#: work a miss does — so the chain never scales with the largest conversation.
_EPOCH_CHAIN_MAX = 4096


def _epoch_chain(entries: Sequence[Any]) -> tuple[int, ...]:
    """Return the per-entry key chain of one list.

    One :func:`_entry_signal` per entry: field access only, no serialization,
    except for the two cheap ones the envelope needs.

    Args:
        entries: The list about to be validated.

    Returns:
        The chain, cut to :data:`_EPOCH_CHAIN_MAX` entries.
    """
    return tuple(_entry_signal(entry) for entry in entries[:_EPOCH_CHAIN_MAX])


def epoch_prefix(
    session: str | None,
    field: str,
    tag: str,
    entries: Sequence[Any],
) -> int:
    """How many entries of *entries* the session's stored chain still covers.

    The stored chain is the sequence of per-entry signals a previous request
    in this session had verified.  Comparing the incoming list against it
    answers three cases at once:

    * ``len(entries)`` — the list is the chain, or a prefix of it: every
      entry was verified before, so no per-entry work is needed.
    * ``0 < n < len(entries)`` — the chain matched a prefix and the list has
      grown: only ``entries[n:]`` still needs checking.
    * ``0`` — this session and field have no chain, or the chain diverges.

    The divergence answer is what makes a reused identity safe.  A client
    that sends a different conversation under an id another conversation used
    matches no prefix, so a stale chain cannot skip verification of anything
    (#1274 S2).  A single whole-list hash cannot promise that: it can
    collide, and an identity reused with a different prefix is exactly the
    case that must miss.

    Args:
        session: The conversation the request belongs to, or ``None`` when
            the request declared none (all such requests share one chain).
        field: The request field the list came from (``"messages"``).
        tag: The IR type namespace (``"ir.message"``).
        entries: The list about to be validated.

    Returns:
        The length of the verified prefix, ``0`` when there is none.
    """
    key = (session, field, tag)
    stored = _epoch_cache.get(key)
    if stored is None:
        return 0
    chain = _epoch_chain(entries)
    matched = 0
    for incoming, verified in zip(chain, stored):
        if incoming != verified:
            break
        matched += 1
    _epoch_cache.move_to_end(key)
    return matched


def record_epoch(
    session: str | None,
    field: str,
    tag: str,
    entries: Sequence[Any],
) -> None:
    """Remember the key chain of a list that has just been verified.

    Called only after validation succeeded: a chain recorded for a list that
    failed verification would let the next identical request skip the check
    that rejected it.

    Args:
        session: The conversation the request belongs to, or ``None``.
        field: The request field the list came from (``"messages"``).
        tag: The IR type namespace (``"ir.message"``).
        entries: The list that passed validation.
    """
    key = (session, field, tag)
    _epoch_cache[key] = _epoch_chain(entries)
    _epoch_cache.move_to_end(key)
    while len(_epoch_cache) > _EPOCH_CHAIN_KEYS:
        _epoch_cache.popitem(last=False)


# Epoch cache: (session, field, tag) → the per-entry key chain of the prefix
# this session has verified.  Keying by session is the point (#1274 S2): the
# old ``(field, tag)`` key was process-global, so two conversations that took
# turns overwrote each other's chain and neither ever hit the fast path.
_epoch_cache: OrderedDict[tuple[str | None, str, str], tuple[int, ...]] = OrderedDict()

# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

tool_entry_cache = LRUCache(maxsize=512)
"""Per-entry tool conversion cache.

Keyed by ``(converter_tag:direction, single_tool_json)``.
Stores individual tool conversion results for the IR→provider leg; the
provider→IR leg is uncached since #1410, where a key costs more than the
conversion it skips.
At ~3KB per tool, 512 entries ≈ 1.5MB max.
"""

sanitize_cache = LRUCache(maxsize=512)
"""Per-schema sanitization cache.

Keyed by ``(schema_json, extra_strip_keys)``.
"""

ir_validation_cache = GenerationalSet()
"""Unified IR validation status cache (the **hub**).

Stores ``True`` for any IR entry (tool, message, etc.) that has passed
TypedDict validation.  Keyed by ``(type_tag, canonical_json)`` — the
tag prevents cross-type hash collisions while allowing cross-converter
sharing (IR is converter-agnostic).

This is the **hub** in the hub-and-spoke architecture:
- Spokes: ``tool_entry_cache`` (converter-specific conversion results)
- Hub: ``ir_validation_cache`` (converter-agnostic validation status)

A spoke hit implies a hub hit (entry was validated on first conversion).
A hub hit does NOT imply a spoke hit (different converter may not have
converted this entry yet).
"""


def clear_all_caches() -> None:
    """Clear all conversion caches.  Used in test fixtures."""
    tool_entry_cache.clear()
    sanitize_cache.clear()
    ir_validation_cache.clear()
    _epoch_cache.clear()


def cache_info() -> dict[str, dict[str, Any]]:
    """Return statistics for all caches (for diagnostics)."""
    return {
        "tool_entry": tool_entry_cache.info(),
        "sanitize": sanitize_cache.info(),
        "ir_validation": ir_validation_cache.info(),
    }


# ---------------------------------------------------------------------------
# Per-entry helper functions
# ---------------------------------------------------------------------------


def get_cached_tool_with_key(tag: str, tool: dict[str, Any]) -> tuple[int, Any]:
    """Look up a single tool conversion result and return its cache key.

    The key is what the caller hands back to :func:`put_cached_tool` on a
    miss, so a get+put pair computes it once instead of twice — the tool
    definition is the largest thing either of them serializes (#1420).

    Args:
        tag: Namespace (e.g. ``"anthropic:from_p"``).
        tool: Single tool definition dict.

    Returns:
        ``(key, cached)`` — *cached* is :data:`_SENTINEL` on a miss.
    """
    key = entry_cache_key(tag, tool)
    return key, tool_entry_cache.get(key)


def get_cached_tool(tag: str, tool: dict[str, Any]) -> Any:
    """Look up a single tool conversion result.

    Convenience form for callers with no matching ``put``; the conversion path
    uses :func:`get_cached_tool_with_key` so the key is computed once.

    Args:
        tag: Namespace (e.g. ``"anthropic:from_p"``).
        tool: Single tool definition dict.

    Returns:
        Cached conversion result, or :data:`_SENTINEL` on miss.
    """
    return get_cached_tool_with_key(tag, tool)[1]


def put_cached_tool(
    tag: str,
    tool: dict[str, Any],
    result: Any,
    *,
    key: int | None = None,
) -> None:
    """Cache a single tool conversion result.

    Args:
        tag: Namespace (e.g. ``"anthropic:from_p"``).
        tool: Single tool definition dict (hashed only when *key* is omitted).
        result: The conversion result to cache.
        key: The key :func:`get_cached_tool_with_key` already computed for
            *tool*.  Passing it makes the miss path serialize the tool once
            instead of twice; omitting it recomputes the key.
    """
    tool_entry_cache.put(key if key is not None else entry_cache_key(tag, tool), result)


def _ir_validation_key(tag: str, entry: Any) -> int:
    """Compute a validation cache key for an IR entry.

    The *tag* namespaces by IR type (e.g. ``"ir.tool"``, ``"ir.message"``)
    so different IR types with the same content never collide.  No
    converter tag — IR validation is converter-agnostic.
    """
    return hash(tag.encode() + b"\x00" + _content_hash_bytes(entry))


def is_ir_validated(tag: str, entry: Any) -> bool:
    """Check if an IR entry was previously validated.

    Uses a content-hash lookup in the ``ir_validation_cache`` LRU.
    The tag prevents cross-type collisions (e.g. ``"ir.tool"`` vs
    ``"ir.message"``).

    Args:
        tag: IR type tag (e.g. ``"ir.tool"``, ``"ir.message"``).
        entry: A single IR entry dict.

    Returns:
        True if this entry has passed validation before.
    """
    return ir_validation_cache.get(_ir_validation_key(tag, entry)) is not _SENTINEL


def mark_ir_validated(tag: str, entry: Any) -> None:
    """Record an IR entry as having passed validation.

    Args:
        tag: IR type tag (e.g. ``"ir.tool"``, ``"ir.message"``).
        entry: A single IR entry dict.
    """
    ir_validation_cache.put(_ir_validation_key(tag, entry), True)
