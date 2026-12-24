"""Verified-prefix conversion cache for Messages histories (#1274 S3, EXPERIMENT).

Prototype, not wired into the gateway.  A conversation re-sends its whole
history every turn; this module keeps what it has already converted and sends
only the new tail through the one-shot pipeline.

Design (the cheapest correct one measured, see
``benchmarks/conversion_cpu/S3_RESULTS.md``):

* A **cursor** per declared session id holds the content-key chain of the
  messages it converted and the converted (target) messages for them.  No
  derived or heuristic identity keys state; a request with no session converts
  in full.
* The key of a message is a digest of ``pickle.dumps(message, 5)``, about 4x
  cheaper than ``json.dumps`` per message.  Equal bytes decode to an equal
  value, so a hit is never a false hit; a different dict order or a moved
  ``cache_control`` is only a miss of that message.
* Everything that is not a message (tools, system, model, options) is folded
  into a context fingerprint.  A fingerprint change drops the cursor.
* A session pays for caching only once it proves stable.  The first request
  (or the first after a context change) is converted whole and leaves a key
  chain; the next request with the same context and a matching chain converts
  in two segments and stores the converted prefix; from then on a request is
  one tail conversion.  A session that never repeats costs the key chain only.
* The longest matching key prefix is taken; any mismatch ends it, so a
  compaction or an edit of an old message costs a full miss for that turn.
* Segments are cut only at a **closed boundary**: after a user message, before
  an assistant message, with no tool call still unanswered and no tool result
  whose call lies outside the segment.  Such a cut cannot change how tool
  pairing, batch ids or message merging behave, so segment outputs concatenate
  to the uncached output (checked byte for byte).
* A target that writes resolved ``provider_metadata`` (Chat Completions does:
  ``extra_content.google.thought_signature``) makes the output depend on a
  store the request does not carry.  The caller passes a ``resolver`` that maps
  tool-call ids to a comparable signature; the cursor keeps the signature each
  call had when it was converted and reuses a prefix only up to the first call
  whose signature changed (an entry added, replaced or expired).
* The store is bounded in bytes and by an idle TTL (the minimal S4).

Converted messages are shared by reference between the cursor and the response
bodies: callers must not mutate them (the contract the tool cache has).  The
leading system message is the one the gateway edits, so each response gets a
copy of it.
Warnings the prefix produced are not replayed (the prototype runs with
``log_warnings=False``); a production version has to store and replay them.
"""

from __future__ import annotations

import hashlib
import pickle
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

#: Messages at the end of a history never enter the cursor: the client moves
#: ``cache_control`` across the last two user messages every turn, so they
#: would not match on the next request anyway.
GUARD = 4
#: A history shorter than this is converted whole: measured break-even is between
#: 80 and 160 messages (S3_RESULTS.md); below it the second pipeline run and the
#: key chain cost more than the reuse saves.
MIN_HISTORY = 128
#: Budget of the store, in estimated bytes of message data.
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_TTL_S = 1800.0

_pickle = pickle.dumps
_blake = hashlib.blake2b


def message_key(message: Any) -> bytes:
    """Content key of one message (16 bytes)."""
    return _blake(_pickle(message, 5), digest_size=16).digest()


@dataclass
class _Cursor:
    fp: bytes
    keys: list[bytes]
    #: Converted messages of the covered prefix, or ``None`` while the cursor
    #: is only a key chain (the session has not been seen twice yet).
    out: list[Any] | None
    #: ``(input_end, output_end, calls_end)`` of every closed boundary stored,
    #: ascending; ``calls_end`` counts the tool calls inside the prefix.
    ends: list[tuple[int, int, int]]
    #: Tool-call ids of the covered prefix, and the resolver signature of each
    #: at conversion time (empty when no resolver is used).
    call_ids: list[str]
    call_sigs: list[Any]
    size: int
    touched: float = field(default_factory=time.monotonic)


class PrefixCache:
    """Bounded, TTL-evicting store of per-session cursors."""

    def __init__(
        self, max_bytes: int = DEFAULT_MAX_BYTES, ttl_s: float = DEFAULT_TTL_S
    ) -> None:
        self.max_bytes = max_bytes
        self.ttl_s = ttl_s
        self._cursors: OrderedDict[str, _Cursor] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.stats = {"hit": 0, "miss": 0, "skip": 0, "evict": 0, "msgs_reused": 0}

    def clear(self) -> None:
        with self._lock:
            self._cursors.clear()
            self._bytes = 0

    @property
    def bytes_used(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._cursors)

    def get(self, session: str) -> _Cursor | None:
        with self._lock:
            cur = self._cursors.get(session)
            if cur is None:
                return None
            if time.monotonic() - cur.touched > self.ttl_s:
                self._drop(session)
                self.stats["evict"] += 1
                return None
            cur.touched = time.monotonic()
            self._cursors.move_to_end(session)
            return cur

    def put(self, session: str, cur: _Cursor) -> None:
        with self._lock:
            if session in self._cursors:
                self._drop(session)
            self._cursors[session] = cur
            self._bytes += cur.size
            while self._bytes > self.max_bytes and len(self._cursors) > 1:
                self._drop(next(iter(self._cursors)))
                self.stats["evict"] += 1

    def _drop(self, session: str) -> None:
        cur = self._cursors.pop(session, None)
        if cur is not None:
            self._bytes -= cur.size


_DEFAULT = PrefixCache()


def default_cache() -> PrefixCache:
    return _DEFAULT


def _blocks_of(m: dict[str, Any]) -> list[Any] | None:
    """The content blocks of *m* (``[]`` for a string), ``None`` if malformed."""
    content = m.get("content")
    if isinstance(content, str):
        return []
    return content if isinstance(content, list) else None


def _scan_blocks(
    blocks: list[Any],
    role: Any,
    declared: set[str],
    pending: set[str],
    ids: list[str],
) -> bool:
    """Track tool calls through *blocks*; ``False`` when the shape is unsafe."""
    for b in blocks:
        if not isinstance(b, dict):
            return False
        t = b.get("type")
        if role == "assistant" and t == "tool_use":
            tid = b.get("id")
            if not isinstance(tid, str) or tid in declared:
                return False
            declared.add(tid)
            pending.add(tid)
            ids.append(tid)
        elif t == "tool_result":
            tid = b.get("tool_use_id")
            if role != "user" or tid not in declared:
                return False
            pending.discard(tid)
        elif t in ("server_tool_use", "web_search_tool_result", "mcp_tool_use"):
            return False
    return True


def closed_ends(
    messages: list[Any], start: int, stop: int
) -> tuple[list[int], list[str], list[int]] | None:
    """Closed boundaries ``b`` in ``(start, stop]`` of ``messages[start:stop]``.

    ``b`` is closed when ``messages[b-1]`` is a user message, ``messages[b]``
    is an assistant message, no tool call of the segment is unanswered at ``b``
    and every tool result so far answers a call declared inside the segment.
    Returns ``(ends, call_ids, calls_at_end)``: the boundaries, every tool-call
    id declared in the segment in order, and how many of those ids lie before
    each boundary.  ``None`` when the segment cannot be cut safely at all: a
    message that is not a plain dict, a leading system message, a result with no call in
    the segment, or a block shape this prototype does not model.
    """
    pending: set[str] = set()
    declared: set[str] = set()
    ids: list[str] = []
    ends: list[int] = []
    at_end: list[int] = []
    for i in range(start, stop):
        m = messages[i]
        if not isinstance(m, dict):
            return None
        role = m.get("role")
        # A system message after the first message is converted where it
        # stands (rewritten in place, never moved); one that leads the list
        # would join the system instruction, a global effect.
        if role not in ("user", "assistant") and not (role == "system" and i > 0):
            return None
        blocks = _blocks_of(m)
        if blocks is None or not _scan_blocks(blocks, role, declared, pending, ids):
            return None
        if role == "user" and not pending and i + 1 < len(messages):
            nxt = messages[i + 1]
            if isinstance(nxt, dict) and nxt.get("role") == "assistant":
                ends.append(i + 1)
                at_end.append(len(ids))
    return ends, ids, at_end


def context_fingerprint(body: dict[str, Any], extra: bytes = b"") -> bytes:
    """Digest of everything that is not ``messages`` plus the caller's options."""
    rest = {k: v for k, v in body.items() if k != "messages"}
    return _blake(_pickle((rest, extra), 5), digest_size=16).digest()


Pipe = Callable[[dict[str, Any]], dict[str, Any]]


def _chain_match(stored: list[bytes], keys: list[bytes]) -> int:
    """Length of the common prefix of two key chains."""
    n = 0
    for a, b in zip(stored, keys):
        if a != b:
            break
        n += 1
    return n


def _usable_prefix(
    cur: _Cursor,
    keys: list[bytes],
    resolver: Callable[[list[str]], list[Any]] | None,
) -> tuple[int, int, int]:
    """``(input_end, output_end, calls_end)`` of the reusable stored boundary.

    The longest matching key prefix, snapped down to a stored closed boundary
    whose tool calls still resolve as they did when they were converted.
    """
    matched = _chain_match(cur.keys, keys)
    ok_calls = len(cur.call_ids)
    if resolver is not None and cur.call_ids:
        now = resolver(cur.call_ids)
        for j, (a, b) in enumerate(zip(cur.call_sigs, now)):
            if a != b:
                ok_calls = j
                break
    use = (0, 0, 0)
    for end in cur.ends:
        if end[0] > matched or end[2] > ok_calls:
            break
        use = end
    return use


def _needs_plain_run(
    cache: PrefixCache,
    session: str,
    fp: bytes,
    keys: list[bytes],
    cur: _Cursor | None,
) -> bool:
    """True when this request is converted whole (no seeded cursor to use).

    A session that has not repeated its context and chain gets a key chain
    stored and nothing else; the next request seeds the converted prefix.
    """
    if cur is not None and cur.out is not None:
        return False
    if cur is None or _chain_match(cur.keys, keys) < MIN_HISTORY:
        cache.put(
            session,
            _Cursor(
                fp=fp,
                keys=keys,
                out=None,
                ends=[],
                call_ids=[],
                call_sigs=[],
                size=16 * len(keys),
            ),
        )
        cache.stats["miss"] += 1
        return True
    return False


def _kept_state(
    cur: _Cursor | None, use_in: int, use_calls: int
) -> tuple[list[tuple[int, int, int]], list[str], list[Any]]:
    """The part of *cur*'s ledger that lies inside the reused prefix."""
    if cur is None or not use_in:
        return (
            [e for e in (cur.ends if cur is not None else []) if e[0] <= use_in],
            [],
            [],
        )
    return (
        [e for e in cur.ends if e[0] <= use_in],
        list(cur.call_ids[:use_calls]),
        list(cur.call_sigs[:use_calls]),
    )


def _own_system(seg_body: dict[str, Any], out_msgs: list[Any]) -> dict[str, Any]:
    """The response body, with its own copy of the leading system message.

    The gateway edits that message in place (system flattening), so the
    response must not share it with the cursor.
    """
    first = out_msgs[0] if out_msgs else None
    if isinstance(first, dict) and first.get("role") == "system":
        out_msgs[0] = dict(first)
    result = dict(seg_body)
    result["messages"] = out_msgs
    return result


def convert_messages_request(
    body: dict[str, Any],
    session: str | None,
    run: Pipe,
    *,
    extra: bytes = b"",
    cache: PrefixCache | None = None,
    info: dict[str, Any] | None = None,
    resolver: Callable[[list[str]], list[Any]] | None = None,
) -> dict[str, Any]:
    """Convert *body* with *run*, reusing the session's verified prefix.

    Args:
        body: A Messages request body (``messages`` is a list).
        session: The client-declared session id, or ``None`` (no cache).
        run: Converts one body to the target body (one fresh pipeline per
            call: ``read_request`` then ``write_request``).
        extra: Bytes folded into the context fingerprint (pipeline options).
        cache: The store (default: the process-wide one).
        info: When given, filled with ``hit``, ``reused`` and ``segments``.
        resolver: Maps tool-call ids to the signature of whatever the
            conversion resolves for them (the provider-metadata entry); ``None``
            when the target ignores it.

    Returns:
        The target body, equal to ``run(body)`` for a target that writes the
        system instruction as the first message (Chat Completions); a target
        with a top-level system field is not supported by this prototype.
    """
    cache = cache if cache is not None else _DEFAULT
    msgs = body.get("messages")
    info = info if info is not None else {}
    info.update(hit=False, reused=0, segments=1)
    if session is None or not isinstance(msgs, list) or len(msgs) < MIN_HISTORY:
        cache.stats["skip"] += 1
        return run(body)

    fp = context_fingerprint(body, extra)
    keys = [message_key(m) for m in msgs]
    cur = cache.get(session)
    if cur is not None and cur.fp != fp:
        cur = None
    if _needs_plain_run(cache, session, fp, keys, cur):
        return run(body)
    # A cursor without converted output is only a seed: convert in two segments.
    seeded = cur is not None and cur.out is not None
    use_in = use_out = use_calls = 0
    if cur is not None and seeded:
        use_in, use_out, use_calls = _usable_prefix(cur, keys, resolver)
    prefix_out = (cur.out or [])[:use_out] if cur is not None and use_in else []

    # Cut the new tail at its last closed boundary that leaves GUARD messages.
    stop = len(msgs) - GUARD
    scanned = closed_ends(msgs, use_in, stop) if stop > use_in else ([], [], [])
    if scanned is None:
        cache.stats["skip"] += 1
        return run(body)
    cut_ends, new_ids, calls_at = scanned
    cut = cut_ends[-1] if cut_ends else 0
    if cut - use_in < 2:
        cut = 0

    kept_ends, kept_ids, kept_sigs = _kept_state(cur, use_in, use_calls)
    # A target that writes the system instruction as a leading message (Chat
    # Completions) writes it once, with the segment that holds message 0; the
    # other segments run without it.
    nosys = {k: v for k, v in body.items() if k not in ("system", "messages")}

    def seg_body(lo: int, hi: int | None) -> dict[str, Any]:
        part = msgs[lo:hi]
        return {**body, "messages": part} if lo == 0 else {**nosys, "messages": part}

    if cut:
        seg1 = run(seg_body(use_in, cut))["messages"]
        seg2_body = run(seg_body(cut, None))
        out_msgs = prefix_out + seg1 + seg2_body["messages"]
        new_out = prefix_out + seg1
        n_new = calls_at[len(cut_ends) - 1]
        kept_ends.append((cut, len(new_out), use_calls + n_new))
        kept_ids += new_ids[:n_new]
        if resolver is not None:
            kept_sigs += resolver(new_ids[:n_new])
        cover = cut
        segments = 2
    else:
        seg2_body = run(seg_body(use_in, None))
        out_msgs = prefix_out + seg2_body["messages"]
        new_out = prefix_out
        cover = use_in
        segments = 1
    result = _own_system(seg2_body, out_msgs)
    if cover:
        cache.put(
            session,
            _Cursor(
                fp=fp,
                keys=keys[:cover],
                out=new_out,
                ends=kept_ends,
                call_ids=kept_ids,
                call_sigs=kept_sigs,
                size=_approx_size(msgs, cover),
            ),
        )
    cache.stats["hit" if use_in else "miss"] += 1
    cache.stats["msgs_reused"] += use_in
    info.update(hit=use_in > 0, reused=use_in, segments=segments)
    return result


def _block_size(b: Any) -> int:
    """Rough bytes of one content block: fixed part plus string payload."""
    if not isinstance(b, dict):
        return 64
    total = 64
    for v in b.values():
        if isinstance(v, str):
            total += len(v)
        elif isinstance(v, list):
            total += sum(
                len(x["text"])
                for x in v
                if isinstance(x, dict) and isinstance(x.get("text"), str)
            )
    return total


def _approx_size(msgs: list[Any], cover: int) -> int:
    """Rough bytes held for ``msgs[:cover]``: string payload plus fixed parts.

    The converted output is about the size of the input; counting strings only
    avoids a second pass over the data.
    """
    total = 16 * cover
    for m in msgs[:cover]:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str):
            total += len(content)
        else:
            total += sum(_block_size(b) for b in content or ())
    return total
