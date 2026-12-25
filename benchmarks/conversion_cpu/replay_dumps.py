"""Replay recorded request bodies through the real in-process conversion.

This file holds NO data.  It reads a JSONL path given on the command line:
one record per line with ``ts``, ``src``, ``tgt``, ``sess`` and ``blob`` (the
base64 of the zlib-compressed JSON body, as ``dump_bodies.data`` stores it).
The bodies are private: this tool prints and writes aggregates only
(counts, sizes, timings, output digests), never a body, id or text.
Miss diagnostics record reason labels, changed field names and counts.  The
``metadata_change`` label concerns top-level request metadata; this in-process
harness has no provider-metadata resolver, so resolver-backed gateway misses
need separate instrumentation.

Modes
-----
``--profile``  aggregate shape of the sample (per pair).
``--run``      one fresh process, one variant, one repetition; writes one
               JSON line per request (pair, sizes, CPU split, output digest).
``--driver``   matched repetitions: for each rep the variants run in an
               order that alternates, each as a fresh pinned process.
``--summarize`` median [min-max] over reps per stratum and per pair, plus the
               output-equivalence checks between variants.

Variants
--------
``master``  the C ``_json`` (the production path since 0.14.4).
``pyjson``  ``_json`` hidden before ``json`` imports: pure-Python scanner and
            encoder, the 0.14.3 Nuitka binary.
``s3``      the #1274 S3 prefix cache for messages -> chat_completions
            (sessions replayed in recorded ``ts`` order, so reuse is real);
            other pairs convert plainly.

The call path matches ``bench_inprocess.py``: ``json.loads``, ``read_request``,
``write_request``, ``json.dumps``, with ``ConversionPipeline(src, tgt,
upstream_model="m", session_key=<sess>, log_warnings=False)``.  Shim
capabilities, MCP and tool-search are not modelled.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import os
import statistics
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from typing import Any

VARIANTS = ("master", "pyjson", "s3")
MIN_HISTORY_BUCKETS = ((0, 128, "<128"), (128, 400, "128-399"), (400, 10**9, ">=400"))
HERE = os.path.dirname(os.path.abspath(__file__))


def _variant_from_argv() -> str | None:
    if "--variant" in sys.argv:
        return sys.argv[sys.argv.index("--variant") + 1]
    return None


if _variant_from_argv() == "pyjson":
    for _m in [m for m in sys.modules if m == "json" or m.startswith("json.")]:
        del sys.modules[_m]
    sys.modules["_json"] = None  # type: ignore[assignment]

import json  # noqa: E402


def rss_mb() -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return 0.0


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def quart(xs: list[float]) -> list[float]:
    return [round(pct(xs, p), 1) for p in (0, 25, 50, 75, 95, 100)] if xs else []


def target_format(tgt: str | None) -> str | None:
    """The converter format behind a recorded target (``vendor--format`` shims)."""
    if not tgt:
        return None
    fmt = tgt.split("--")[-1]
    return "messages" if fmt == "anthropic" else fmt


def valid_ends(msgs: list[Any]) -> list[int]:
    """Lengths ``m`` at which ``msgs[:m]`` is a request a client could send.

    The last message is a user message and every tool call so far has its
    result.
    """
    pending: set[str] = set()
    ends: list[int] = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            return []
        content = m.get("content")
        for blk in content if isinstance(content, list) else ():
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "tool_use" and isinstance(blk.get("id"), str):
                pending.add(blk["id"])
            elif blk.get("type") == "tool_result":
                pending.discard(blk.get("tool_use_id"))
        if m.get("role") == "user" and not pending:
            ends.append(i + 1)
    return ends


def expand_turns(recs: list[dict[str, Any]], turns: int) -> list[dict[str, Any]]:
    """Consecutive turns of the recorded long conversations (DERIVED data).

    The sample holds one failed turn per session, so reuse between recorded
    bodies is rare.  For every messages -> chat_completions body of 128 or more
    messages this returns its last ``turns + 1`` valid prefixes in ascending
    order: the shape a live session sends (the same history, a little longer
    each time).  Messages are the recorded ones, never edited.
    """
    out: list[dict[str, Any]] = []
    for r in recs:
        if r["src"] != "messages" or r["fmt"] != "chat_completions" or not r["sess"]:
            continue
        body = json.loads(r["raw"])
        msgs = body.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 128 + 2 * turns:
            continue
        ends = valid_ends(msgs)[-(turns + 1) :]
        for j, m in enumerate(ends):
            sub = dict(r)
            sub["raw"] = json.dumps({**body, "messages": msgs[:m]}).encode()
            sub["idx"] = r["idx"] * 1000 + j
            sub["ts"] = f"{r['ts']}#{j:03d}"
            out.append(sub)
    out.sort(key=lambda x: (x["sess"], x["ts"]))
    return out


def _changed_context_fields(
    previous: dict[str, Any] | None, current: dict[str, Any]
) -> tuple[str, ...]:
    """Names of non-message fields that differ between two recorded bodies."""
    if previous is None:
        return ()
    return tuple(
        sorted(
            k
            for k in set(previous) | set(current)
            if k != "messages" and previous.get(k) != current.get(k)
        )
    )


def _history_rewrite(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
    covered: int,
) -> str | None:
    """Describe a rewrite inside the cursor's covered history, without content."""
    if previous is None or covered <= 0:
        return None
    before = previous.get("messages")
    after = current.get("messages")
    if not isinstance(before, list) or not isinstance(after, list):
        return None
    # Only the stored keys participate in reuse.  Changes in the uncached tail
    # are normal growth and must not be called a history rewrite.
    stop = min(covered, len(before), len(after))
    first = next(
        (i for i in range(stop) if before[i] != after[i]),
        None,
    )
    if first is None:
        if len(after) < covered:
            return f"covered history truncated to {len(after)} messages"
        return None
    if first == 0:
        return f"history reset at message 0 ({covered} covered messages)"
    return f"history changed at message {first} within {covered} covered messages"


def _has_compaction_edit(body: dict[str, Any]) -> bool:
    """Whether the current request explicitly declares a compaction edit."""
    management = body.get("context_management")
    if not isinstance(management, dict):
        return False
    edits = management.get("edits")
    return isinstance(edits, list) and any(
        isinstance(edit, dict) and str(edit.get("type", "")).startswith("compact_")
        for edit in edits
    )


def classify_miss(
    *,
    cursor_present: bool,
    cursor_seeded: bool,
    context_changed: bool,
    cursor_body: dict[str, Any] | None,
    body: dict[str, Any],
    matched: int,
    reusable: int,
    covered: int,
    evicted: bool = False,
) -> tuple[str, str]:
    """Classify a miss from the cursor state and the recorded request transition.

    The returned detail contains counts and field names only.  In particular, a
    shortened or edited history is called ``history_rewrite`` unless the current
    body explicitly declares compaction; the harness does not guess that every
    reset is compaction.  ``matched`` and ``reusable`` are message counts from
    the same cursor inspection that preceded the cached conversion.
    """
    # A fingerprint belongs to the request that created the cursor.  The
    # immediately previous request may already have missed and installed a new
    # cursor, so comparing only with it can attribute the wrong field change.
    fields = _changed_context_fields(cursor_body, body)
    field_detail = (
        ", ".join(fields) if fields else "no fields changed since cursor creation"
    )
    if not cursor_present:
        if evicted:
            return "other", "cursor was evicted or expired before this request"
        return "warm_up", "first cached request for this declared session"
    if context_changed and "tools" in fields:
        return "tool_change", f"tool definition changed; context fields: {field_detail}"
    if context_changed and "metadata" in fields:
        return (
            "metadata_change",
            f"request metadata changed; context fields: {field_detail}",
        )
    if context_changed:
        if "context_management" in fields and _has_compaction_edit(body):
            return "compaction", "current request declares a compaction edit"
        return "context_change", f"context fingerprint changed; {field_detail}"
    rewrite = _history_rewrite(cursor_body, body, covered)
    if rewrite is not None:
        return "history_rewrite", rewrite
    if not cursor_seeded:
        return (
            "seed",
            f"key chain only; matched {matched} messages, no converted prefix yet",
        )
    return (
        "other",
        f"no reusable prefix (matched {matched}, reusable {reusable}); {field_detail}",
    )


def load(path: str, replayable: bool = False, expand: int = 0) -> list[dict[str, Any]]:
    """Records sorted by ``ts`` with the decoded raw body bytes in ``raw``.

    With *replayable*, drop what the gateway would not convert: an unknown
    target (the request failed before routing) and a same-format pair (the
    gateway forwards it without ``read_request``/``write_request``).
    """
    recs = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            r = json.loads(line)
            r["raw"] = zlib.decompress(base64.b64decode(r.pop("blob")))
            r["idx"] = i
            r["fmt"] = target_format(r["tgt"])
            if replayable and (r["fmt"] is None or r["fmt"] == r["src"]):
                continue
            recs.append(r)
    recs.sort(key=lambda r: (r["ts"], r["idx"]))
    return expand_turns(recs, expand) if expand else recs


def pair_of(r: dict[str, Any]) -> str:
    return f"{r['src']}->{r['tgt']}"


def msg_list(body: Any) -> list[Any]:
    if isinstance(body, dict):
        for k in ("messages", "contents", "input"):
            if isinstance(body.get(k), list):
                return body[k]
    return []


# ---------------------------------------------------------------- profile


def profile(recs: list[dict[str, Any]]) -> None:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by[pair_of(r)].append(r)
    sizes = [len(r["raw"]) for r in recs]
    print(f"records {len(recs)} sessions {len({r['sess'] for r in recs})}")
    print(
        f"body bytes min/p25/p50/p75/p95/max {quart(sizes)}  total MB {sum(sizes) / 1e6:.1f}"
    )
    for pair, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        sz, nm, nt, types, res_sz, imgs = [], [], [], Counter(), [], 0
        sess = Counter(r["sess"] for r in rs)
        for r in rs:
            sz.append(len(r["raw"]))
            b = json.loads(r["raw"])
            ml = msg_list(b)
            nm.append(len(ml))
            tl = b.get("tools") if isinstance(b, dict) else None
            nt.append(len(tl) if isinstance(tl, list) else 0)
            for m in ml:
                c = m.get("content", m.get("parts")) if isinstance(m, dict) else None
                if isinstance(c, str):
                    types["text(str)"] += 1
                    continue
                for blk in c or ():
                    if not isinstance(blk, dict):
                        continue
                    t = blk.get("type") or next(iter(blk), "?")
                    types[str(t)] += 1
                    if "image" in str(t) or "inlineData" in blk or "inline_data" in blk:
                        imgs += 1
                    if t == "tool_result":
                        res_sz.append(len(json.dumps(blk.get("content"))))
        print(
            f"\n[{pair}] n={len(rs)} sessions={len(sess)} (max/session {max(sess.values())})"
        )
        print(f"  body bytes min/p25/p50/p75/p95/max {quart(sz)}")
        print(f"  messages    min/p25/p50/p75/p95/max {quart([float(x) for x in nm])}")
        print(f"  tools       min/p25/p50/p75/p95/max {quart([float(x) for x in nt])}")
        print(f"  blocks {dict(types.most_common(10))} images={imgs}")
        if res_sz:
            print(
                f"  tool_result bytes min/p25/p50/p75/p95/max {quart([float(x) for x in res_sz])}"
            )


# -------------------------------------------------------------------- run


def _miss_diagnostics(
    prefix_cache: Any,
    cache: Any,
    session: str | None,
    body: dict[str, Any],
    extra: bytes,
    cursor_raw: dict[str, bytes],
    error: str | None,
    outcome: str | None,
) -> dict[str, Any]:
    """Inspect one miss after timing; return aggregate labels and counts only."""
    observation = cache.before.get(session)
    cur = observation["cursor"] if observation else None
    messages = body.get("messages", [])
    keys = [prefix_cache.message_key(m) for m in messages]
    fp = prefix_cache.context_fingerprint(body, extra)
    matched = prefix_cache._chain_match(cur.keys, keys) if cur is not None else 0
    reusable = (
        prefix_cache._usable_prefix(cur, keys, None)[0]
        if cur is not None and cur.out is not None
        else 0
    )
    cursor_body = json.loads(cursor_raw[session]) if session in cursor_raw else None
    if error is not None:
        reason, detail = "other", f"conversion error: {error}"
    elif session is None:
        reason, detail = "other", "no declared session id"
    elif outcome is not None:
        reason, detail = "other", f"cache declined the request: {outcome}"
    elif len(messages) < prefix_cache.MIN_HISTORY:
        reason, detail = "other", "history is below the cache threshold"
    else:
        reason, detail = classify_miss(
            cursor_present=cur is not None,
            cursor_seeded=cur is not None and cur.out is not None,
            context_changed=cur is not None and cur.fp != fp,
            cursor_body=cursor_body,
            body=body,
            matched=matched,
            reusable=reusable,
            covered=len(cur.keys) if cur is not None else 0,
            evicted=bool(observation and observation["evicted"]),
        )
    return {
        "miss_reason": reason,
        "miss_detail": detail,
        "miss_context_fields": list(_changed_context_fields(cursor_body, body)),
        "miss_matched": matched,
        "miss_reusable": reusable,
    }


def _cache_observer(prefix_cache: Any) -> type[Any]:
    """Build the diagnostic store after the variant-specific imports."""

    class _ObservedCache(prefix_cache.PrefixCache):
        """Retain the exact cursor returned by each get, without another get."""

        def __init__(self) -> None:
            super().__init__()
            self.before: dict[str, dict[str, Any]] = {}
            self.installed: set[str] = set()
            self.seen: set[str] = set()

        def get(self, session: str) -> Any:
            evictions = self.stats["evict"]
            cur = super().get(session)
            self.before[session] = {
                "cursor": cur,
                "evicted": self.stats["evict"] > evictions
                or (cur is None and session in self.seen),
            }
            self.seen.add(session)
            return cur

        def put(self, session: str, cur: Any) -> None:
            super().put(session, cur)
            if self._cursors.get(session) is cur:
                self.installed.add(session)

    return _ObservedCache


def _counter_delta(before: dict[str, int], after: dict[str, int]) -> str | None:
    """The cache exit counter advanced by one request, if any."""
    return next(
        (name for name in ("skip", "refused") if after[name] > before[name]),
        None,
    )


def run_variant(recs: list[dict[str, Any]], variant: str, out_path: str) -> None:
    from llm_rosetta import ConversionPipeline
    from llm_rosetta.pipeline import prefix_cache

    cache = (
        _cache_observer(prefix_cache)()
        if variant == "s3"
        else prefix_cache.PrefixCache()
    )
    rows = []
    cursor_raw: dict[str, bytes] = {}
    session_turns: Counter = Counter()
    session_numbers: dict[str, int] = {}
    base_rss = rss_mb()
    for request_ordinal, r in enumerate(recs):
        src, tgt, sess = r["src"], r["fmt"], r["sess"]
        raw = r["raw"]
        use_s3 = variant == "s3" and src == "messages" and tgt == "chat_completions"
        pair = f"{src}->{tgt}"
        info: dict[str, Any] = {}
        err = None
        digest = ""
        body: dict[str, Any] = {}
        loads = read = write = dumps = 0.0
        replay_turn = session_turns[sess]
        counters_before = dict(cache.stats)
        if use_s3:
            session_turns[sess] += 1
            if sess not in session_numbers:
                session_numbers[sess] = len(session_numbers) + 1
        gc.disable()
        t0 = time.process_time()
        try:
            body = json.loads(raw)
            t1 = time.process_time()
            loads = t1 - t0
            tm = [0.0, 0.0]  # read_request, write_request seconds

            def _run(b: dict[str, Any], _s: str = sess) -> dict[str, Any]:
                pp = ConversionPipeline(
                    src, tgt, upstream_model="m", session_key=_s, log_warnings=False
                )
                a = time.process_time()
                ir = pp.read_request(b)
                m = time.process_time()
                o = pp.write_request(ir)
                tm[0] += m - a
                tm[1] += time.process_time() - m
                return o

            t_conv = time.process_time()
            if use_s3:
                out = prefix_cache.convert_messages_request(
                    body, sess, _run, extra=tgt.encode(), cache=cache, info=info
                )
            else:
                out = _run(body)
            conv_total = time.process_time() - t_conv
            read, write = tm
            t3 = time.process_time()
            enc = json.dumps(out)
            dumps = time.process_time() - t3
            digest = hashlib.sha256(enc.encode()).hexdigest()[:16]
        except Exception as exc:  # noqa: BLE001 - class name only, never the text
            err = type(exc).__name__
            digest = "ERR:" + err
            conv_total = 0.0
        t_end = time.process_time()
        gc.enable()
        gc.collect()
        ml = msg_list(body) if err is None else []
        row = {
            "idx": r["idx"],
            "request_ordinal": request_ordinal,
            "pair": pair,
            "sess": (r["sess"] or "-")[:6],
            "bytes": len(raw),
            "n_msgs": len(ml),
            "cpu_ms": (t_end - t0) * 1e3,
            "loads_ms": loads * 1e3,
            "conv_ms": conv_total * 1e3,
            "read_ms": read * 1e3,
            "write_ms": write * 1e3,
            "dumps_ms": dumps * 1e3,
            "digest": digest,
            "err": err,
            "s3_eligible": use_s3,
            "hit": bool(info.get("hit")),
            "reused": info.get("reused", 0),
            "segments": info.get("segments", 0),
        }
        declined = _counter_delta(counters_before, cache.stats)
        if use_s3:
            if sess is not None:
                row["replay_turn"] = replay_turn
                row["session_ordinal"] = session_numbers[sess]
            if not info.get("hit"):
                # Deliberately after t_end: diagnostics do not inflate timings.
                row.update(
                    _miss_diagnostics(
                        prefix_cache,
                        cache,
                        sess,
                        body,
                        tgt.encode(),
                        cursor_raw,
                        err,
                        declined,
                    )
                )
            # Only now may the body installed by this request replace the
            # cursor-creation body used above for the current miss attribution.
            if sess is not None and sess in cache.installed:
                cursor_raw[sess] = raw
                cache.installed.remove(sess)
        rows.append(row)
    meta = {
        "variant": variant,
        "rss_base_mb": round(base_rss),
        "rss_end_mb": round(rss_mb()),
        "cache_bytes": cache.bytes_used,
        "cache_sessions": len(cache),
        "cache_stats": dict(cache.stats),
    }
    with open(out_path, "w") as fh:
        fh.write(json.dumps({"meta": meta}) + "\n")
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    os.chmod(out_path, 0o600)


# ----------------------------------------------------------------- driver


def driver(args: argparse.Namespace) -> None:
    os.makedirs(args.outdir, mode=0o700, exist_ok=True)
    for rep in range(args.reps):
        order = list(args.variants)
        if rep % 2:
            order.reverse()
        for v in order:
            out = os.path.join(args.outdir, f"{v}_r{rep}.jsonl")
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                args.path,
                "--run",
                "--variant",
                v,
                "--out",
                out,
                "--expand",
                str(args.expand),
            ]
            if args.core is not None:
                cmd = ["taskset", "-c", str(args.core)] + cmd
            subprocess.run(cmd, check=True)
            print(f"rep {rep} {v} done", flush=True)


# -------------------------------------------------------------- summarize


def read_runs(
    outdir: str, variants: tuple[str, ...]
) -> dict[str, list[tuple[dict, list[dict]]]]:
    runs: dict[str, list[tuple[dict, list[dict]]]] = {v: [] for v in variants}
    for v in variants:
        rep = 0
        while os.path.exists(p := os.path.join(outdir, f"{v}_r{rep}.jsonl")):
            with open(p) as fh:
                lines = [json.loads(x) for x in fh]
            runs[v].append((lines[0]["meta"], lines[1:]))
            rep += 1
    return runs


def mmm(xs: list[float], nd: int = 1) -> str:
    if not xs:
        return "-"
    return f"{statistics.median(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"


def _groups(base_rows: list[dict], q: list[int]) -> dict[str, Any]:
    def stratum(r: dict) -> str:
        b = r["bytes"]
        return "Q1" if b < q[0] else "Q2" if b < q[1] else "Q3" if b < q[2] else "Q4"

    def msgbucket(r: dict) -> str:
        return next(n for lo, hi, n in MIN_HISTORY_BUCKETS if lo <= r["n_msgs"] < hi)

    groups: dict[str, Any] = {"all": lambda r: True}
    for s in ("Q1", "Q2", "Q3", "Q4"):
        groups[f"size {s}"] = lambda r, s=s: stratum(r) == s
    for pair in sorted({r["pair"] for r in base_rows}):
        groups[f"pair {pair}"] = lambda r, pair=pair: r["pair"] == pair
    for _, _, name in MIN_HISTORY_BUCKETS:
        groups[f"messages->chat_completions, msgs {name}"] = lambda r, name=name: (
            r["pair"] == "messages->chat_completions" and msgbucket(r) == name
        )
    return groups


def _table(
    runs: dict, variants: tuple[str, ...], base_rows: list[dict], q: list[int]
) -> None:
    print(
        "| group | n | variant | CPU ms/req mean | p50 | p95 | net vs master (mean) | RSS end MB |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for gname, pred in _groups(base_rows, q).items():
        selset = {r["idx"] for r in base_rows if pred(r)}
        if not selset:
            continue
        master_mean = None
        for v in variants:
            means, p50s, p95s = [], [], []
            for _, rows in runs[v]:
                cpu = [r["cpu_ms"] for r in rows if r["idx"] in selset]
                means.append(statistics.mean(cpu))
                p50s.append(pct(cpu, 50))
                p95s.append(pct(cpu, 95))
            med = statistics.median(means)
            master_mean = med if v == "master" else master_mean
            net = (
                f"{(med / master_mean - 1) * 100:+.1f}%"
                if master_mean and v != "master"
                else ""
            )
            rss = (
                mmm([m["rss_end_mb"] for m, _ in runs[v]], 0) if gname == "all" else ""
            )
            print(
                f"| {gname} | {len(selset)} | {v} | {mmm(means, 2)} | {mmm(p50s, 2)} "
                f"| {mmm(p95s, 2)} | {net} | {rss} |"
            )


def _equivalence(runs: dict, variants: tuple[str, ...]) -> None:
    print("\nOutput equivalence (per request digest vs master rep0):")
    ref = {r["idx"]: r["digest"] for r in runs["master"][0][1]}
    for v in variants:
        diffs: Counter = Counter()
        for _, rows in runs[v]:
            for r in rows:
                if r["digest"] != ref[r["idx"]]:
                    diffs[r["pair"]] += 1
        total = len(ref) * len(runs[v])
        print(
            f"  {v}: differing cells {sum(diffs.values())} of {total}; by pair {dict(diffs)}"
        )
    errs = Counter(r["err"] for r in runs["master"][0][1] if r["err"])
    print(f"  conversion errors under master: {dict(errs)} (n={sum(errs.values())})")


def _vs_master(rows: list[dict], masterm: dict[int, float]) -> str:
    if not rows:
        return "n/a"
    a = statistics.mean(r["cpu_ms"] for r in rows)
    b = statistics.mean(masterm[r["idx"]] for r in rows)
    return f"{len(rows)} requests, CPU {(a / b - 1) * 100:+.1f}% vs master"


def _request_phases(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split eligible rows into each session's first two and later requests."""
    positions: Counter = Counter()
    initial, later = [], []
    for row in rows:
        session = row.get("session_ordinal")
        positions[session] += 1
        (initial if positions[session] <= 2 else later).append(row)
    return initial, later


def _s3_report(runs: dict) -> None:
    meta, rows = runs["s3"][0]
    el = [r for r in rows if r["s3_eligible"]]
    big = [r for r in el if r["n_msgs"] >= 128]
    hits = [r for r in big if r["hit"]]
    masterm = {r["idx"]: r["cpu_ms"] for r in runs["master"][0][1]}
    print("\nS3 stats (rep0):")
    print(
        f"  eligible messages->chat {len(el)}; with >=128 msgs {len(big)}; hits {len(hits)}"
    )
    if hits:
        print(
            f"  reused fraction on hits: {mmm([r['reused'] / r['n_msgs'] for r in hits], 2)}"
        )
    print(
        f"  cache bytes {meta['cache_bytes']} sessions {meta['cache_sessions']} stats {meta['cache_stats']}"
    )
    print(f"  RSS base/end MB {meta['rss_base_mb']}/{meta['rss_end_mb']}")
    print(f"  hits: {_vs_master(hits, masterm)}")
    misses = [r for r in big if not r["hit"]]
    print(f"  >=128 msgs without reuse: {_vs_master(misses, masterm)}")
    reasons = Counter(r.get("miss_reason", "unclassified") for r in misses)
    print(f"  miss reasons: {dict(sorted(reasons.items()))}")
    initial, later = _request_phases(big)
    initial_misses = [r for r in initial if not r["hit"]]
    later_misses = [r for r in later if not r["hit"]]
    later_reasons = Counter(r.get("miss_reason", "unclassified") for r in later_misses)
    print(
        f"  first two eligible requests per session: {len(initial_misses)} misses; "
        f"later: {len(later_misses)} {dict(sorted(later_reasons.items()))}"
    )


def summarize(args: argparse.Namespace) -> None:
    variants = tuple(
        v
        for v in VARIANTS
        if os.path.exists(os.path.join(args.outdir, f"{v}_r0.jsonl"))
    )
    runs = read_runs(args.outdir, variants)
    base_rows = runs[variants[0]][0][1]
    sizes = sorted(r["bytes"] for r in base_rows)
    q = [sizes[int(len(sizes) * f)] for f in (0.25, 0.5, 0.75)]
    print(
        f"size quartile edges (bytes): {q}; reps: { {v: len(runs[v]) for v in variants} }\n"
    )
    _table(runs, variants, base_rows, q)
    _equivalence(runs, variants)
    if "s3" in runs:
        _s3_report(runs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help="JSONL with ts, src, tgt, sess, blob")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--driver", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--variant", choices=VARIANTS, default="master")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--core", type=int, default=None)
    ap.add_argument(
        "--expand",
        type=int,
        default=0,
        help="replay the last N+1 valid prefixes of each long messages -> chat body "
        "as consecutive turns (derived data; see expand_turns)",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--outdir",
        default=None,
        help="private directory for per-request outputs (mode 700)",
    )
    args = ap.parse_args()
    if args.summarize:
        summarize(args)
        return
    if args.driver:
        driver(args)
        return
    if args.run:
        run_variant(
            load(args.path, replayable=True, expand=args.expand),
            args.variant,
            args.out,
        )
    elif args.profile:
        recs = load(args.path)
        n_skip = len(recs) - len(load(args.path, replayable=True))
        print(f"not replayed (unknown target or same-format forward): {n_skip}")
        profile(recs)
    else:
        ap.error("pick one of --profile --run --driver --summarize")


if __name__ == "__main__":
    main()
