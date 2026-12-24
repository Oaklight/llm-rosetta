"""Replay recorded request bodies through the real in-process conversion.

This file holds NO data.  It reads a JSONL path given on the command line:
one record per line with ``ts``, ``src``, ``tgt``, ``sess`` and ``blob`` (the
base64 of the zlib-compressed JSON body, as ``dump_bodies.data`` stores it).
The bodies are private: this tool prints and writes aggregates only
(counts, sizes, timings, output digests), never a body, id or text.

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


def run_variant(recs: list[dict[str, Any]], variant: str, out_path: str) -> None:
    from llm_rosetta import ConversionPipeline
    from llm_rosetta.pipeline import prefix_cache

    cache = prefix_cache.PrefixCache()
    rows = []
    base_rss = rss_mb()
    for r in recs:
        src, tgt, sess = r["src"], r["fmt"], r["sess"]
        raw = r["raw"]
        use_s3 = variant == "s3" and src == "messages" and tgt == "chat_completions"
        pair = f"{src}->{tgt}"
        info: dict[str, Any] = {}
        err = None
        digest = ""
        loads = read = write = dumps = 0.0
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
        rows.append(
            {
                "idx": r["idx"],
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
        )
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
    print(
        f"  >=128 msgs without reuse: {_vs_master([r for r in big if not r['hit']], masterm)}"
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
