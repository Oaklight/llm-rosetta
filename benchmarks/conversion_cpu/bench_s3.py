"""S3 workload-class benchmark (SYNTHETIC; see workload.py).

Per request, CPU ms (``time.process_time``) of: ``json.loads`` of the body,
``read_request`` (source to IR, with the pipeline's own substep timers),
``write_request`` (IR passes and IR to target), and ``json.dumps`` of the
target body, plus the sha256 of the dumped body so variants can be compared
byte for byte.  Environment variable ``LLM_ROSETTA_MSG_CACHE`` (set by the
caller before launch) selects the S3 prototype; this script never reads it.

Profiles: ``base`` (the original shape), ``long`` (base shape, 1000-3000
messages), ``mixed`` (large tool results, images, tiny turns, parallel calls).
``--compaction`` / ``--toolchange`` add the two rewrite events.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import workload  # noqa: E402

from llm_rosetta import ConversionPipeline  # noqa: E402
from llm_rosetta.pipeline import prefix_cache  # noqa: E402

PROFILES = {
    # name: (n_messages, start_k, mix)
    "short120": (160, 41, None),
    "base400": (420, 201, None),
    "long1000": (1100, 801, None),
    "long2000": (2100, 1601, None),
    "long3000": (3100, 2401, None),
    "mixed600": (700, 401, "mixed"),
    "mixed1200": (1300, 801, "mixed"),
}


def rss_mb() -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="base400")
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--compaction", type=float, default=0.0)
    ap.add_argument("--toolchange", type=float, default=0.0)
    ap.add_argument("--no-session", action="store_true")
    ap.add_argument("--target", default="chat_completions")
    ap.add_argument("--cache", choices=["off", "prefix"], default="off")
    ap.add_argument("--start-k", type=int, default=None, help="override the profile")
    ap.add_argument("--n-messages", type=int, default=None, help="override the profile")
    ap.add_argument(
        "--resolver",
        action="store_true",
        help="pass a metadata resolver (dict lookups keyed like the gateway's store)",
    )
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    n_msg, start_k, mix = PROFILES[args.profile]
    start_k = args.start_k or start_k
    n_msg = args.n_messages or n_msg
    convs = [
        workload.Conversation(10 + s, n_messages=n_msg, mix=mix)
        for s in range(args.sessions)
    ]
    streams = [
        workload.Stream(
            c,
            start_k=start_k,
            step=args.step,
            compaction=args.compaction,
            toolchange=args.toolchange,
            seed=5,
        )
        for c in convs
    ]
    # Round-robin interleave; payloads are serialized up front, as received.
    reqs: list[tuple[int, bytes, str]] = []
    for _ in range(args.turns):
        for si, st in enumerate(streams):
            body, event = st.next()
            reqs.append((si, json.dumps(body).encode(), event))
    sizes = [len(r[1]) for r in reqs]
    del streams
    gc.collect()
    base_rss = rss_mb()

    store = prefix_cache.PrefixCache()
    meta_store: dict = {}
    resolver = (
        (lambda ids: [meta_store.get((("route", "m"), i)) for i in ids])
        if args.resolver
        else None
    )
    rows, digests, seen = [], [], set()
    for si, raw, event in reqs:
        session_key = None if args.no_session else convs[si].session_id
        gc.disable()
        t0 = time.process_time()
        body = json.loads(raw)
        t1 = time.process_time()
        info: dict = {}
        pipe = None

        def run(b, _sk=session_key):
            nonlocal pipe
            pp = ConversionPipeline(
                "messages",
                args.target,
                upstream_model="m",
                session_key=_sk,
                log_warnings=False,
            )
            ir_ = pp.read_request(b)
            o = pp.write_request(ir_)
            pipe = pp
            return o

        if args.cache == "prefix":
            out = prefix_cache.convert_messages_request(
                body,
                session_key,
                run,
                extra=args.target.encode(),
                cache=store,
                info=info,
                resolver=resolver,
            )
            t2 = t3 = time.process_time()
        else:
            pipe = ConversionPipeline(
                "messages",
                args.target,
                upstream_model="m",
                session_key=session_key,
                log_warnings=False,
            )
            ir = pipe.read_request(body)
            t2 = time.process_time()
            out = pipe.write_request(ir)
            t3 = time.process_time()
        enc = json.dumps(out)
        t4 = time.process_time()
        gc.enable()
        gc.collect()
        digests.append(hashlib.sha256(enc.encode()).hexdigest()[:16])
        prof = pipe._profile
        rows.append(
            {
                "s": si,
                "cold": si not in seen,
                "event": event,
                "body_kb": len(raw) / 1024,
                "loads_ms": (t1 - t0) * 1e3,
                "read_ms": (t2 - t1) * 1e3,
                "write_ms": (t3 - t2) * 1e3,
                "conv_ms": (t3 - t1) * 1e3,
                "reused": info.get("reused", 0),
                "hit": bool(info.get("hit")),
                "msgs": len(body["messages"]),
                "dumps_ms": (t4 - t3) * 1e3,
                "cpu_ms": (t4 - t0) * 1e3,
                "src_to_ir_ms": prof.get("source_to_ir_ms", 0.0),
                "ir_transforms_ms": prof.get("ir_transforms_ms", 0.0),
                "ir_to_target_ms": prof.get("ir_to_target_ms", 0.0),
                "body_transforms_ms": prof.get("body_transforms_ms", 0.0),
            }
        )
        seen.add(si)

    warm = [r for r in rows if not r["cold"]]
    plain = [r for r in warm if not r["event"]]

    def mean(name, rs):
        return round(statistics.mean(r[name] for r in rs), 2) if rs else None

    def med(name, rs):
        return round(statistics.median(r[name] for r in rs), 2) if rs else None

    res = {
        "label": args.label,
        "profile": args.profile,
        "cache": args.cache,
        "declared_session": not args.no_session,
        "requests": len(rows),
        "warm": len(warm),
        "events": {
            e: sum(1 for r in rows if r["event"] == e)
            for e in ("compaction", "toolchange")
        },
        "body_kb_mean": round(statistics.mean(sizes) / 1024, 0),
        "cpu_ms_mean": mean("cpu_ms", warm),
        "cpu_ms_p50": med("cpu_ms", warm),
        "cpu_ms_mean_noevent": mean("cpu_ms", plain),
        "loads_ms": mean("loads_ms", warm),
        "conv_ms": mean("conv_ms", warm),
        "read_ms": mean("read_ms", warm),
        "write_ms": mean("write_ms", warm),
        "dumps_ms": mean("dumps_ms", warm),
        "src_to_ir_ms": mean("src_to_ir_ms", warm),
        "ir_transforms_ms": mean("ir_transforms_ms", warm),
        "ir_to_target_ms": mean("ir_to_target_ms", warm),
        "body_transforms_ms": mean("body_transforms_ms", warm),
        "cold_cpu_ms": mean("cpu_ms", [r for r in rows if r["cold"]]),
        "hit_cpu_ms": mean("cpu_ms", [r for r in warm if r["hit"]]),
        "nohit_cpu_ms": mean("cpu_ms", [r for r in warm if not r["hit"]]),
        "hit_rate": round(sum(r["hit"] for r in warm) / max(1, len(warm)), 2),
        "reused_frac": round(
            sum(r["reused"] for r in warm) / max(1, sum(r["msgs"] for r in warm)), 3
        ),
        "cache_bytes": store.bytes_used,
        "rss_mb_base": round(base_rss),
        "rss_mb_end": round(rss_mb()),
        "digest_all": hashlib.sha256("".join(digests).encode()).hexdigest()[:16],
    }
    print(json.dumps(res))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"summary": res, "digests": digests, "rows": rows}, fh)


if __name__ == "__main__":
    main()
