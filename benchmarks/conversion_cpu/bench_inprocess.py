"""In-process conversion benchmark over the SYNTHETIC workload (see workload.py).

Times, per request: ``json.loads`` of the body, ``read_request``,
``write_request`` and ``json.dumps`` of the target body, as the gateway's
non-streaming/streaming request path does (minus the HTTP server).  CPU time
is ``time.process_time`` (so it includes every thread of this process).

``--json py`` hides ``_json`` before anything imports ``json`` so the standard
library runs its pure-Python scanner and encoder, as the 0.14.3 Nuitka binary did.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import statistics
import sys

if "--json" in sys.argv and sys.argv[sys.argv.index("--json") + 1] == "py":
    sys.modules["_json"] = None  # type: ignore[assignment]

import json  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import workload  # noqa: E402

from llm_rosetta import ConversionPipeline  # noqa: E402


def rss_mb() -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return 0.0


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", choices=["c", "py"], default="c")
    ap.add_argument("--target", default="chat_completions")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--start-k", type=int, default=201)
    ap.add_argument("--interleave", action="store_true")
    ap.add_argument("--no-session", action="store_true", help="declare no session id")
    ap.add_argument(
        "--tail",
        type=int,
        default=0,
        help="ORACLE: convert only the last N messages (an upper bound for a "
        "message cache that hits on the whole prefix); output is not comparable",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    convs = [workload.Conversation(s + 1) for s in range(args.sessions)]
    sched = workload.schedule(
        args.sessions, args.turns, interleave=args.interleave, start_k=args.start_k
    )

    def _body(s, k):
        b = convs[s].request(k)
        if args.tail:
            b["messages"] = b["messages"][-args.tail :]
        return b

    payloads = [json.dumps(_body(s, k)).encode() for s, k in sched]
    sizes = [len(p) for p in payloads]
    base_rss = rss_mb()

    rows = []
    digests = []
    seen_session: set[int] = set()
    for (s, k), raw in zip(sched, payloads):
        session_key = None if args.no_session else convs[s].session_id
        t0 = time.process_time()
        w0 = time.perf_counter()
        body = json.loads(raw)
        t1 = time.process_time()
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
        w1 = time.perf_counter()
        digests.append(hashlib.sha256(enc.encode()).hexdigest()[:16])
        rows.append(
            {
                "s": s,
                "k": k,
                "cold": s not in seen_session,
                "loads_ms": (t1 - t0) * 1e3,
                "read_ms": (t2 - t1) * 1e3,
                "write_ms": (t3 - t2) * 1e3,
                "dumps_ms": (t4 - t3) * 1e3,
                "cpu_ms": (t4 - t0) * 1e3,
                "wall_ms": (w1 - w0) * 1e3,
            }
        )
        seen_session.add(s)

    warm = [r for r in rows if not r["cold"]]

    def col(name, rs=warm):
        return [r[name] for r in rs]

    res = {
        "label": args.label,
        "tail": args.tail,
        "json": args.json,
        "target": args.target,
        "interleave": args.interleave,
        "declared_session": not args.no_session,
        "requests": len(rows),
        "warm_requests": len(warm),
        "mean_body_kb": round(statistics.mean(sizes) / 1024, 1),
        "cpu_ms_mean": round(statistics.mean(col("cpu_ms")), 2),
        "cpu_ms_p50": round(pct(col("cpu_ms"), 50), 2),
        "cpu_ms_p95": round(pct(col("cpu_ms"), 95), 2),
        "loads_ms_mean": round(statistics.mean(col("loads_ms")), 2),
        "read_ms_mean": round(statistics.mean(col("read_ms")), 2),
        "write_ms_mean": round(statistics.mean(col("write_ms")), 2),
        "dumps_ms_mean": round(statistics.mean(col("dumps_ms")), 2),
        "rss_mb_base": round(base_rss, 0),
        "rss_mb_end": round(rss_mb(), 0),
        "digest_all": hashlib.sha256("".join(digests).encode()).hexdigest()[:16],
    }
    print(json.dumps(res))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"summary": res, "digests": digests, "rows": rows}, fh)


if __name__ == "__main__":
    main()
