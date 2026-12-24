"""Turn ``out/matrix.jsonl`` and ``out/*.pool.json`` into markdown tables."""

import json
import os
import sys

out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/perf-pool/out")
rows = []
for line in open(os.path.join(out, "matrix.jsonl")):
    label, _, payload = line.partition("\t")
    try:
        s = json.loads(payload)
    except ValueError:
        continue
    pool = {}
    try:
        pool = json.load(open(os.path.join(out, f"{label}.pool.json")))
    except (OSError, ValueError):
        pass
    p = pool.get("pool", {})
    n = max(1, p.get("offloaded", 0))
    s["worker_cpu_ms_per_job"] = (
        round(p.get("worker_cpu_s", 0) / n * 1e3, 1) if p else None
    )
    s["roundtrip_ms"] = round(p.get("roundtrip_s", 0) / n * 1e3, 1) if p else None
    s["overflow_inline"] = p.get("overflow_inline") if p else None
    s["lag95"] = pool.get("loop_lag_p95_ms")
    s["lag99"] = pool.get("loop_lag_p99_ms")
    s["lagmax"] = pool.get("loop_lag_max_ms")
    rows.append(s)
cols = [
    ("label", "run"),
    ("rate", "rps in"),
    ("throughput_rps", "rps out"),
    ("ok", "ok"),
    ("main_process_cpu_ms_per_req", "main ms/req"),
    ("gateway_cpu_ms_per_req", "total ms/req"),
    ("worker_cpu_ms_per_job", "worker ms/job"),
    ("gateway_cpu_cores", "cores"),
    ("gateway_rss_mb", "RSS MB"),
    ("ttfb_p50_ms", "ttfb p50"),
    ("ttfb_p95_ms", "p95"),
    ("ttfb_p99_ms", "p99"),
    ("chunk_gap_p95_ms", "gap p95"),
    ("chunk_gap_p99_ms", "gap p99"),
    ("health_p95_ms", "health p95"),
    ("health_p99_ms", "p99"),
    ("lag95", "loop lag p95"),
    ("lag99", "p99"),
    ("lagmax", "max"),
]
print("| " + " | ".join(c[1] for c in cols) + " |")
print("|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(str(r.get(c[0], "")) for c in cols) + " |")
