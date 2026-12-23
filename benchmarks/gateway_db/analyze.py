"""Summarise a suite JSONL: per cell, median over repetitions, base vs opt (same host, interleaved).

Usage: python analyze.py results/open.jsonl [--md]
"""

import json
import statistics as st
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
cells = defaultdict(lambda: defaultdict(list))
for r in rows:
    v, _prof, _rep, cell = r["label"].split("|", 3)
    cells[cell][v].append(r)


def med(rs, f):
    xs = [f(r) for r in rs if f(r) is not None]
    return st.median(xs) if xs else float("nan")


metrics = [
    ("rps", lambda r: r["rps"]),
    ("p50ms", lambda r: r["lat_ms"]["p50"]),
    ("p99ms", lambda r: r["lat_ms"]["p99"]),
    ("ttft99", lambda r: r["ttft_ms"]["p99"]),
    ("sql/req", lambda r: r["per_request"]["sql_calls"]),
    ("commit/req", lambda r: r["per_request"]["commits"]),
    ("qwait/req", lambda r: r["per_request"]["queue_wait_ms"]),
    ("lag99", lambda r: r["db"]["loop_lag_p99_ms"]),
    ("rssMB", lambda r: r["db"]["rss_max_mb"]),
    ("walMB", lambda r: r["db"]["wal_bytes"] / 1e6),
    ("err+to", lambda r: r["errors"] + r["timeouts"]),
]


def key(c):
    t = c.split()
    return (
        ("--stream" in t),
        ("--noise" in t),
        ("--no-log" in t),
        int(t[t.index("--conc") + 1]),
        c,
    )


print("| cell | n | " + " | ".join(f"{m} base→opt" for m, _ in metrics) + " |")
print("|" + "---|" * (len(metrics) + 2))
for c in sorted(cells, key=key):
    b = cells[c].get("base", [])
    o = (
        cells[c].get("opt", [])
        or cells[c].get("opt3", [])
        or cells[c].get("opt4", [])
        or cells[c].get("opt6", [])
    )
    parts = []
    for _, f in metrics:
        parts.append(f"{med(b, f):.1f}→{med(o, f):.1f}")
    print(f"| {c} | {len(b)}/{len(o)} | " + " | ".join(parts) + " |")
