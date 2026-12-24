"""Median [min-max] per offered rate and mode from run_e2e_s3.sh output files.

usage: summarize_e2e_s3.py <glob of *.e2e.json> ; names are e2e_<mode>_r<rate>_<rep>
"""

import collections
import glob
import json
import re
import statistics
import sys

by = collections.defaultdict(list)
for f in glob.glob(sys.argv[1]):
    m = re.search(r"(?:e2e|real)_(\w+?)_r(\d+)_(\d+)", f)
    if not m:
        continue
    by[(int(m[2]), m[1])].append(json.load(open(f))["summary"])


def fmt(rs, key, nd=0):
    v = [r[key] for r in rs if r.get(key) is not None]
    if not v:
        return "-"
    return f"{statistics.median(v):.{nd}f} [{min(v):.{nd}f}-{max(v):.{nd}f}]"


print(
    "| offered rps | mode | n | served rps | CPU ms/req | loop cores | TTFB p50 ms | TTFB p95 ms | /health p95 ms | SSE gap p99 ms | RSS MB | errors |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for (rate, mode), rs in sorted(by.items()):
    errs = sum(len(r.get("errors") or []) + (r["requests"] - r["ok"]) for r in rs)
    print(
        f"| {rate} | {mode} | {len(rs)} | {fmt(rs, 'throughput_rps', 2)} | {fmt(rs, 'gateway_cpu_ms_per_req', 0)} | "
        f"{fmt(rs, 'gateway_cpu_cores', 2)} | {fmt(rs, 'ttfb_p50_ms')} | {fmt(rs, 'ttfb_p95_ms')} | "
        f"{fmt(rs, 'health_p95_ms')} | {fmt(rs, 'chunk_gap_p99_ms')} | {fmt(rs, 'gateway_rss_mb')} | {errs} |"
    )
