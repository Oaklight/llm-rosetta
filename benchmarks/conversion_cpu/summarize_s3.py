"""Median [min-max] per class and cache mode from run_s3_matrix.py output."""

import collections
import json
import statistics
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows:
    if "error" in r:
        print("ERROR", r["cls"], r["rep"], r["error"][:200])
        continue
    by[(r["cls"], r["cache"])].append(r)


def fmt(vals):
    vals = [v for v in vals if v is not None]
    return (
        f"{statistics.median(vals):.1f} [{min(vals):.1f}-{max(vals):.1f}]"
        if vals
        else "-"
    )


print(
    "| class | body KB | cache | cpu ms | loads | conv | dumps | hit/nohit/cold cpu | hit | reused | cache MB | RSS MB | digest equal |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for cls in dict.fromkeys(r["cls"] for r in rows if "error" not in r):
    off = by.get((cls, "off"), [])
    on = by.get((cls, "prefix"), [])
    same = (
        "yes"
        if off
        and on
        and {r["digest_all"] for r in off} == {r["digest_all"] for r in on}
        and len({r["digest_all"] for r in off}) == 1
        else "NO"
    )
    for mode, rs in (("off", off), ("prefix", on)):
        if not rs:
            continue
        print(
            f"| {cls} | {rs[0]['body_kb_mean']:.0f} | {mode} | "
            f"{fmt([r.get('cpu_ms_mean') for r in rs])} | {fmt([r.get('loads_ms') for r in rs])} | "
            f"{fmt([r.get('conv_ms') for r in rs])} | {fmt([r.get('dumps_ms') for r in rs])} | "
            f"{fmt([r.get('hit_cpu_ms') for r in rs])} / {fmt([r.get('nohit_cpu_ms') for r in rs])} / {fmt([r.get('cold_cpu_ms') for r in rs])} | "
            f"{statistics.median(r['hit_rate'] for r in rs):.2f} | "
            f"{statistics.median(r['reused_frac'] for r in rs):.3f} | "
            f"{statistics.median(r['cache_bytes'] for r in rs) / 1e6:.1f} | "
            f"{fmt([float(r['rss_mb_end']) for r in rs])} | {same if mode == 'prefix' else ''} |"
        )
    if off and on and off[0].get("cpu_ms_mean") is not None:
        mo = statistics.median(r["cpu_ms_mean"] for r in off)
        mp = statistics.median(r["cpu_ms_mean"] for r in on)
        print(
            f"| {cls} | | **net** | **{(mp - mo) / mo * 100:+.1f}%** | | | | | | | | | |"
        )
