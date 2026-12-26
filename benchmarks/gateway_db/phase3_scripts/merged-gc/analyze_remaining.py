#!/usr/bin/env python3
# ruff: noqa: C901
"""Summarize the merged-head durable group-commit validation cells.

Usage: python3 analyze_remaining.py RESULTS_DIR [--json OUT.json]

Reads remaining-*.jsonl (and smoke-DIAG.jsonl) produced by
benchmarks/gateway_db/prodmix/run.py with the local scope/body-store harness
patch, checks every accounting/semantic/scope gate, and prints per-level
medians and paired base-vs-gc deltas.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st


LEVEL_ORDER = [
    ("calm", 120.0),
    ("prod", 1.0),
    ("prod", 2.0),
    ("prod", 3.0),
    ("prod", 4.0),
    ("prod", 5.0),
]


def variant_of(label: str) -> str:
    return (
        "base"
        if label.startswith("base-")
        else ("gc" if label.startswith("gc-") else "?")
    )


def rep_of(label: str) -> str:
    return label.rsplit("-r", 1)[-1] if "-r" in label else "0"


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def gate_row(r):
    ac = r["accounting"]
    sem = r.get("semantic") or {}
    sc = (r.get("scope") or {}).get("live") or {}
    srv = sc.get("server") or {}
    issues = []
    if ac["rows_missing"] != 0:
        issues.append(f"rows_missing={ac['rows_missing']}")
    if ac["stream_ok_null_tokens"] != 0:
        issues.append(f"null_tokens={ac['stream_ok_null_tokens']}")
    if ac["stream_ok_null_ttft"] != 0:
        issues.append(f"null_ttft={ac['stream_ok_null_ttft']}")
    if ac["dumps_new"] != ac["rows_err_new"]:
        issues.append(f"dumps={ac['dumps_new']}!={ac['rows_err_new']}")
    if r.get("timeouts"):
        issues.append(f"timeouts={r['timeouts']}")
    if sem:
        if sem.get("unmatched_rows"):
            issues.append(f"sem_unmatched={sem['unmatched_rows']}")
        for cls in ("stream_ok", "nonstream_ok"):
            c = sem.get(cls) or {}
            for k in (
                "tokens_in_mismatch",
                "tokens_out_mismatch",
                "tokens_total_not_sum",
            ):
                if c.get(k):
                    issues.append(f"sem_{cls}_{k}={c[k]}")
    if r.get("nofile") != {"gateway": [65536, 65536], "loadgen": [65536, 65536]}:
        issues.append(f"nofile={r.get('nofile')}")
    if srv:
        if srv.get("memory_max") != "4294967296":
            issues.append(f"memory_max={srv.get('memory_max')}")
        if srv.get("memory_swap_max") != "0":
            issues.append(f"swap_max={srv.get('memory_swap_max')}")
        if srv.get("cpus_allowed_list") != "30-32":
            issues.append(f"cpus={srv.get('cpus_allowed_list')}")
        ev = srv.get("memory_events") or ""
        if "oom_kill 0" not in ev or "\noom 0" not in "\n" + ev:
            issues.append(f"memory_events={ev.replace(chr(10), ';')}")
    else:
        issues.append("scope_missing")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.results_dir, "remaining-*.jsonl"))):
        for ln in open(p):
            if ln.strip():
                rows.append(json.loads(ln))
    if not rows:
        raise SystemExit("no result rows")
    rows.sort(key=lambda r: r["label"])
    print("CELLS", len(rows))
    bad = False
    for r in rows:
        iss = gate_row(r)
        ac = r["accounting"]
        sem = r.get("semantic") or {}
        print(
            "GATE",
            r["label"],
            "OK" if not iss else "FAIL:" + ",".join(iss),
            f"rows={ac['rows_new']} resp_total={r['responded_total']} dumps={ac['dumps_new']}/{ac['rows_err_new']}",
            f"sem_rows={sem.get('rows')} sem_unmatched={sem.get('unmatched_rows')}",
            f"commits/req={r['per_request']['commits']}",
        )
        if iss:
            bad = True

    # per level and variant
    groups = {}
    for r in rows:
        key = (
            r["profile"],
            float(r["rate_mult"]),
            float(r["measure_s"]),
            variant_of(r["label"]),
        )
        groups.setdefault(key, []).append(r)
    summary = {}
    print("\nLEVEL MEDIANS")
    for prof, mult, dur, v in sorted(
        groups,
        key=lambda k: (
            LEVEL_ORDER.index((k[0], k[1])) if (k[0], k[1]) in LEVEL_ORDER else 99,
            k[3],
        ),
    ):
        rs = groups[(prof, mult, dur, v)]
        m = {
            "n_cells": len(rs),
            "labels": [r["label"] for r in rs],
            "all_p50": med([r["all_ms"]["p50"] for r in rs]),
            "all_p95": med([r["all_ms"]["p95"] for r in rs]),
            "all_p99": med([r["all_ms"]["p99"] for r in rs]),
            "nonstream_p50": med([r["nonstream_ms"]["p50"] for r in rs]),
            "nonstream_p95": med([r["nonstream_ms"]["p95"] for r in rs]),
            "nonstream_p99": med([r["nonstream_ms"]["p99"] for r in rs]),
            "stream_p50": med([r["stream_ms"]["p50"] for r in rs]),
            "stream_p95": med([r["stream_ms"]["p95"] for r in rs]),
            "stream_p99": med([r["stream_ms"]["p99"] for r in rs]),
            "ttft_p50": med([r["ttft_ms"]["p50"] for r in rs]),
            "ttft_p95": med([r["ttft_ms"]["p95"] for r in rs]),
            "ttft_p99": med([r["ttft_ms"]["p99"] for r in rs]),
            "sched_lag_p99": med([r["sched_lag_ms"]["p99"] for r in rs]),
            "commits_per_req": med([r["per_request"]["commits"] for r in rs]),
            "commits_total": sum(r["db"]["commits"] for r in rs),
            "commit_p50": med([r["db"]["commit_ms"]["p50"] for r in rs]),
            "commit_p99": med([r["db"]["commit_ms"]["p99"] for r in rs]),
            "commit_max": med([r["db"]["commit_ms"]["max"] for r in rs]),
            "commit_over50_sum": sum(r["db"]["commit_ms"]["over50"] for r in rs),
            "commit_over200_sum": sum(r["db"]["commit_ms"]["over200"] for r in rs),
            "commit_max_by_rep": [r["db"]["commit_ms"]["max"] for r in rs],
            "wal_max_mb": med([r["db"]["wal_sampled"]["max"] / 1e6 for r in rs]),
            "wal_max_mb_by_rep": [
                round(r["db"]["wal_sampled"]["max"] / 1e6, 3) for r in rs
            ],
            "wal_final_bytes": [r["db"]["wal_bytes"] for r in rs],
            "db_bytes": med([r["accounting"]["db_bytes"] for r in rs]),
            "gw_cpu_s": med([r["gw_cpu_s"] for r in rs]),
            "rss_max_mb": med([r["db"]["rss_max_mb"] for r in rs]),
            "loop_lag_p99_ms": med([r["db"]["loop_lag_p99_ms"] for r in rs]),
            "inflight_peak": med([r["inflight_peak"] for r in rs]),
            "exec_total_s": med([r["db"]["exec_total_s"] for r in rs]),
            "queue_wait_total_s": med([r["db"]["queue_wait_total_s"] for r in rs]),
            "sql_calls_per_req": med([r["per_request"]["sql_calls"] for r in rs]),
            "timeouts_sum": sum(r["timeouts"] for r in rs),
            "responded_total_sum": sum(r["responded_total"] for r in rs),
            "scheduled_sum": sum(r["scheduled"] for r in rs),
            "errors_injected_sum": sum(r["errors_injected"] for r in rs),
            "status_equal_across_variants_note": None,
        }
        summary[f"{prof}-x{mult:g}-{dur:g}s-{v}"] = m
        print(
            f"{prof} x{mult:g} {dur:.0f}s {v:4s} n={len(rs)} | all p50/p95/p99 {m['all_p50']}/{m['all_p95']}/{m['all_p99']} | ns p50/p95/p99 {m['nonstream_p50']}/{m['nonstream_p95']}/{m['nonstream_p99']} | stream p50/p99 {m['stream_p50']}/{m['stream_p99']} | ttft p50/p99 {m['ttft_p50']}/{m['ttft_p99']} | commits/req {m['commits_per_req']} total {m['commits_total']} | commit p99/max {m['commit_p99']}/{m['commit_max']} over50/200 {m['commit_over50_sum']}/{m['commit_over200_sum']} | walMaxMB {m['wal_max_mb']} | cpu {m['gw_cpu_s']} rss {m['rss_max_mb']} lag99 {m['loop_lag_p99_ms']} inflight {m['inflight_peak']}"
        )

    print("\nPAIRED DELTAS (gc - base, per rep)")
    paired = {}
    for prof, mult, dur, _ in [
        (k[0], k[1], k[2], None)
        for k in sorted(
            {(k[0], k[1], k[2]) for k in groups},
            key=lambda k: (
                LEVEL_ORDER.index((k[0], k[1])) if (k[0], k[1]) in LEVEL_ORDER else 99
            ),
        )
    ]:
        by_rep = {}
        for r in rows:
            if (r["profile"], float(r["rate_mult"]), float(r["measure_s"])) != (
                prof,
                mult,
                dur,
            ):
                continue
            by_rep.setdefault(rep_of(r["label"]), {})[variant_of(r["label"])] = r
        deltas = []
        for rep in sorted(by_rep, key=lambda x: int(x) if x.isdigit() else x):
            d = by_rep[rep]
            if "base" not in d or "gc" not in d:
                continue
            b, g = d["base"], d["gc"]
            rec = {
                "rep": rep,
                "all_p50": round(g["all_ms"]["p50"] - b["all_ms"]["p50"], 2),
                "all_p99": round(g["all_ms"]["p99"] - b["all_ms"]["p99"], 2),
                "ns_p50": round(g["nonstream_ms"]["p50"] - b["nonstream_ms"]["p50"], 2),
                "ns_p95": round(g["nonstream_ms"]["p95"] - b["nonstream_ms"]["p95"], 2),
                "ns_p99": round(g["nonstream_ms"]["p99"] - b["nonstream_ms"]["p99"], 2),
                "stream_p50": round(g["stream_ms"]["p50"] - b["stream_ms"]["p50"], 2),
                "stream_p99": round(g["stream_ms"]["p99"] - b["stream_ms"]["p99"], 2),
                "ttft_p50": round(g["ttft_ms"]["p50"] - b["ttft_ms"]["p50"], 2),
                "ttft_p99": round(g["ttft_ms"]["p99"] - b["ttft_ms"]["p99"], 2),
                "commits_per_req": round(
                    g["per_request"]["commits"] - b["per_request"]["commits"], 3
                ),
                "commit_p99": round(
                    g["db"]["commit_ms"]["p99"] - b["db"]["commit_ms"]["p99"], 2
                ),
                "commit_max": round(
                    g["db"]["commit_ms"]["max"] - b["db"]["commit_ms"]["max"], 2
                ),
                "over200": g["db"]["commit_ms"]["over200"]
                - b["db"]["commit_ms"]["over200"],
                "wal_max_mb": round(
                    (g["db"]["wal_sampled"]["max"] - b["db"]["wal_sampled"]["max"])
                    / 1e6,
                    3,
                ),
                "gw_cpu_s": round(g["gw_cpu_s"] - b["gw_cpu_s"], 2),
                "rss_mb": round(g["db"]["rss_max_mb"] - b["db"]["rss_max_mb"], 2),
                "inflight_peak": g["inflight_peak"] - b["inflight_peak"],
            }
            deltas.append(rec)
        paired[f"{prof}-x{mult:g}-{dur:g}s"] = deltas
        if deltas:
            print(f"{prof} x{mult:g} {dur:.0f}s pairs={len(deltas)}")
            for d in deltas:
                print("  ", json.dumps(d))
    out = {
        "cells": len(rows),
        "gate_failures": bad,
        "summary": summary,
        "paired": paired,
    }
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
