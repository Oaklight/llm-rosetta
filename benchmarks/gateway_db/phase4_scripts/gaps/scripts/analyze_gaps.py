#!/usr/bin/env python3
"""Gate + medians + paired deltas for the 2026-12-27 gap cells (A attribution, B coverage)."""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def gate_row(r):  # noqa: C901
    ac = r["accounting"]
    sem = r.get("semantic") or {}
    sc = (r.get("scope") or {}).get("live") or {}
    srv = sc.get("server") or {}
    iss = []
    if ac.get("rows_missing") != 0:
        iss.append(f"rows_missing={ac.get('rows_missing')}")
    if ac.get("stream_ok_null_tokens") != 0:
        iss.append(f"null_tokens={ac.get('stream_ok_null_tokens')}")
    if ac.get("stream_ok_null_ttft") != 0:
        iss.append(f"null_ttft={ac.get('stream_ok_null_ttft')}")
    if ac.get("dumps_new") != ac.get("rows_err_new"):
        iss.append(f"dumps={ac.get('dumps_new')}!={ac.get('rows_err_new')}")
    if ac.get("new_err_dump_bodies_found") != ac.get("new_err_dump_body_refs"):
        iss.append(
            f"bodies_found={ac.get('new_err_dump_bodies_found')}/{ac.get('new_err_dump_body_refs')}"
        )
    if r.get("timeouts"):
        iss.append(f"timeouts={r.get('timeouts')}")
    if sem:
        if sem.get("unmatched_rows"):
            iss.append(f"sem_unmatched={sem.get('unmatched_rows')}")
        for cls in ("stream_ok", "nonstream_ok"):
            c = sem.get(cls) or {}
            for k in (
                "tokens_in_mismatch",
                "tokens_out_mismatch",
                "tokens_total_not_sum",
            ):
                if c.get(k):
                    iss.append(f"sem_{cls}_{k}={c[k]}")
    if r.get("nofile") != {"gateway": [65536, 65536], "loadgen": [65536, 65536]}:
        iss.append(f"nofile={r.get('nofile')}")
    if srv:
        if srv.get("memory_max") != "4294967296":
            iss.append(f"memory_max={srv.get('memory_max')}")
        if srv.get("memory_swap_max") != "0":
            iss.append(f"swap_max={srv.get('memory_swap_max')}")
        if srv.get("cpus_allowed_list") != "30-32":
            iss.append(f"cpus={srv.get('cpus_allowed_list')}")
        ev = srv.get("memory_events") or ""
        if "oom_kill 0" not in ev or "\noom 0" not in "\n" + ev:
            iss.append(f"memory_events={ev.replace(chr(10), ';')}")
    else:
        iss.append("scope_missing")
    return iss


def variant_of(label):
    if "-a-" in label:
        return label.split("-a-", 1)[0]
    if "-b-" in label:
        return label.split("-b-", 1)[0]
    if "-e-" in label:
        return label.split("-e-", 1)[0]
    return "?"


def rep_of(label):
    return label.rsplit("-r", 1)[-1] if "-r" in label else "0"


def summarize_group(rs):
    return {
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
        "sql_calls_per_req": med([r["per_request"]["sql_calls"] for r in rs]),
        "commit_p50": med([r["db"]["commit_ms"]["p50"] for r in rs]),
        "commit_p99": med([r["db"]["commit_ms"]["p99"] for r in rs]),
        "commit_max": med([r["db"]["commit_ms"]["max"] for r in rs]),
        "commit_over50_sum": sum(r["db"]["commit_ms"]["over50"] for r in rs),
        "commit_over200_sum": sum(r["db"]["commit_ms"]["over200"] for r in rs),
        "wal_max_mb": med([r["db"]["wal_sampled"]["max"] / 1e6 for r in rs]),
        "gw_cpu_s": med([r["gw_cpu_s"] for r in rs]),
        "rss_max_mb": med([r["db"]["rss_max_mb"] for r in rs]),
        "loop_lag_p99_ms": med([r["db"]["loop_lag_p99_ms"] for r in rs]),
        "inflight_peak": med([r["inflight_peak"] for r in rs]),
        "timeouts_sum": sum(r["timeouts"] for r in rs),
        "rows_new_sum": sum(r["accounting"]["rows_new"] for r in rs),
        "responded_total_sum": sum(r["responded_total"] for r in rs),
        "status_counts": [r["status"] for r in rs],
        "semantic_rows": med([(r.get("semantic") or {}).get("rows") for r in rs]),
        "semantic_unmatched_sum": sum(
            (r.get("semantic") or {}).get("unmatched_rows", 0) for r in rs
        ),
        "loadavg_start": [r.get("loadavg_start") for r in rs],
        "loadavg_end": [r.get("loadavg_end") for r in rs],
        "io_psi": [r.get("io_psi") for r in rs],
        "workers": [r.get("workers") for r in rs],
        "workers_reporting": [(r.get("db") or {}).get("workers_reporting") for r in rs],
        "calls_by_worker": [(r.get("db") or {}).get("calls_by_worker") for r in rs],
    }


DELTA_KEYS = {
    "all_p50": lambda r: r["all_ms"]["p50"],
    "all_p99": lambda r: r["all_ms"]["p99"],
    "ns_p50": lambda r: r["nonstream_ms"]["p50"],
    "ns_p95": lambda r: r["nonstream_ms"]["p95"],
    "stream_p50": lambda r: r["stream_ms"]["p50"],
    "ttft_p50": lambda r: r["ttft_ms"]["p50"],
    "ttft_p99": lambda r: r["ttft_ms"]["p99"],
    "commits_per_req": lambda r: r["per_request"]["commits"],
    "commit_p99": lambda r: r["db"]["commit_ms"]["p99"],
    "commit_max": lambda r: r["db"]["commit_ms"]["max"],
    "gw_cpu_s": lambda r: r["gw_cpu_s"],
    "rss_max_mb": lambda r: r["db"]["rss_max_mb"],
    "loop_lag_p99": lambda r: r["db"]["loop_lag_p99_ms"],
    "inflight_peak": lambda r: r["inflight_peak"],
}


def main():  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--group", choices=["a", "b"], required=True)
    a = ap.parse_args()
    rows = []
    for pat in a.results:
        for p in sorted(glob.glob(pat)):
            for ln in open(p):
                if ln.strip():
                    rows.append(json.loads(ln))
    rows.sort(key=lambda r: r["label"])
    print(f"CELLS {len(rows)}")
    bad = 0
    for r in rows:
        iss = gate_row(r)
        if iss:
            bad += 1
        ac = r["accounting"]
        sem = r.get("semantic") or {}
        print(
            "GATE",
            r["label"],
            "OK" if not iss else "FAIL:" + ",".join(iss),
            f"rows={ac['rows_new']} dumps={ac['dumps_new']}/{ac['rows_err_new']} "
            f"bodies={ac.get('new_err_dump_bodies_found')}/{ac.get('new_err_dump_body_refs')} "
            f"sem={sem.get('rows')}/{sem.get('unmatched_rows')} "
            f"commits/req={r['per_request']['commits']} to={r['timeouts']}",
        )
    print(f"GATE_FAIL_CELLS {bad}/{len(rows)}")
    groups = {}
    for r in rows:
        key = (
            r["profile"],
            float(r["rate_mult"]),
            float(r["measure_s"]),
            bool(r.get("noise")),
            variant_of(r["label"]),
        )
        groups.setdefault(key, []).append(r)
    summary = {"cells": len(rows), "gate_fail_cells": bad, "groups": {}, "paired": {}}
    print("\nGROUP MEDIANS")
    for key in sorted(groups):
        rs = groups[key]
        m = summarize_group(rs)
        name = f"{key[0]}-x{key[1]:g}-{key[2]:g}s-{'noise' if key[3] else 'quiet'}-{key[4]}"
        summary["groups"][name] = m
        print(
            f"{name} n={len(rs)} | all {m['all_p50']}/{m['all_p95']}/{m['all_p99']} | "
            f"ns {m['nonstream_p50']}/{m['nonstream_p95']}/{m['nonstream_p99']} | "
            f"stream {m['stream_p50']}/{m['stream_p99']} | ttft {m['ttft_p50']}/{m['ttft_p99']} | "
            f"commits/req {m['commits_per_req']} total {m['commits_total']} | "
            f"commit p99/max {m['commit_p99']}/{m['commit_max']} over50/200 {m['commit_over50_sum']}/{m['commit_over200_sum']} | "
            f"walMB {m['wal_max_mb']} cpu {m['gw_cpu_s']} rss {m['rss_max_mb']} "
            f"lag99 {m['loop_lag_p99_ms']} inflight {m['inflight_peak']} rows {m['rows_new_sum']}"
        )
    # paired by rep within same (profile,rate,measure,noise)
    print("\nPAIRED DELTAS (variant - base, same rep)")
    conds = sorted({(k[0], k[1], k[2], k[3]) for k in groups})
    for cond in conds:
        base = {}
        for r in rows:
            if (
                r["profile"],
                float(r["rate_mult"]),
                float(r["measure_s"]),
                bool(r.get("noise")),
            ) == cond and variant_of(r["label"]) == "base":
                base[rep_of(r["label"])] = r
        variants = sorted({k[4] for k in groups if k[:4] == cond and k[4] != "base"})
        for v in variants:
            deltas = []
            for r in rows:
                if (
                    (
                        r["profile"],
                        float(r["rate_mult"]),
                        float(r["measure_s"]),
                        bool(r.get("noise")),
                    )
                    == cond
                    and variant_of(r["label"]) == v
                    and rep_of(r["label"]) in base
                ):
                    b = base[rep_of(r["label"])]
                    d = {"rep": rep_of(r["label"])}
                    for k, fn in DELTA_KEYS.items():
                        x, y = fn(r), fn(b)
                        d[k] = None if x is None or y is None else round(x - y, 3)
                    deltas.append(d)
            name = f"{cond[0]}-x{cond[1]:g}-{cond[2]:g}s-{'noise' if cond[3] else 'quiet'}-{v}"
            summary["paired"][name] = deltas
            print(name, json.dumps(deltas))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
