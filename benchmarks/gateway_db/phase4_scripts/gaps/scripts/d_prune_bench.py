#!/usr/bin/env python3
"""Candidate D: at-cap _prune_error_dumps scan cost, base vs split.

Adapted from dumpsplit/prune_bench.py with an explicit split flag (the
archived script never passed split_dumps) and bounded scale options.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import time


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


async def dump(pm, i, h):
    await pm.insert_error_dump(
        dump_id=f"d{i:08d}",
        request_log_id=None,
        timestamp=f"2026-01-01T00:00:00.{i:06d}+00:00",
        model="m0",
        source_provider="chat_completions",
        target_provider="chat_completions",
        provider_name="mock",
        status_code=500,
        error_phase="upstream",
        body_hash=h,
        response_text="x" * 200,
        upstream_url="http://mock",
    )


async def cell(workdir, mode, cap, inserts, split):
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    path = os.path.join(workdir, f"prune-{mode}-{'split' if split else 'base'}-{cap}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    t_start = time.time()
    pm = await PersistenceManager.create(
        path, backup=False, dump_max=10**9, split_dumps=split
    )
    distinct = cap if mode == "unique" else 500
    for i in range(cap - 1):
        h = hashlib.sha256(f"{mode}{i % distinct}".encode()).hexdigest()
        await pm.insert_dump_body(h, b"b" * 1024, 3072)
        await dump(pm, i, h)
    fill_s = time.time() - t_start
    below = []
    for i in range(cap - 1, cap - 1 + 100):
        h = hashlib.sha256(f"{mode}{i % distinct}".encode()).hexdigest()
        t = time.perf_counter()
        await dump(pm, i, h)
        below.append((time.perf_counter() - t) * 1000)
    pm.dump_max = cap
    n = cap + 100
    at = []
    for i in range(n, n + inserts):
        h = hashlib.sha256(f"{mode}new{i}".encode()).hexdigest()
        await pm.insert_dump_body(h, b"b" * 1024, 3072)
        t = time.perf_counter()
        await dump(pm, i, h)
        at.append((time.perf_counter() - t) * 1000)
    rows = await pm.count_error_dumps(include_hidden=True)
    bodies_gw = (await pm._conn.execute_fetchone("SELECT COUNT(*) FROM dump_bodies"))[0]
    dumps_path = os.path.join(path, "dumps.db")
    if split and os.path.exists(dumps_path):
        r = await pm._dumps_conn.execute_fetchone("SELECT COUNT(*) FROM dump_bodies")
        bodies = r[0] if r else None
    else:
        bodies = bodies_gw
    await pm.close()
    shutil.rmtree(path, ignore_errors=True)
    return {
        "mode": mode,
        "split": split,
        "cap": cap,
        "inserts": inserts,
        "fill_s": round(fill_s, 3),
        "below_cap_p50_ms": round(pct(below, 0.5), 3),
        "below_cap_p99_ms": round(pct(below, 0.99), 3),
        "at_cap_p50_ms": round(pct(at, 0.5), 3),
        "at_cap_p99_ms": round(pct(at, 0.99), 3),
        "at_cap_max_ms": round(max(at), 3),
        "rows_after": rows,
        "bodies_after": bodies,
        "gateway_db_bodies_after": bodies_gw,
    }


async def main(a):
    out = {"mode": "d_prune_bench", "results": []}
    for split in (False, True):
        for mode in a.modes:
            r = await cell(a.workdir, mode, a.cap, a.inserts, split)
            out["results"].append(r)
            print(json.dumps(r), flush=True)
    with open(os.path.join(a.workdir, a.out), "w") as f:
        json.dump(out, f, indent=2)


ap = argparse.ArgumentParser()
ap.add_argument("--workdir", required=True)
ap.add_argument("--cap", type=int, default=10000)
ap.add_argument("--inserts", type=int, default=300)
ap.add_argument("--modes", default="unique,shared")
ap.add_argument("--out", default="d_prune_bench.json")
args = ap.parse_args()
args.modes = [m for m in args.modes.split(",") if m]
asyncio.run(main(args))
