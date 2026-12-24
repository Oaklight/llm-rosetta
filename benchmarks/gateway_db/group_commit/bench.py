"""Group-commit microbenchmark: unbatched vs write-behind request-log writes.

Open-loop arrivals at ``--rps`` for ``--secs``; 76% of requests are streams
(insert + profile + ttft + usage + response-completed profile, the 5-write
shape), the rest one insert.  A background writer inserts ``--dump-kb`` error
dumps at ``--dump-rps`` to occupy the write lock like production.

Modes: ``--flush-ms 0`` is the baseline path; > 0 is the queue.
``--kill-after S`` runs the load in a child and SIGKILLs it, then reports
rows acknowledged (add() returned) vs rows found in the DB.
Synthetic data only.  Prints one JSON line.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

from llm_rosetta_gateway.observability import (
    PersistenceManager,
    RequestLog,
    RequestLogEntry,
)


def _pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else None


def _entry(i, stream):
    return RequestLogEntry(
        id=f"b{i:08d}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        model="m",
        source_provider="s",
        target_provider="t",
        is_stream=stream,
        status_code=200,
        duration_ms=5.0,
    )


async def _one(log, i, lat, ack):
    """Time only the log calls: that is the latency the request path pays."""
    stream = random.random() < 0.76
    eid = f"b{i:08d}"
    spent = 0.0

    async def timed(coro):
        nonlocal spent
        t0 = time.perf_counter()
        await coro
        spent += time.perf_counter() - t0

    await timed(log.add(_entry(i, stream)))
    ack.append(eid)
    if stream:
        await asyncio.sleep(random.uniform(0.01, 0.05))
        await timed(
            log.update_profile(eid, {"stream_ttfb_ms": 12.0, "stream_complete": True})
        )
        await timed(log.update_ttft(eid, 12.0))
        await timed(log.update_usage(eid, 100, 20, 120))
        await timed(log.update_profile(eid, {"ttfb_ms": 12.0}))
    lat.append(spent * 1000)


async def _dumps(pm, rps, kb, stop):
    body = "x" * (kb * 1024)
    n = 0
    while not stop.is_set():
        n += 1
        async with pm._txn_lock:
            await pm._conn.execute(
                "INSERT INTO metrics(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (f"bench_dump_{n % 8}", body),
            )
            await pm._conn.commit()
        await asyncio.sleep(1.0 / rps)


async def run(args):
    pm = await PersistenceManager.create(
        args.dir, log_flush_ms=args.flush_ms, log_batch_rows=args.batch_rows
    )
    commits = 0
    orig = pm._conn.commit

    async def counted():
        nonlocal commits
        commits += 1
        return await orig()

    pm._conn.commit = counted
    log = RequestLog(pm)
    lat: list[float] = []
    ack: list[str] = []
    stop = asyncio.Event()
    dt = asyncio.create_task(_dumps(pm, args.dump_rps, args.dump_kb, stop))
    tasks = []
    start = time.perf_counter()
    i = 0
    while time.perf_counter() - start < args.secs:
        i += 1
        tasks.append(asyncio.create_task(_one(log, i, lat, ack)))
        await asyncio.sleep(random.expovariate(args.rps))
    await asyncio.gather(*tasks)
    stop.set()
    await dt
    t_flush = time.perf_counter()
    await pm.flush_log_queue()
    drain_ms = (time.perf_counter() - t_flush) * 1000
    n = await pm.count_log_entries()
    out = {
        "flush_ms": args.flush_ms,
        "rps": args.rps,
        "requests": i,
        "rows": n,
        "commits": commits,
        "commits_per_req": round(commits / max(i, 1), 3),
        "lat_p50_ms": round(statistics.median(lat), 3),
        "lat_p95_ms": round(_pct(lat, 0.95), 3),
        "lat_p99_ms": round(_pct(lat, 0.99), 3),
        "final_drain_ms": round(drain_ms, 2),
        "loadavg": os.getloadavg()[0],
    }
    await pm.close()
    return out


async def child_kill(args):
    """Run load until killed; ack ids are appended to a file as they return."""
    pm = await PersistenceManager.create(
        args.dir, log_flush_ms=args.flush_ms, log_batch_rows=args.batch_rows
    )
    log = RequestLog(pm)
    with open(os.path.join(args.dir, "acked.txt"), "a", buffering=1) as f:
        i = 0
        while True:
            i += 1
            await log.add(_entry(i, False))
            f.write(f"b{i:08d}\n")
            f.flush()
            await asyncio.sleep(random.expovariate(args.rps))


def kill_test(args):
    cmd = [
        sys.executable,
        __file__,
        "--child",
        "--dir",
        args.dir,
        "--flush-ms",
        str(args.flush_ms),
        "--rps",
        str(args.rps),
        "--batch-rows",
        str(args.batch_rows),
    ]
    p = subprocess.Popen(cmd)
    time.sleep(args.kill_after)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    acked = set(open(os.path.join(args.dir, "acked.txt")).read().split())
    con = sqlite3.connect(os.path.join(args.dir, "gateway.db"))
    rows = {r[0] for r in con.execute("SELECT id FROM request_log")}
    con.close()
    lost = acked - rows
    return {
        "flush_ms": args.flush_ms,
        "rps": args.rps,
        "acked": len(acked),
        "in_db": len(rows),
        "acked_lost": len(lost),
        "unacked_in_db": len(rows - acked),
        "bound_rows": int(args.rps * args.flush_ms / 1000 * 3) + args.batch_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    ap.add_argument("--flush-ms", type=float, default=0)
    ap.add_argument("--batch-rows", type=int, default=64)
    ap.add_argument("--rps", type=float, default=44)
    ap.add_argument("--secs", type=float, default=20)
    ap.add_argument("--dump-rps", type=float, default=2)
    ap.add_argument("--dump-kb", type=int, default=512)
    ap.add_argument("--kill-after", type=float, default=0)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    random.seed(args.seed)
    args.dir = args.dir or tempfile.mkdtemp(prefix="gc-", dir=os.environ.get("TMPDIR"))
    if args.child:
        asyncio.run(child_kill(args))
        return
    out = kill_test(args) if args.kill_after else asyncio.run(run(args))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
