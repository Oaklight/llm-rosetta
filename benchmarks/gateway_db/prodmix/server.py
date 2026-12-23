"""Instrumented gateway for the prodmix harness (gateway code untouched).

Builds on ../bench_server.py (statement/commit counts, worker-queue wait,
event-loop lag, noise task) and adds: per-commit wall time (count, p50/p99/max,
number over 50/200 ms), WAL size sampled every 100 ms (max/p50/p95), and
process IO counters.  Snapshot on SIGUSR1, reset on SIGUSR2.
"""

import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bench_server as B  # noqa: E402  (patches aiosqlite on import)
from llm_rosetta_gateway._vendor import aiosqlite  # noqa: E402

COMMITS = []  # (t_end, seconds)
WAL = []
_prev_commit = aiosqlite.Connection.commit


async def _timed_commit(self):
    t = time.perf_counter()
    try:
        return await _prev_commit(self)
    finally:
        COMMITS.append((t, time.perf_counter() - t))


aiosqlite.Connection.commit = _timed_commit


def _io():
    d = {}
    for ln in open("/proc/self/io"):
        k, v = ln.split(":")
        d[k] = int(v)
    return d


IO0 = [_io()]


def _wal_sampler():
    dd = os.environ.get("BENCH_DATA_DIR", "")
    p = os.path.join(dd, "gateway.db-wal")
    while True:
        try:
            WAL.append(os.path.getsize(p))
        except OSError:
            WAL.append(0)
        time.sleep(0.1)


threading.Thread(target=_wal_sampler, daemon=True).start()
_snap, _reset = B.snapshot, B.reset


def snapshot():
    s = _snap()
    c = sorted(x for _, x in COMMITS)
    w = sorted(WAL) or [0]
    io = _io()
    s["commit_ms"] = {
        "n": len(c),
        "p50": round(B._pct(c, 0.5) * 1e3, 3),
        "p99": round(B._pct(c, 0.99) * 1e3, 3),
        "max": round((c[-1] if c else 0) * 1e3, 3),
        "over50": sum(1 for x in c if x > 0.05),
        "over200": sum(1 for x in c if x > 0.2),
    }
    s["wal_sampled"] = {
        "max": w[-1],
        "p50": w[len(w) // 2],
        "p95": w[int(len(w) * 0.95)],
        "n": len(w),
    }
    s["io"] = {
        k: io[k] - IO0[0][k] for k in ("write_bytes", "read_bytes", "wchar", "rchar")
    }
    return s


def reset(*a):
    _reset(*a)
    COMMITS.clear()
    WAL.clear()
    IO0[0] = _io()


B.snapshot, B.reset = snapshot, reset
if __name__ == "__main__":
    sys.exit(B.main())
