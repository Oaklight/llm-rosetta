"""Run the gateway with DB instrumentation, for benchmarks only.

Wraps the vendored aiosqlite connection to count statements/commits and time
the worker-queue wait and execution, samples event-loop lag, and dumps JSON to
$BENCH_STATS_PATH on SIGUSR1 (live snapshot) and at exit.  Gateway code is not
modified; ``BENCH_NO_REQUEST_LOG=1`` turns the request-log write into a no-op
(control run: the cost of DB logging).
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import re as _re
import resource
import signal
import sys
import time

from llm_rosetta_gateway._vendor import aiosqlite

STATS = {
    "stmts": collections.Counter(),  # first SQL word -> count
    "commits": 0,
    "rollbacks": 0,
    "calls": 0,
    "queue_wait_s": 0.0,
    "queue_wait_max_s": 0.0,
    "exec_s": 0.0,
    "exec_by_kind": collections.defaultdict(float),
    "lag_samples": [],
    "wait_samples": [],
}

_orig_execute = aiosqlite.Connection._execute


async def _execute(self, fn, *args):
    enq = time.perf_counter()
    name = getattr(fn, "__name__", "")
    box = {}

    def wrapped(*a):
        box["start"] = time.perf_counter()
        try:
            return fn(*a)
        finally:
            box["end"] = time.perf_counter()

    wrapped.__name__ = name
    try:
        return await _orig_execute(self, wrapped, *args)
    finally:
        if "start" in box:
            w = box["start"] - enq
            x = box["end"] - box["start"]
            S = STATS
            S["calls"] += 1
            S["queue_wait_s"] += w
            S["queue_wait_max_s"] = max(S["queue_wait_max_s"], w)
            S["exec_s"] += x
            S["wait_samples"].append(w)
            kind = name
            if name in ("execute", "executemany") and args:
                kind = name + ":" + str(args[0]).split(None, 1)[0].upper()
                S["stmts"][kind] += 1
            else:
                S["stmts"][name] += 1
            S["exec_by_kind"][kind] += x


aiosqlite.Connection._execute = _execute

BYSQL = collections.defaultdict(lambda: [0, 0.0])  # sig -> [count, wall seconds]


def _wrap_public(name):
    orig = getattr(aiosqlite.Connection, name)

    async def f(self, sql, *a, **k):
        sig = _re.sub(r"\s+", " ", str(sql)).strip()[:90]
        t = time.perf_counter()
        try:
            return await orig(self, sql, *a, **k)
        finally:
            e = BYSQL[name + ": " + sig]
            e[0] += 1
            e[1] += time.perf_counter() - t

    setattr(aiosqlite.Connection, name, f)


for _n in (
    "execute",
    "executemany",
    "execute_fetchall",
    "execute_fetchone",
    "execute_insert",
):
    _wrap_public(_n)
_oc, _or = aiosqlite.Connection.commit, aiosqlite.Connection.rollback


async def _commit(self):
    STATS["commits"] += 1
    return await _oc(self)


async def _rollback(self):
    STATS["rollbacks"] += 1
    return await _or(self)


aiosqlite.Connection.commit = _commit
aiosqlite.Connection.rollback = _rollback


def _pct(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def snapshot() -> dict:
    S = STATS
    data_dir = os.environ.get("BENCH_DATA_DIR", "")
    wal = 0
    for n in os.listdir(data_dir) if data_dir else []:
        if n.endswith("-wal"):
            wal = max(wal, os.path.getsize(os.path.join(data_dir, n)))
    return {
        "stmts": dict(S["stmts"]),
        "commits": S["commits"],
        "rollbacks": S["rollbacks"],
        "calls": S["calls"],
        "queue_wait_total_s": S["queue_wait_s"],
        "queue_wait_p50_ms": _pct(S["wait_samples"], 0.5) * 1e3,
        "queue_wait_p99_ms": _pct(S["wait_samples"], 0.99) * 1e3,
        "queue_wait_max_ms": S["queue_wait_max_s"] * 1e3,
        "exec_total_s": S["exec_s"],
        "exec_by_kind_s": dict(S["exec_by_kind"]),
        "loop_lag_p50_ms": _pct(S["lag_samples"], 0.5) * 1e3,
        "loop_lag_p99_ms": _pct(S["lag_samples"], 0.99) * 1e3,
        "loop_lag_max_ms": max(S["lag_samples"] or [0]) * 1e3,
        "rss_max_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "wal_bytes": wal,
        "cpu_s": sum(os.times()[:2]),
        "by_sql": {
            k: {"n": v[0], "wall_ms": round(v[1] * 1e3, 1)}
            for k, v in sorted(BYSQL.items(), key=lambda kv: -kv[1][1])[:25]
        },
    }


def dump(*_):
    path = os.environ.get("BENCH_STATS_PATH")
    if path:
        with open(path, "w") as f:
            json.dump(snapshot(), f, indent=1)


def reset(*_):
    S = STATS
    S["stmts"].clear()
    S["exec_by_kind"].clear()
    S["lag_samples"].clear()
    S["wait_samples"].clear()
    BYSQL.clear()
    S["commits"] = S["rollbacks"] = S["calls"] = 0
    S["queue_wait_s"] = S["queue_wait_max_s"] = S["exec_s"] = 0.0


async def _lag_sampler():
    while True:
        t = time.perf_counter()
        await asyncio.sleep(0.01)
        STATS["lag_samples"].append(max(0.0, time.perf_counter() - t - 0.01))
        if len(STATS["lag_samples"]) > 200000:
            del STATS["lag_samples"][:100000]


async def _noise(app):
    """Dashboard polling + maintenance through the app's own store, as the admin panel does."""
    await asyncio.sleep(1.0)
    pm = app.persistence
    n = 0
    while True:
        try:
            await pm.query_log_entries(limit=50, offset=0)
            await pm.query_usage_groups()
            await pm.query_usage_by_model()
            await pm.query_rolling_24h_tokens()
            if n % 10 == 0:  # maintenance-ish: heavier aggregate + WAL checkpoint
                await pm.aggregate_daily_activity_from_log()
                await pm._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except Exception as exc:  # noqa: BLE001
            print("noise error:", exc, file=sys.stderr)
        n += 1
        await asyncio.sleep(0.25)


def main() -> int:
    if os.environ.get("BENCH_NO_REQUEST_LOG") == "1":
        from llm_rosetta_gateway.observability import request_log as rl

        async def _noop(self, entry):
            return None

        rl.RequestLog.add = _noop
    signal.signal(signal.SIGUSR1, dump)
    signal.signal(signal.SIGUSR2, reset)
    import atexit

    atexit.register(dump)
    from llm_rosetta_gateway.cli import serve_main

    # Start the lag sampler once the server loop exists.
    import llm_rosetta_gateway.app as _app

    _orig_create = _app.create_app

    async def create(*a, **k):
        app = await _orig_create(*a, **k)
        asyncio.get_running_loop().create_task(_lag_sampler())
        if os.environ.get("BENCH_NOISE") == "1":
            asyncio.get_running_loop().create_task(_noise(app))
        return app

    _app.create_app = create
    return serve_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
