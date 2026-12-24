"""Persistence-layer microbenchmark for the dump_bodies split (candidate D).

One event loop, like the gateway: an open-loop request_log writer, an
open-loop error-dump writer (log-normal body sizes, incompressible bytes), a
dashboard reader and the periodic WAL checkpoint.  Synthetic data only.

  python bench.py prefill DATA_DIR [--bodies 2600] [--rows 181000]
  python bench.py run DATA_DIR --label base --seconds 30 --log-rps 15 --dump-rps 0.5
Prints one JSON line.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import time

from llm_rosetta_gateway.observability.persistence import PersistenceManager


def body_size(rng, p50=112_000, p99=2_000_000, cap=5_400_000):
    sigma = math.log(p99 / p50) / 2.326
    return int(min(cap, rng.lognormvariate(math.log(p50), sigma)))


def entry(i, ts):
    return {
        "id": f"r{ts}{i:08d}",
        "timestamp": ts,
        "model": f"m{i % 8}",
        "source_provider": "chat_completions",
        "target_provider": "chat_completions",
        "is_stream": bool(i % 2),
        "status_code": 200,
        "duration_ms": 12.5,
        "api_key_label": f"k{i % 32}",
        "input_tokens": 1000,
        "output_tokens": 300,
        "total_tokens": 1300,
        "model_type": "llm",
        "request_id": f"q{i}",
    }


async def prefill(a):
    rng = random.Random(1)
    pm = await PersistenceManager.create(a.data_dir, backup=False, split_dumps=a.split)
    for j in range(0, a.rows, 1000):
        await pm.insert_log_entries(
            [
                entry(
                    j + k,
                    f"2026-01-{1 + (j + k) % 28:02d}T00:{(j + k) // 60 % 60:02d}:{(j + k) % 60:02d}.000+00:00",
                )
                for k in range(1000)
            ]
        )
    for i in range(a.bodies):
        data = os.urandom(body_size(rng))
        h = hashlib.sha256(data).hexdigest()
        await pm.insert_dump_body(h, data, len(data) * 3)
        await pm.insert_error_dump(
            dump_id=f"d{i}",
            request_log_id=None,
            timestamp=f"2026-01-01T00:00:{i % 60:02d}.{i:06d}+00:00",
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
    await pm.wal_checkpoint()
    await pm.close()


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


async def run(a):  # noqa: C901
    rng = random.Random(a.seed)
    # prune cap above the prefill so only the scan cost, not deletion, is measured
    pm = await PersistenceManager.create(
        a.data_dir, backup=False, dump_max=10_000_000, success_max=10_000_000
    )
    pm.start_wal_task()
    lat, dlat, rlat, wal_max, ck = [], [], [], [0], []
    ev = []  # (kind, start_s, end_s) relative to run start
    base_t = time.perf_counter()
    io = []
    stop = time.monotonic() + a.seconds
    n = [0]

    async def one_log(i):
        t = time.perf_counter()
        await pm.insert_log_entries([entry(i, "2026-12-01T00:00:00.000+00:00")])
        lat.append((time.perf_counter() - t) * 1000)
        if lat[-1] > 100:
            ev.append(("log", t - base_t, time.perf_counter() - base_t))

    async def open_loop(rate, fn):
        nxt = time.monotonic()
        tasks = []
        while time.monotonic() < stop:
            nxt += rng.expovariate(rate)
            await asyncio.sleep(max(0, nxt - time.monotonic()))
            n[0] += 1
            tasks.append(asyncio.create_task(fn(n[0])))
        await asyncio.gather(*tasks)

    async def one_dump(i):
        data = os.urandom(body_size(rng))
        h = hashlib.sha256(data).hexdigest()
        t = time.perf_counter()
        await pm.insert_dump_body(h, data, len(data) * 3)
        await pm.insert_error_dump(
            dump_id=f"n{a.label}{i}",
            request_log_id=None,
            timestamp="2026-12-01T00:00:00.000000+00:00",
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
        dlat.append((time.perf_counter() - t) * 1000)
        ev.append(("dump", t - base_t, time.perf_counter() - base_t))

    async def reader():
        while time.monotonic() < stop:
            t = time.perf_counter()
            await pm.query_log_entries(limit=50)
            await pm.query_error_dumps(limit=20)
            rlat.append((time.perf_counter() - t) * 1000)
            ev.append(("read", t - base_t, time.perf_counter() - base_t))
            await asyncio.sleep(0.25)

    async def walwatch():
        while time.monotonic() < stop:
            wal_max[0] = max(wal_max[0], pm.wal_size())
            await asyncio.sleep(0.05)

    def cpu():
        with open("/proc/stat") as f:
            v = f.readline().split()[1:]
        return 0, int(v[4]), sum(map(int, v))

    def psi_total():
        # cumulative "some" io stall, microseconds (-1 when PSI is off)
        try:
            with open("/proc/pressure/io") as f:
                return int(f.readline().split()[4].split("=")[1])
        except OSError:
            return 0

    async def iosample():
        prev = cpu()
        prev_psi = psi_total()
        while time.monotonic() < stop:
            await asyncio.sleep(0.5)
            cur = cpu()
            d = max(1, cur[2] - prev[2])
            psi = psi_total()
            io.append(
                (
                    round(time.perf_counter() - base_t, 2),
                    round((cur[1] - prev[1]) / d, 4),
                    (psi - prev_psi) / 1000,
                )
            )
            prev = cur
            prev_psi = psi

    async def ckpt():
        while time.monotonic() < stop:
            await asyncio.sleep(a.ckpt_every)
            t = time.perf_counter()
            await pm.wal_checkpoint()
            ck.append((time.perf_counter() - t) * 1000)
            ev.append(("ckpt", t - base_t, time.perf_counter() - base_t))

    t0 = time.perf_counter()
    await asyncio.gather(
        open_loop(a.log_rps, one_log),
        open_loop(a.dump_rps, one_dump) if a.dump_rps else asyncio.sleep(0),
        reader(),
        walwatch(),
        ckpt(),
        iosample(),
    )
    wall = time.perf_counter() - t0
    # accounting: exact equality between what was written and what is stored
    cnt = await pm.count_error_dumps(include_hidden=True)
    await pm.close()
    files = {
        f: os.path.getsize(os.path.join(a.data_dir, f))
        for f in os.listdir(a.data_dir)
        if f.endswith(".db")
    }
    if a.events:
        with open(a.events, "w") as f:
            json.dump(
                {
                    "ev": [e for e in ev if e[0] != "read" or e[2] - e[1] > 0.05],
                    "io": io,
                },
                f,
            )
    print(
        json.dumps(
            {
                "label": a.label,
                "seconds": round(wall, 1),
                "log_rps": a.log_rps,
                "dump_rps": a.dump_rps,
                "log_n": len(lat),
                "log_p50": pct(lat, 0.5),
                "log_p95": pct(lat, 0.95),
                "log_p99": pct(lat, 0.99),
                "log_max": max(lat),
                "dump_n": len(dlat),
                "dump_p50": pct(dlat, 0.5),
                "dump_p99": pct(dlat, 0.99),
                "read_p50": pct(rlat, 0.5),
                "read_p99": pct(rlat, 0.99),
                "wal_max_mb": round(wal_max[0] / 2**20, 1),
                "ckpt_n": len(ck),
                "ckpt_p50_ms": pct(ck, 0.5),
                "ckpt_max_ms": max(ck) if ck else None,
                "error_dumps": cnt,
                "db_bytes": files,
            }
        )
    )


ap = argparse.ArgumentParser()
sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("prefill")
p.add_argument("data_dir")
p.add_argument("--bodies", type=int, default=2600)
p.add_argument("--split", action="store_true")
p.add_argument("--rows", type=int, default=181000)
r = sp.add_parser("run")
r.add_argument("data_dir")
r.add_argument("--label", default="base")
r.add_argument("--seconds", type=float, default=30)
r.add_argument("--log-rps", type=float, default=15)
r.add_argument("--dump-rps", type=float, default=0.5)
r.add_argument("--split", action="store_true")
r.add_argument("--events", default="")
r.add_argument("--seed", type=int, default=1)
r.add_argument("--ckpt-every", type=float, default=5)
a = ap.parse_args()
asyncio.run(prefill(a) if a.cmd == "prefill" else run(a))
