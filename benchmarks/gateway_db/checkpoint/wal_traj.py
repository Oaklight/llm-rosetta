"""WAL size trajectory across load phases, inline autocheckpoint vs CheckpointPolicy.

Phases: sustained writes -> writes with a held read snapshot -> released, writes
-> idle.  Prints one JSON line per phase: physical WAL bytes (max/end),
policy events (passive/truncate/blocked, last log/checkpointed frames),
commit p99/max.  Usage: wal_traj.py {inline|policy} DIR [--threshold-mb 16]
"""

import argparse
import asyncio
import json
import os
import random
import sqlite3
import threading
import time

from llm_rosetta_gateway.observability.persistence.checkpoint import CheckpointPolicy

PHASES = [
    ("sustained", 20, False),
    ("held_reader", 20, True),
    ("released", 10, False),
    ("idle", 10, None),
]


def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, int(q * len(a)))] if a else 0.0


async def main():  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["inline", "policy"])
    ap.add_argument("dir")
    ap.add_argument("--threshold-mb", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    path = os.path.join(a.dir, f"t_{a.variant}.db")
    for s in ("", "-wal", "-shm"):
        try:
            os.remove(path + s)
        except FileNotFoundError:
            pass
    w = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    w.execute("PRAGMA journal_mode=WAL")
    w.execute("PRAGMA synchronous=NORMAL")
    w.execute("CREATE TABLE b(id INTEGER PRIMARY KEY, body BLOB)")
    w.execute("CREATE TABLE r(id INTEGER PRIMARY KEY, x TEXT)")
    thr = a.threshold_mb << 20
    ckpt = pol = None
    if a.variant == "policy":
        w.execute("PRAGMA wal_autocheckpoint=0")
        w.execute(f"PRAGMA journal_size_limit={thr}")
        ckpt = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        ckpt.execute("PRAGMA busy_timeout=0")
        writing = threading.Event()

        async def run(mode):
            return await asyncio.to_thread(
                lambda: ckpt.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()
            )

        pol = CheckpointPolicy(
            run,
            path + "-wal",
            idle=lambda: not writing.is_set(),
            threshold_bytes=thr,
            hard_cap_bytes=4 * thr,
            record_events=True,
        )
    wal = lambda: os.path.getsize(path + "-wal") if os.path.exists(path + "-wal") else 0  # noqa: E731
    state = {"lat": [], "walmax": 0, "stop": False}

    async def sampler():
        while not state["stop"]:
            state["walmax"] = max(state["walmax"], wal())
            if pol:
                await pol.step()
            await asyncio.sleep(0.1 if pol else 0.1)

    task = asyncio.create_task(sampler())
    rnd = random.Random(a.seed)
    reader = None
    for name, secs, hold in PHASES:
        if hold is True:
            reader = sqlite3.connect(path, isolation_level=None)
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM r").fetchone()
        elif reader is not None:
            reader.execute("COMMIT")
            reader.close()
            reader = None
        state["lat"], state["walmax"] = [], 0
        ev0 = len(pol.stats.events) if pol else 0
        end = time.monotonic() + secs
        while time.monotonic() < end:
            if hold is None:
                await asyncio.sleep(0.1)
                continue
            big = rnd.random() < 0.1
            t = time.perf_counter()
            if pol:
                writing.set()

            def commit():
                w.execute("BEGIN")
                w.execute("INSERT INTO r(x) VALUES (?)", ("x" * 200,))
                if big:
                    sz = min(5_400_000, int(rnd.lognormvariate(11.6, 1.2)))
                    w.execute("INSERT INTO b(body) VALUES (?)", (rnd.randbytes(sz),))
                w.execute("COMMIT")

            await asyncio.to_thread(commit)
            if pol:
                writing.clear()
            state["lat"].append(time.perf_counter() - t)
            await asyncio.sleep(0.01)
        ev = pol.stats.events[ev0:] if pol else []
        last = next(((e[2], e[3]) for e in reversed(ev) if e[1] == "PASSIVE"), None)
        print(
            json.dumps(
                dict(
                    variant=a.variant,
                    phase=name,
                    commits=len(state["lat"]),
                    commit_p99_ms=pct(state["lat"], 0.99) * 1e3,
                    commit_max_ms=max(state["lat"], default=0) * 1e3,
                    wal_max_mb=state["walmax"] / 1e6,
                    wal_end_mb=wal() / 1e6,
                    passive=sum(e[1] == "PASSIVE" for e in ev),
                    truncate=sum(e[1] == "TRUNCATE" for e in ev),
                    last_passive_wal_mb_unckpt_frames=(last[0] / 1e6, last[1])
                    if last
                    else None,
                    ckpt_max_ms=max((e[4] for e in ev), default=0) * 1e3,
                )
            ),
            flush=True,
        )
    state["stop"] = True
    await task
    w.close()


asyncio.run(main())
