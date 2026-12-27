#!/usr/bin/env python3
"""Candidate D cross-file orphan sweep: crash atomicity and concurrent-insert race.

Seeds a split store with referenced bodies and many orphan bodies, kills a
child mid-sweep (SIGKILL), checks referenced bodies survive and resume completes;
then deterministically interleaves a new dump insert with a sweep in progress
(keep set read before the body row exists) to test cross-file sweep atomicity.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone


def seed_split(data_dir: str, n_orphans: int, n_refs: int) -> None:
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    os.makedirs(data_dir, exist_ok=True)

    async def init() -> None:
        pm = await PersistenceManager.create(data_dir, backup=False, split_dumps=True)
        await pm.close()

    asyncio.run(init())
    gw = os.path.join(data_dir, "gateway.db")
    dp = os.path.join(data_dir, "dumps.db")
    ts = datetime.now(timezone.utc).isoformat()
    d = sqlite3.connect(dp)
    d.execute("PRAGMA journal_mode=WAL")
    blob = b"z" * 1024
    hashes = []
    rows = []
    for i in range(n_refs + n_orphans):
        h = hashlib.sha256(f"sweep-{i}".encode()).hexdigest()
        hashes.append(h)
        rows.append((h, blob, len(blob), ts))
    d.executemany(
        "INSERT INTO dump_bodies (hash, data, orig_bytes, created) VALUES (?, ?, ?, ?)",
        rows,
    )
    d.commit()
    d.close()
    c = sqlite3.connect(gw)
    c.execute("PRAGMA journal_mode=WAL")
    dumps = []
    for i in range(n_refs):
        dumps.append(
            (
                f"d{i:08d}",
                None,
                ts,
                "m0",
                "s",
                "t",
                "mock",
                500,
                "upstream",
                hashes[i],
                "err",
                "http://mock",
                None,
                None,
            )
        )
    c.executemany(
        "INSERT INTO error_dumps (id, request_log_id, timestamp, model, "
        "source_provider, target_provider, provider_name, status_code, error_phase, "
        "body_hash, response_text, upstream_url, converted_body_hash, tool_name_collisions) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        dumps,
    )
    c.commit()
    c.close()


def state(data_dir: str) -> dict:
    gw = os.path.join(data_dir, "gateway.db")
    dp = os.path.join(data_dir, "dumps.db")
    c = sqlite3.connect(gw)
    refs = {
        r[0]
        for r in c.execute(
            "SELECT body_hash FROM error_dumps WHERE body_hash IS NOT NULL"
        )
    }
    ndumps = c.execute("SELECT COUNT(*) FROM error_dumps").fetchone()[0]
    integ_gw = c.execute("PRAGMA integrity_check").fetchone()[0]
    c.close()
    d = sqlite3.connect(dp)
    bodies = {r[0] for r in d.execute("SELECT hash FROM dump_bodies")}
    integ_dp = d.execute("PRAGMA integrity_check").fetchone()[0]
    d.close()
    return {
        "dumps": ndumps,
        "refs": len(refs),
        "bodies": len(bodies),
        "referenced_bodies_present": len(refs & bodies),
        "dangling_refs": len(refs - bodies),
        "orphans": len(bodies - refs),
        "integrity_gateway": integ_gw,
        "integrity_dumps": integ_dp,
    }


async def _sweep(data_dir: str, ready_path: str | None = None) -> int:
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    pm = await PersistenceManager.create(data_dir, backup=False, split_dumps=True)
    if ready_path:
        with open(ready_path, "w") as f:
            f.write("ready\n")
    n = await pm.sweep_orphan_bodies()
    await pm.close()
    return n


def sweep_child(data_dir: str, ready_path: str) -> None:
    n = asyncio.run(_sweep(data_dir, ready_path))
    print(n, flush=True)


def crash_trial(
    workdir: str, trial: int, delay: float, n_orphans: int, n_refs: int
) -> dict:
    d = os.path.join(workdir, f"sweep-crash-{trial}")
    shutil.rmtree(d, ignore_errors=True)
    seed_split(d, n_orphans, n_refs)
    ready = os.path.join(workdir, f"ready-{trial}")
    if os.path.exists(ready):
        os.unlink(ready)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--sweep-child", d, ready],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=open(os.path.join(workdir, f"sweep-child-err-{trial}.log"), "w"),
    )
    t0 = time.time()
    while not os.path.exists(ready) and time.time() - t0 < 30 and p.poll() is None:
        time.sleep(0.002)
    if p.poll() is not None:
        res = {"trial": trial, "error": "child exited before ready", "rc": p.returncode}
        return res
    time.sleep(delay)
    killed = p.poll() is None
    if killed:
        os.kill(p.pid, signal.SIGKILL)
    p.wait(timeout=30)
    before = state(d)
    t1 = time.time()
    removed2 = asyncio.run(_sweep(d))
    resume_s = round(time.time() - t1, 3)
    after = state(d)
    return {
        "trial": trial,
        "delay_s": delay,
        "killed": killed,
        "child_rc": p.returncode,
        "before_resume": before,
        "resume_removed": removed2,
        "resume_s": resume_s,
        "after_resume": after,
    }


async def race_test(workdir: str, ordered: bool) -> dict:
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    d = os.path.join(workdir, f"sweep-race-{'ordered' if ordered else 'interleaved'}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    a = await PersistenceManager.create(d, backup=False, split_dumps=True)
    b = await PersistenceManager.create(d, backup=False, split_dumps=True)
    h = hashlib.sha256(b"race-body").hexdigest()
    data = b"race-body-data"
    if ordered:
        await a.insert_dump_body(h, data, len(data))
        await a.insert_error_dump(
            dump_id="dnew",
            request_log_id=None,
            timestamp=datetime.now(timezone.utc).isoformat(),
            model="m0",
            source_provider="s",
            target_provider="t",
            provider_name="mock",
            status_code=500,
            error_phase="upstream",
            body_hash=h,
            response_text="err",
            upstream_url="http://mock",
        )
        removed = await b.sweep_orphan_bodies()
        res = {"mode": "ordered_safe", "sweep_removed": removed}
    else:
        # Hold b's dumps lock so b's sweep reads the keep set from gateway.db
        # and then blocks before scanning/deleting in dumps.db.  A commits a
        # body and its dump row in that window.  This is the natural
        # interleaving of an insert (body commit, then dump row commit) with a
        # sweep that read its keep set before the new dump row existed.
        await b._dumps_lock.acquire()
        task = asyncio.create_task(b.sweep_orphan_bodies())
        await asyncio.sleep(0.15)
        await a.insert_dump_body(h, data, len(data))
        await a.insert_error_dump(
            dump_id="dnew",
            request_log_id=None,
            timestamp=datetime.now(timezone.utc).isoformat(),
            model="m0",
            source_provider="s",
            target_provider="t",
            provider_name="mock",
            status_code=500,
            error_phase="upstream",
            body_hash=h,
            response_text="err",
            upstream_url="http://mock",
        )
        b._dumps_lock.release()
        removed = await task
        res = {"mode": "interleaved_race", "sweep_removed": removed}
    body = await a.get_dump_body(h)
    await a.close()
    await b.close()
    st = state(d)
    res.update(
        body_present_after_sweep=body is not None,
        state=st,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-child", nargs=2, metavar=("DATA_DIR", "READY"))
    ap.add_argument("--workdir")
    ap.add_argument("--n-orphans", type=int, default=30000)
    ap.add_argument("--n-refs", type=int, default=100)
    ap.add_argument("--trials", type=int, default=4)
    a = ap.parse_args()
    if a.sweep_child:
        sweep_child(a.sweep_child[0], a.sweep_child[1])
        return
    out = {
        "mode": "d_sweep_crash_race",
        "n_orphans": a.n_orphans,
        "n_refs": a.n_refs,
        "trials": [],
    }
    # calibration: time a full sweep once
    cal_d = os.path.join(a.workdir, "sweep-calibration")
    shutil.rmtree(cal_d, ignore_errors=True)
    seed_split(cal_d, a.n_orphans, a.n_refs)
    t0 = time.time()
    removed = asyncio.run(_sweep(cal_d))
    out["calibration"] = {
        "removed": removed,
        "elapsed_s": round(time.time() - t0, 4),
        "state": state(cal_d),
    }
    print(json.dumps({"calibration": out["calibration"]}), flush=True)
    cal_s = max(0.02, out["calibration"]["elapsed_s"])
    delays = [round(cal_s * f, 3) for f in (0.1, 0.3, 0.5, 0.7)][: a.trials]
    out["delays"] = delays
    for i, delay in enumerate(delays):
        r = crash_trial(a.workdir, i, delay, a.n_orphans, a.n_refs)
        out["trials"].append(r)
        print(json.dumps(r), flush=True)
    out["race_ordered"] = asyncio.run(race_test(a.workdir, True))
    print(json.dumps(out["race_ordered"]), flush=True)
    out["race_interleaved"] = asyncio.run(race_test(a.workdir, False))
    print(json.dumps(out["race_interleaved"]), flush=True)
    with open(os.path.join(a.workdir, "d_sweep_crash_race.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
