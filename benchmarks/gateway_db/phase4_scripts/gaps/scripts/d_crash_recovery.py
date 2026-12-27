#!/usr/bin/env python3
"""Candidate D crash/kill recovery at the persistence/prototype level.

Parent spawns a child that writes request-log rows, profile/ttft/usage
write-backs and error-dump bodies/dump rows, records each acknowledged
operation in an ack file after the method returned (i.e. after commit), then
SIGKILLs the child during active writes.  Parent reopens both databases,
checks integrity, acknowledged-row loss, dangling references and orphan
bodies, and optionally runs the cross-file orphan sweep.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone

ARCH = "2026-12-27T00:00:00"


def _entry(rid: str, i: int) -> dict:
    return {
        "id": rid,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "m0",
        "source_provider": "chat_completions",
        "target_provider": "chat_completions",
        "is_stream": True,
        "status_code": 200,
        "duration_ms": 10.0 + i % 7,
        "ttft_ms": None,
    }


async def child(data_dir: str, ack_path: str, split: bool) -> None:
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    pm = await PersistenceManager.create(
        data_dir,
        backup=False,
        split_dumps=split,
        success_max=1_000_000,
        dump_max=1_000_000,
        ops_info_max=100_000,
        ops_warn_max=100_000,
    )
    ack = open(ack_path, "a", encoding="utf-8", buffering=1)

    def emit(line: str) -> None:
        ack.write(line + "\n")
        ack.flush()

    i = 0
    while True:
        rid = f"r{i:08d}"
        await pm.insert_log_entries([_entry(rid, i)])
        emit(f"row {rid}")
        await pm.update_entry_profile(
            rid, {"stream_ttfb_ms": float(i), "stream_complete": True}
        )
        emit(f"prof {rid} {i}")
        await pm.update_entry_ttft(rid, i + 0.5)
        emit(f"ttft {rid} {i}")
        await pm.update_entry_usage(
            rid, input_tokens=i, output_tokens=2, total_tokens=i + 2
        )
        emit(f"usage {rid} {i}")
        if i % 3 == 0:
            h = hashlib.sha256(f"body-{i}".encode()).hexdigest()
            data = (f"body-{i}-".encode()) * (64 + (i % 16))
            await pm.insert_dump_body(h, data, len(data))
            emit(f"body {h}")
            await pm.insert_error_dump(
                dump_id=f"d{i:08d}",
                request_log_id=rid,
                timestamp=datetime.now(timezone.utc).isoformat(),
                model="m0",
                source_provider="chat_completions",
                target_provider="chat_completions",
                provider_name="mock",
                status_code=500,
                error_phase="upstream",
                body_hash=h,
                response_text="err",
                upstream_url="http://mock",
            )
            emit(f"dump d{i:08d} {h}")
        i += 1


def _read_ack(path: str) -> dict:
    out = {
        "rows": set(),
        "prof": {},
        "ttft": {},
        "usage": {},
        "bodies": set(),
        "dumps": {},
        "lines": 0,
        "bad_lines": 0,
    }
    if not os.path.exists(path):
        return out
    raw = open(path, "rb").read()
    parts = raw.split(b"\n")
    complete = parts[:-1] if raw and not raw.endswith(b"\n") else parts
    for b in complete:
        if not b:
            continue
        out["lines"] += 1
        try:
            cols = b.decode("utf-8").split()
            kind = cols[0]
            if kind == "row":
                out["rows"].add(cols[1])
            elif kind == "prof":
                out["prof"][cols[1]] = int(cols[2])
            elif kind == "ttft":
                out["ttft"][cols[1]] = int(cols[2])
            elif kind == "usage":
                out["usage"][cols[1]] = int(cols[2])
            elif kind == "body":
                out["bodies"].add(cols[1])
            elif kind == "dump":
                out["dumps"][cols[1]] = cols[2]
        except Exception:
            out["bad_lines"] += 1
    return out


def _integrity(path: str) -> str:
    if not os.path.exists(path):
        return "absent"
    try:
        c = sqlite3.connect(path)
        r = c.execute("PRAGMA integrity_check").fetchone()
        c.execute("PRAGMA foreign_key_check").fetchall()
        c.close()
        return r[0] if r else "none"
    except Exception as exc:  # noqa: BLE001
        return f"error:{exc}"


def inspect(data_dir: str, split: bool, ack: dict, do_sweep: bool) -> dict:
    gw = os.path.join(data_dir, "gateway.db")
    dp = os.path.join(data_dir, "dumps.db")
    integ_gw = _integrity(gw)
    integ_dp = _integrity(dp) if split else None
    c = sqlite3.connect(gw)
    rows = {r[0] for r in c.execute("SELECT id FROM request_log")}
    prof = {
        r[0]: (json.loads(r[1]) if r[1] else None)
        for r in c.execute("SELECT id, profile FROM request_log")
    }
    ttft = {r[0]: r[1] for r in c.execute("SELECT id, ttft_ms FROM request_log")}
    usage = {r[0]: r[1] for r in c.execute("SELECT id, total_tokens FROM request_log")}
    dumps = {r[0]: r[1] for r in c.execute("SELECT id, body_hash FROM error_dumps")}
    all_dump_rows = c.execute("SELECT COUNT(*) FROM error_dumps").fetchone()[0]
    gw_bodies = {r[0] for r in c.execute("SELECT hash FROM dump_bodies")}
    c.close()
    if split:
        if os.path.exists(dp):
            d = sqlite3.connect(dp)
            store_bodies = {r[0] for r in d.execute("SELECT hash FROM dump_bodies")}
            d.close()
        else:
            store_bodies = set()
    else:
        store_bodies = gw_bodies
    referenced = {h for h in dumps.values() if h is not None}
    missing_rows = sorted(ack["rows"] - rows)
    missing_prof = []
    for rid, i in ack["prof"].items():
        p = prof.get(rid)
        if not isinstance(p, dict) or p.get("stream_ttfb_ms") != float(i):
            missing_prof.append(rid)
    missing_ttft = [r for r, i in ack["ttft"].items() if ttft.get(r) != i + 0.5]
    missing_usage = [r for r, i in ack["usage"].items() if usage.get(r) != i + 2]
    missing_bodies = sorted(ack["bodies"] - store_bodies)
    missing_dumps = sorted(set(ack["dumps"]) - set(dumps))
    dangling = sorted(referenced - store_bodies)
    orphan = sorted(store_bodies - referenced)
    res = {
        "data_dir": data_dir,
        "split": split,
        "integrity_gateway": integ_gw,
        "integrity_dumps": integ_dp,
        "gateway_db_bytes": os.path.getsize(gw) if os.path.exists(gw) else 0,
        "dumps_db_bytes": os.path.getsize(dp) if os.path.exists(dp) else 0,
        "gateway_db_wal_bytes": os.path.getsize(gw + "-wal")
        if os.path.exists(gw + "-wal")
        else 0,
        "dumps_db_wal_bytes": os.path.getsize(dp + "-wal")
        if os.path.exists(dp + "-wal")
        else 0,
        "gateway_db_dump_bodies_rows": len(gw_bodies),
        "store_dump_bodies_rows": len(store_bodies),
        "request_log_rows": len(rows),
        "error_dumps_rows": all_dump_rows,
        "acked": {
            "rows": len(ack["rows"]),
            "prof": len(ack["prof"]),
            "ttft": len(ack["ttft"]),
            "usage": len(ack["usage"]),
            "bodies": len(ack["bodies"]),
            "dumps": len(ack["dumps"]),
            "lines": ack["lines"],
            "bad_lines": ack["bad_lines"],
        },
        "missing_acked_rows": len(missing_rows),
        "missing_acked_prof": len(missing_prof),
        "missing_acked_ttft": len(missing_ttft),
        "missing_acked_usage": len(missing_usage),
        "missing_acked_bodies": len(missing_bodies),
        "missing_acked_dumps": len(missing_dumps),
        "dangling_dump_body_refs": len(dangling),
        "orphan_body_rows": len(orphan),
        "unacked_rows_present": len(rows - ack["rows"]),
        "unacked_dumps_present": len(set(dumps) - set(ack["dumps"])),
    }
    if do_sweep and split:
        from llm_rosetta_gateway.observability.persistence import PersistenceManager

        async def sweep():
            pm = await PersistenceManager.create(
                data_dir, backup=False, split_dumps=True
            )
            n = await pm.sweep_orphan_bodies()
            await pm.close()
            return n

        res["sweep_removed"] = asyncio.run(sweep())
        d = sqlite3.connect(dp)
        after_bodies = {r[0] for r in d.execute("SELECT hash FROM dump_bodies")}
        d.close()
        c = sqlite3.connect(gw)
        after_refs = {
            r[0]
            for r in c.execute(
                "SELECT body_hash FROM error_dumps WHERE body_hash IS NOT NULL"
            )
        }
        c.close()
        res["after_sweep_bodies"] = len(after_bodies)
        res["after_sweep_orphans"] = len(after_bodies - after_refs)
        res["after_sweep_dangling"] = len(after_refs - after_bodies)
    return res


def run_trial(
    workdir: str, split: bool, trial: int, target_acks: int, delay: float
) -> dict:
    d = os.path.join(workdir, f"crash-{'split' if split else 'base'}-{trial}")
    import shutil

    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    ack_path = os.path.join(workdir, f"ack-{'split' if split else 'base'}-{trial}.log")
    if os.path.exists(ack_path):
        os.unlink(ack_path)
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.Popen(
        [
            sys.executable,
            os.path.abspath(__file__),
            "--child",
            d,
            ack_path,
            "1" if split else "0",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=open(
            os.path.join(
                workdir, f"child-err-{'split' if split else 'base'}-{trial}.log"
            ),
            "w",
        ),
    )
    t0 = time.time()
    killed_after_acks = 0
    try:
        while time.time() - t0 < 90:
            if p.poll() is not None:
                break
            if os.path.exists(ack_path):
                # cheap line count via size: each line ~ 15-25 bytes
                try:
                    with open(ack_path, "rb") as f:
                        n = f.read().count(b"\n")
                except OSError:
                    n = 0
                if n >= target_acks:
                    killed_after_acks = n
                    time.sleep(delay)
                    os.kill(p.pid, signal.SIGKILL)
                    break
            time.sleep(0.005)
        else:
            os.kill(p.pid, signal.SIGKILL)
        p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    ack = _read_ack(ack_path)
    res = inspect(d, split, ack, do_sweep=True)
    res.update(
        trial=trial,
        killed_after_acks=killed_after_acks,
        delay_s=delay,
        child_rc=p.returncode,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=3, metavar=("DATA_DIR", "ACK_PATH", "SPLIT"))
    ap.add_argument("--workdir")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--base-trials", type=int, default=2)
    ap.add_argument("--target-acks", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.child:
        data_dir, ack_path, split = a.child
        asyncio.run(child(data_dir, ack_path, split == "1"))
        return
    out = {"mode": "d_crash_recovery", "trials": []}
    for t in range(a.trials):
        delay = [0.0, 0.02, 0.05, 0.1, 0.2][t % 5]
        r = run_trial(a.workdir, True, t, a.target_acks, delay)
        out["trials"].append(r)
        print(json.dumps(r), flush=True)
    for t in range(a.base_trials):
        delay = [0.0, 0.05][t % 2]
        r = run_trial(a.workdir, False, t, a.target_acks, delay)
        out["trials"].append(r)
        print(json.dumps(r), flush=True)
    with open(os.path.join(a.workdir, "d_crash_recovery.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
