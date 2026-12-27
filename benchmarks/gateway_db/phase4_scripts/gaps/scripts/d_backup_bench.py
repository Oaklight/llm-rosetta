#!/usr/bin/env python3
"""Candidate D: measure _create_backup on a prodmix template, base vs split."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import time


async def run(a) -> dict:
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    data_dir = os.path.join(a.workdir, f"backup-{a.label}")
    shutil.rmtree(data_dir, ignore_errors=True)
    os.makedirs(data_dir, exist_ok=True)
    # copy template data dir files (hardlink/reflink if possible via shutil.copy)
    for f in os.listdir(a.template):
        if f.startswith(("gateway.db", "keys.db", "dumps.db")) and not f.endswith(
            ("-wal", "-shm")
        ):
            shutil.copy2(os.path.join(a.template, f), os.path.join(data_dir, f))
    os.sync()
    pm = await PersistenceManager.create(data_dir, backup=False, split_dumps=a.split)
    src_sizes = {
        f: os.path.getsize(os.path.join(data_dir, f))
        for f in sorted(os.listdir(data_dir))
        if f.endswith(".db")
    }
    t0 = time.time()
    await pm._create_backup()
    elapsed = round(time.time() - t0, 3)
    bdir = os.path.join(data_dir, "backups")
    backups = []
    for f in sorted(os.listdir(bdir)):
        p = os.path.join(bdir, f)
        info = {"name": f, "bytes": os.path.getsize(p)}
        try:
            c = sqlite3.connect(p)
            tables = {
                r[0]
                for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            info["dump_bodies_rows"] = (
                c.execute("SELECT COUNT(*) FROM dump_bodies").fetchone()[0]
                if "dump_bodies" in tables
                else None
            )
            info["integrity"] = c.execute("PRAGMA integrity_check").fetchone()[0]
            c.close()
        except Exception as exc:  # noqa: BLE001
            info["error"] = str(exc)
        backups.append(info)
    await pm.close()
    return {
        "label": a.label,
        "split": a.split,
        "source_sizes": src_sizes,
        "backup_elapsed_s": elapsed,
        "backup_files": backups,
        "dumps_db_backed_up": any("dumps" in x["name"] for x in backups),
        "total_source_bytes": sum(src_sizes.values()),
        "total_backup_bytes": sum(x["bytes"] for x in backups),
    }


ap = argparse.ArgumentParser()
ap.add_argument("--workdir", required=True)
ap.add_argument("--template", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--split", action="store_true")
a = ap.parse_args()
r = asyncio.run(run(a))
print(json.dumps(r), flush=True)
with open(os.path.join(a.workdir, f"d_backup_{a.label}.json"), "w") as f:
    json.dump(r, f, indent=2)
