"""At-cap ``_prune_error_dumps`` cost (baseline code, no split).

At ``dump_max`` every ``insert_error_dump`` deletes the oldest rows and then
runs ``DELETE FROM dump_bodies WHERE hash NOT IN (SELECT ... UNION SELECT ...)``.
This measures that insert's latency below the cap and at the cap, with bodies
unique per dump and bodies shared by many dumps.  Blobs are 1 KiB: the scan
reads ``error_dumps`` and the ``dump_bodies`` hash index, not the blob pages.

  python prune_bench.py WORKDIR [--cap 10000] [--inserts 300]
"""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import time

from llm_rosetta_gateway.observability.persistence import PersistenceManager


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


async def cell(workdir, mode, cap, inserts):
    path = os.path.join(workdir, mode)
    shutil.rmtree(path, ignore_errors=True)
    # fill to just under the cap with the prune disabled by a huge cap
    pm = await PersistenceManager.create(path, backup=False, dump_max=10**9)
    distinct = cap if mode == "unique" else 500
    for i in range(cap - 1):
        h = hashlib.sha256(f"{mode}{i % distinct}".encode()).hexdigest()
        await pm.insert_dump_body(h, b"b" * 1024, 3072)
        await dump(pm, i, h)
    below = []
    for i in range(cap - 1, cap - 1 + 100):  # still counted against a huge cap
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
    bodies = (await pm._conn.execute_fetchone("SELECT COUNT(*) FROM dump_bodies"))[0]
    await pm.close()
    shutil.rmtree(path, ignore_errors=True)
    return {
        "mode": mode,
        "cap": cap,
        "below_cap_p50_ms": pct(below, 0.5),
        "at_cap_p50_ms": pct(at, 0.5),
        "at_cap_p99_ms": pct(at, 0.99),
        "rows_after": rows,
        "bodies_after": bodies,
    }


async def main(a):
    for mode in ("unique", "shared"):
        print(json.dumps(await cell(a.workdir, mode, a.cap, a.inserts)))


ap = argparse.ArgumentParser()
ap.add_argument("workdir")
ap.add_argument("--cap", type=int, default=10000)
ap.add_argument("--inserts", type=int, default=300)
asyncio.run(main(ap.parse_args()))
