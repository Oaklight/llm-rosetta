"""One-off cost of the first rollup backfill, and the writer stall while it runs.

Usage: python bench_backfill.py TEMPLATE_DIR SCRATCH_DIR [--chunk-hours 24]
Copies the prodmix template (never touches it), then runs
``refresh_usage_rollup`` while a request-path insert loop (5 rows / 20 ms)
records its latency.  Prints one JSON line.  Synthetic data only.
"""

import argparse
import asyncio
import json
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


async def main(a):
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    work = Path(a.scratch) / "backfill-cell"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(a.template, work)
    pm = await PersistenceManager.create(
        str(work), backup=False, success_max=10_000_000
    )
    rows = (await pm._conn.execute_fetchall("SELECT COUNT(*) FROM request_log"))[0][0]
    lat: list[float] = []
    done = asyncio.Event()

    async def writer():
        i = 0
        while not done.is_set():
            t0 = time.perf_counter()
            await pm.insert_log_entries(
                [
                    {
                        "id": f"bf{i}_{j}",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "model": "m1",
                        "source_provider": "chat_completions",
                        "target_provider": "messages",
                        "is_stream": True,
                        "status_code": 200,
                        "duration_ms": 1.0,
                        "api_key_label": "k1",
                        "api_key_bucket": "b1",
                        "input_tokens": 1,
                        "output_tokens": 1,
                        "total_tokens": 2,
                        "model_type": "llm",
                    }
                    for j in range(5)
                ]
            )
            lat.append((time.perf_counter() - t0) * 1000)
            i += 1
            await asyncio.sleep(0.02)

    base_task = asyncio.create_task(writer())
    await asyncio.sleep(3)
    baseline = list(lat)
    lat.clear()
    t = time.perf_counter()
    hours = await pm.refresh_usage_rollup(chunk_hours=a.chunk_hours)
    dur = time.perf_counter() - t
    during = list(lat)
    done.set()
    await base_task
    bad = await pm.check_usage_rollup()
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(len(xs) * p))] if xs else None  # noqa: E731
    print(
        json.dumps(
            {
                "rows": rows,
                "hours": hours,
                "chunk_hours": a.chunk_hours,
                "refresh_s": round(dur, 2),
                "rows_per_s": round(rows / dur) if dur else None,
                "insert_ms_idle": {
                    "p50": round(statistics.median(baseline), 2),
                    "p99": round(q(baseline, 0.99), 2),
                    "max": round(max(baseline), 2),
                },
                "insert_ms_during": {
                    "n": len(during),
                    "p50": round(statistics.median(during), 2),
                    "p99": round(q(during, 0.99), 2),
                    "max": round(max(during), 2),
                },
                "oracle_mismatches": len(bad),
            }
        )
    )
    await pm.close()
    shutil.rmtree(work)


p = argparse.ArgumentParser()
p.add_argument("template")
p.add_argument("scratch")
p.add_argument("--chunk-hours", type=int, default=24)
asyncio.run(main(p.parse_args()))
