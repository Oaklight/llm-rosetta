"""Time the dashboard read queries on a synthetic request_log of N rows.

Usage: python bench_reads.py DATA_DIR N [--reps 5]
Synthetic data only: rows spread uniformly over the last 15 days.
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from datetime import datetime, timedelta, timezone


KEYS = [0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8]  # skewed: ~9 live keys


async def main(a):
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    os.makedirs(a.data_dir, exist_ok=True)
    pm = await PersistenceManager.create(
        a.data_dir, backup=False, success_max=max(a.n * 2, 50000)
    )
    rng = random.Random(7)
    now = datetime.now(timezone.utc)
    span = 15 * 86400
    have = (await pm._conn.execute_fetchall("SELECT COUNT(*) FROM request_log"))[0][0]
    t0 = time.perf_counter()
    batch = []
    for i in range(have, a.n):
        ts = now - timedelta(seconds=span * (a.n - i) / a.n)
        tok = rng.randint(100, 150000)
        key = rng.choice(KEYS)  # a label maps to one bucket, as in production
        batch.append(
            {
                "id": f"b{i:09d}",
                "timestamp": ts.isoformat(),
                "model": f"m{rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5])}",
                "source_provider": "chat_completions",
                "target_provider": "messages",
                "target_provider_name": f"p{rng.randint(0, 5)}",
                "is_stream": bool(i % 4),
                "status_code": 200 if rng.random() > 0.03 else 500,
                "duration_ms": rng.random() * 5000,
                "api_key_label": f"k{key}",
                "api_key_bucket": f"bk{key}",
                "input_tokens": tok,
                "output_tokens": tok // 400,
                "total_tokens": tok + tok // 400,
                "model_type": "llm" if rng.random() < 0.93 else "decisions",
                "request_id": f"r{i}",
            }
        )
        if len(batch) == 5000:
            await pm.insert_log_entries(batch)
            batch = []
    if batch:
        await pm.insert_log_entries(batch)
    print(f"load {a.n - have} rows: {time.perf_counter() - t0:.1f}s", flush=True)

    queries = {
        "usage_groups": pm.query_usage_groups,
        "usage_by_model": pm.query_usage_by_model,
        "rolling_24h": pm.query_rolling_24h_tokens,
        "token_by_day_7": lambda: pm.query_token_usage_by_day(days=7),
        "token_by_day_30": lambda: pm.query_token_usage_by_day(days=30),
        "histogram_24h": lambda: pm.query_request_histogram(minutes=1440, buckets=240),
        "histogram_7d": lambda: pm.query_request_histogram(minutes=10080, buckets=240),
        "daily_activity_full": pm.aggregate_daily_activity_from_log,
    }
    if a.refresh:
        t = time.perf_counter()
        hours = await pm.refresh_usage_rollup()
        print(f"refresh {hours} hours: {time.perf_counter() - t:.2f}s", flush=True)
    pm.usage_rollup_enabled = a.refresh
    out = {}
    for name, fn in queries.items():
        ts = []
        for _ in range(a.reps):
            t = time.perf_counter()
            await fn()
            ts.append((time.perf_counter() - t) * 1000)
        out[name] = {
            "p50_ms": round(statistics.median(ts), 1),
            "max_ms": round(max(ts), 1),
        }
        print(name, out[name], flush=True)
    print(json.dumps({"n": a.n, "results": out}))
    await pm.close()


p = argparse.ArgumentParser()
p.add_argument("data_dir")
p.add_argument("n", type=int)
p.add_argument("--reps", type=int, default=5)
p.add_argument("--refresh", action="store_true", help="materialise and use the rollup")
asyncio.run(main(p.parse_args()))
