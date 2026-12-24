"""Does a long dashboard read slow request-path inserts?

Inserts 1 batch of 5 rows every 20 ms (open loop, ~250 rows/s) for DURATION s,
with and without a reader loop calling QUERY back-to-back.  Prints insert
latency percentiles.  Synthetic data only.
Usage: python bench_reader_vs_writer.py DATA_DIR [--query usage_groups] [--secs 20]
"""

import argparse
import asyncio
import statistics
import time
from datetime import datetime, timezone


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * q))]


async def run(pm, query, secs, with_reader, tag):
    lat = []
    stop = False
    reads = []

    async def reader():
        fn = getattr(pm, query)
        while not stop:
            t = time.perf_counter()
            await fn()
            reads.append((time.perf_counter() - t) * 1000)

    rt = asyncio.create_task(reader()) if with_reader else None
    end = time.perf_counter() + secs
    i = 0
    while time.perf_counter() < end:
        t0 = time.perf_counter()
        batch = [
            {
                "id": f"w{tag}{i}_{j}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": "m1",
                "source_provider": "chat_completions",
                "target_provider": "messages",
                "is_stream": True,
                "status_code": 200,
                "duration_ms": 10.0,
                "api_key_label": "k1",
                "api_key_bucket": "bk1",
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "model_type": "llm",
                "request_id": f"wr{tag}{i}_{j}",
            }
            for j in range(5)
        ]
        await pm.insert_log_entries(batch)
        lat.append((time.perf_counter() - t0) * 1000)
        i += 1
        await asyncio.sleep(max(0, 0.02 - (time.perf_counter() - t0)))
    stop = True
    if rt:
        await rt
    print(
        f"{tag:10s} inserts={len(lat)} p50={statistics.median(lat):.2f} "
        f"p95={pct(lat, 0.95):.2f} p99={pct(lat, 0.99):.2f} max={max(lat):.2f} ms"
        + (
            f" | reads={len(reads)} p50={statistics.median(reads):.0f} ms"
            if reads
            else ""
        )
    )


async def main(a):
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    pm = await PersistenceManager.create(a.data_dir, backup=False)
    for rep in range(a.reps):
        await run(pm, a.query, a.secs, False, f"alone{rep}")
        await run(pm, a.query, a.secs, True, f"reader{rep}")
    await pm.close()


p = argparse.ArgumentParser()
p.add_argument("data_dir")
p.add_argument("--query", default="query_usage_groups")
p.add_argument("--secs", type=float, default=15)
p.add_argument("--reps", type=int, default=2)
asyncio.run(main(p.parse_args()))
