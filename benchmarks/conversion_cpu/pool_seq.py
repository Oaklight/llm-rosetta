"""Same request sequence, converted in-process and in a spawned worker (SYNTHETIC).

Six interleaved sessions, k = 201, 203, ...  Reports the per-job CPU that
``convert_job`` measures (process-wide ``process_time``) for both, to see
whether a worker converts slower than the gateway would.
"""

import asyncio
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import workload  # noqa: E402
from llm_rosetta_gateway.proxy import conversion_pool as cp  # noqa: E402

KW = dict(
    source_provider="messages",
    target_provider="chat_completions",
    upstream_model="claude-sonnet-5-5",
    log_warnings=False,
)
N = 120
convs = [workload.Conversation(s + 1) for s in range(6)]
bodies = [
    (s, convs[s].request(201 + 2 * (i // 6)))
    for i, s in enumerate(list(range(6)) * (N // 6))
]


def job(s, body):
    return {
        "kw": dict(KW, session_key=f"s{s}"),
        "body": body,
        "scope": ("p", "m"),
        "snapshot": {},
        "wire": "pickle",
    }


def inline():
    xs = []
    for s, b in bodies:
        r = cp.convert_job(job(s, b))
        xs.append(r["cpu"] * 1e3)
    return xs


async def worker():
    pool = cp.ConversionPool("process", 1, queue=64)
    xs, rt = [], []
    for s, b in bodies:
        t = time.perf_counter()
        r = await pool.convert(job(s, b), f"s{s}")
        rt.append((time.perf_counter() - t) * 1e3)
        xs.append(r["cpu"] * 1e3)
    pool.shutdown()
    return xs, rt


def summ(xs):
    xs = xs[12:]  # drop the cold start
    return {
        "mean": round(statistics.mean(xs), 1),
        "p50": round(statistics.median(xs), 1),
        "p95": round(sorted(xs)[int(len(xs) * 0.95)], 1),
    }


if __name__ == "__main__":
    a = inline()
    b, rt = asyncio.run(worker())
    print(
        json.dumps(
            {
                "inline_job_cpu_ms": summ(a),
                "worker_job_cpu_ms": summ(b),
                "worker_roundtrip_ms": summ(rt),
            }
        )
    )
