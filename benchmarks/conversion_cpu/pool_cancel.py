"""Cancellation, backpressure and crash behaviour of the pool (SYNTHETIC jobs).

Prints one JSON object.  Run under ``taskset`` so workers share a small CPU set.
"""

import asyncio
import json
import os
import signal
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
HZ = os.sysconf("SC_CLK_TCK")
BODY = workload.Conversation(1).request(300)


def job():
    return {"kw": dict(KW), "body": BODY, "scope": ("p", "m"), "snapshot": {}}


def proc_cpu(pid):
    try:
        t = open(f"/proc/{pid}/stat").read()
    except OSError:
        return 0.0
    f = t[t.rfind(")") + 2 :].split()
    return (int(f[11]) + int(f[12])) / HZ


async def warm(pool):
    await asyncio.gather(*[pool.convert(job(), f"warm-{i}") for i in range(8)])


async def cancellation(delay):
    pool = cp.ConversionPool("process", 1, queue=64)
    await warm(pool)
    pid = pool.worker_pids()[0]
    c0 = proc_cpu(pid)
    t0 = time.perf_counter()
    n = 20
    tasks = [asyncio.create_task(pool.convert(job(), "s")) for _ in range(n)]
    await asyncio.sleep(delay)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    pending_after_cancel = pool._pending[0]
    while pool._pending[0]:
        await asyncio.sleep(0.005)
    drain_s = time.perf_counter() - t0
    wasted_cpu = proc_cpu(pid) - c0
    t1 = time.perf_counter()
    await pool.convert(job(), "s")
    follow_up_ms = (time.perf_counter() - t1) * 1e3
    out = {
        "cancel_after_ms": round(delay * 1e3),
        "cancelled_jobs": n,
        "slots_still_held_right_after_cancel": pending_after_cancel,
        "seconds_until_slots_free": round(drain_s, 2),
        "worker_cpu_s_spent_on_cancelled_work": round(wasted_cpu, 3),
        "follow_up_job_ms": round(follow_up_ms, 1),
        "stats_cancelled": pool.stats["cancelled"],
    }
    pool.shutdown()
    return out


async def backpressure(overflow):
    pool = cp.ConversionPool("process", 2, queue=2, overflow=overflow)
    await warm(pool)
    pool.stats.update(offloaded=0, overflow_inline=0, overflow_waits=0)
    lag = cp.LoopLag(None, pool)
    lag.start()
    await asyncio.sleep(0.2)
    t0 = time.perf_counter()
    done = []

    async def one(i):
        s = time.perf_counter()
        r = await pool.convert(job(), f"s{i % 2}")
        done.append((r is not None, time.perf_counter() - s))

    max_pending = 0

    async def watch():
        nonlocal max_pending
        while True:
            max_pending = max(max_pending, max(pool._pending))
            await asyncio.sleep(0.002)

    w = asyncio.create_task(watch())
    await asyncio.gather(*[one(i) for i in range(16)])
    w.cancel()
    out = {
        "overflow": overflow,
        "burst": 16,
        "queue_per_worker": 2,
        "offloaded": pool.stats["offloaded"],
        "sent_inline_by_pool": pool.stats["overflow_inline"],
        "waits": pool.stats["overflow_waits"],
        "max_pending_on_one_worker": max_pending,
        "burst_wall_s": round(time.perf_counter() - t0, 2),
        "max_job_wait_ms": round(max(d for _, d in done) * 1e3),
    }
    out.update({k: v for k, v in lag.summary().items() if k.startswith("loop_lag_p9")})
    pool.shutdown()
    return out


async def crash():
    pool = cp.ConversionPool("process", 1, queue=8)
    await warm(pool)
    pid = pool.worker_pids()[0]
    task = asyncio.create_task(pool.convert(job(), "s"))
    await asyncio.sleep(0.002)
    os.kill(pid, signal.SIGKILL)
    in_flight = await task
    after = await pool.convert(job(), "s")
    after2 = await pool.convert(job(), "s")
    out = {
        "in_flight_result_after_kill": "None (caller goes inline)"
        if in_flight is None
        else "result",
        "restarts": pool.stats["broken_restarts"],
        "first_job_after_restart": "None (inline)" if after is None else "ok",
        "second_job_after_restart": "None (inline)" if after2 is None else "ok",
    }
    pool.shutdown()
    return out


async def main():
    res = {
        "cancellation_before_dispatch": await cancellation(0.001),
        "cancellation_while_running": await cancellation(0.012),
        "backpressure_inline": await backpressure("inline"),
        "backpressure_wait": await backpressure("wait"),
        "worker_crash": await crash(),
    }
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
