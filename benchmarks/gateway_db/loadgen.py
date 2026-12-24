"""Closed-loop HTTP/1.1 keep-alive load generator.  One process, N connections.

Prints one JSON object.  Streaming TTFT = request sent -> first body byte of
the SSE stream (headers excluded is not distinguishable on the wire, so first
``data:`` byte is used).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

PAYLOAD_MSGS = [
    {"role": "system", "content": "You are a helpful assistant. " * 12},
    {"role": "user", "content": "Summarise the following text in one line. " * 20},
]


async def worker(i, a, keys, models, stop_at, out, rng):
    r = w = None
    key = keys[i % len(keys)] if a.spread else keys[0]
    model = models[i % len(models)] if a.spread else models[0]
    n = 0
    while time.perf_counter() < stop_at:
        if w is None:
            try:
                r, w = await asyncio.open_connection("127.0.0.1", a.port)
            except OSError:
                out["err"] += 1
                await asyncio.sleep(0.05)
                continue
        body = json.dumps(
            {
                "model": model,
                "stream": a.stream,
                "messages": PAYLOAD_MSGS,
                "max_tokens": 64,
            }
        ).encode()
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode() + body
        t0 = time.perf_counter()
        try:
            w.write(req)
            head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), a.timeout)
            status = int(head.split(b" ", 2)[1])
            hl = head.lower()
            if b"transfer-encoding: chunked" in hl:
                first = True
                while True:
                    ln = await asyncio.wait_for(r.readuntil(b"\r\n"), a.timeout)
                    if first:
                        out["ttft"].append(time.perf_counter() - t0)
                        first = False
                    sz = int(ln.strip() or b"0", 16)
                    if sz == 0:
                        await r.readuntil(b"\r\n")
                        break
                    await r.readexactly(sz + 2)
            else:
                cl = 0
                for ln in head.split(b"\r\n"):
                    if ln.lower().startswith(b"content-length:"):
                        cl = int(ln.split(b":")[1])
                await asyncio.wait_for(r.readexactly(cl), a.timeout)
                out["ttft"].append(time.perf_counter() - t0)
            out["lat"].append(time.perf_counter() - t0)
            out["status"][status] = out["status"].get(status, 0) + 1
            if status != 200:
                out["err"] += 1
            if b"connection: close" in hl:
                w.close()
                w = None
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, OSError):
            out["timeout"] += 1
            try:
                w.close()
            except Exception:
                pass
            w = None
        n += 1
    if w:
        w.close()


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))] * 1e3, 3)


async def main(a):
    keys = a.keys.split(",")
    models = a.models.split(",")
    out = {"ttft": [], "lat": [], "status": {}, "err": 0, "timeout": 0}
    rng = random.Random(a.seed)
    t_start = time.perf_counter()
    stop_at = t_start + a.warmup + a.duration

    # warm-up requests are discarded by clearing at warmup end
    async def clear():
        await asyncio.sleep(a.warmup)
        out["ttft"].clear()
        out["lat"].clear()
        out["status"].clear()
        out["err"] = out["timeout"] = 0
        out["t0"] = time.perf_counter()

    c = asyncio.create_task(clear())
    await asyncio.gather(
        c, *[worker(i, a, keys, models, stop_at, out, rng) for i in range(a.conc)]
    )
    dur = time.perf_counter() - out["t0"]
    n = len(out["lat"])
    print(
        json.dumps(
            {
                "conc": a.conc,
                "stream": a.stream,
                "spread": a.spread,
                "requests": n,
                "rps": round(n / dur, 1),
                "errors": out["err"],
                "timeouts": out["timeout"],
                "status": out["status"],
                "lat_ms": {
                    p: pct(out["lat"], q)
                    for p, q in (
                        ("p50", 0.5),
                        ("p95", 0.95),
                        ("p99", 0.99),
                        ("max", 1.0),
                    )
                },
                "ttft_ms": {
                    p: pct(out["ttft"], q)
                    for p, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))
                },
            }
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--duration", type=float, default=10)
    ap.add_argument("--warmup", type=float, default=2)
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--spread", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    asyncio.run(main(ap.parse_args()))
