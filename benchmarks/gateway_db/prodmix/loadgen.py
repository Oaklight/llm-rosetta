"""Open-loop, production-shaped load generator (synthetic payloads only).

Arrivals follow a piecewise-constant rate profile (Poisson inside a segment) and
do NOT wait for responses, so a slow gateway builds a backlog instead of
throttling the load.  The whole schedule -- arrival times, class, body size,
upstream latency, injected errors -- is drawn from one seeded RNG *before* the
run, so every variant under test sees the identical trace.

Distributions come from aggregate measurements of a real deployment (see
README.md): 76% stream with TTFT ~ 95% of duration, p50 1.9 s, tail to 40 s;
24% non-stream, tiny bodies; stream prompts lognormal (median ~300 KB, p99 ~3.5
MB); ~2% injected upstream errors (those become error dumps with large bodies).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time

# (segment seconds, requests/s); the list repeats.  "prod" is a 120 s cycle that
# reaches the measured peak of ~44 req/s for 5 s with a ~15 req/s shoulder.
PROFILES = {
    "prod": [(70, 2.0), (25, 8.0), (20, 15.0), (5, 44.0)],
    "calm": [(1e9, 0.3)],
    "overload": [(20, 20.0), (20, 100.0), (20, 300.0), (20, 600.0)],
}
ERR_STATUS = [(503, 0.4), (500, 0.25), (429, 0.2), (502, 0.1), (400, 0.05)]


def _lognorm(rng, median, sigma, lo, hi):
    return min(hi, max(lo, rng.lognormvariate(math.log(median), sigma)))


def build_schedule(a):
    rng = random.Random(a.seed)
    prof = PROFILES[a.profile] if a.profile != "steady" else [(1e9, a.rate)]
    total = a.warmup + a.duration
    cyc = sum(s for s, _ in prof)
    t, out = 0.0, []
    while t < total:
        x = t % cyc
        for s, r in prof:
            if x < s:
                rate = r * a.rate_mult
                break
            x -= s
        t += rng.expovariate(rate)
        if t >= total:
            break
        stream = rng.random() < a.stream_frac
        err = rng.random() < (a.err_stream if stream else a.err_nonstream)
        if stream:
            size = int(_lognorm(rng, 300_000 * a.body_scale, 1.06, 2_000, 6_000_000))
            dur = (
                rng.uniform(10, 40)
                if rng.random() < 0.03
                else _lognorm(rng, 1.9, 0.7, 0.15, 12)
            )
        else:
            size = int(_lognorm(rng, 1_000, 1.0, 200, 80_000))
            dur = (
                rng.uniform(1, 25)
                if rng.random() < 0.06
                else _lognorm(rng, 0.28, 0.8, 0.02, 3)
            )
        dur *= a.tscale
        ttft = dur * (0.95 if stream else 1.0)
        if err:
            ttft = min(ttft, dur) * 0.5
            u, st = rng.random(), 500
            for code, p in ERR_STATUS:
                u -= p
                if u <= 0:
                    st = code
                    break
        else:
            st = 0
        out.append(
            dict(
                t=t,
                stream=stream,
                err=st,
                size=size,
                ttft=int(ttft * 1000),
                total=int(dur * 1000),
                key=rng.randrange(a.nkeys),
                model=rng.randrange(a.nmodels),
                off=rng.randrange(1 << 20),
            )
        )
    return out


def make_text(seed, n=6_000_000):
    rng = random.Random(seed)
    words = [
        "".join(
            rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 9))
        )
        for _ in range(6000)
    ]
    parts, size = [], 0
    while size < n:
        w = rng.choice(words)
        parts.append(w)
        size += len(w) + 1
    return " ".join(parts)


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))] * 1e3, 2)


def summ(xs):
    return {
        "n": len(xs),
        "p50": pct(xs, 0.5),
        "p95": pct(xs, 0.95),
        "p99": pct(xs, 0.99),
        "max": pct(xs, 1.0),
    }


class Pool:
    def __init__(self, port):
        self.port, self.idle = port, []

    async def get(self, fresh=False):
        """Return ``((reader, writer), reused)``; ``fresh`` skips the idle pool."""
        while self.idle and not fresh:
            r, w = self.idle.pop()
            if not w.is_closing():
                return (r, w), True
        return await asyncio.open_connection("127.0.0.1", self.port, limit=2**22), False

    def put(self, rw):
        self.idle.append(rw)


async def one(req, a, pool, keys, models, text, st):
    spec = f"bench:{'err' if req['err'] else 'ok'}:{req['ttft']}:{req['total']}:{req['err'] or 200}:{req['size'] // 4}:{max(1, req['size'] // 800)}|"
    body = json.dumps(
        {
            "model": models[req["model"]],
            "stream": req["stream"],
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": spec + text[req["off"] : req["off"] + req["size"]],
                }
            ],
        }
    ).encode()
    head = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {keys[req['key']]}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        + (f"User-Agent: pm-{req['seq']}\r\n" if a.spec_out else "")
        + "\r\n"
    ).encode()
    t0 = time.perf_counter()
    st["inflight"] += 1
    st["peak"] = max(st["peak"], st["inflight"])
    rw, status, ttft, keep = None, 0, None, False
    try:
        # A pooled keep-alive connection can have been closed by the server while it sat idle
        # (calm segments); that is a stale socket, not a gateway failure: retry once on a fresh one.
        for attempt in (0, 1):
            rw, reused = await pool.get(fresh=attempt == 1)
            r, w = rw
            try:
                w.write(head + body)
                hd = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), a.timeout)
                break
            except (asyncio.IncompleteReadError, ConnectionError) as exc:
                stale = reused and (
                    not isinstance(exc, asyncio.IncompleteReadError) or not exc.partial
                )
                w.close()
                rw = None
                if attempt == 1 or not stale:
                    raise
                st["stale_retry"] += 1
        status = int(hd.split(b" ", 2)[1])
        hl = hd.lower()
        if b"transfer-encoding: chunked" in hl:
            first = True
            while True:
                ln = await asyncio.wait_for(r.readuntil(b"\r\n"), a.timeout)
                if first:
                    ttft, first = time.perf_counter() - t0, False
                sz = int(ln.strip() or b"0", 16)
                if sz == 0:
                    await r.readuntil(b"\r\n")
                    break
                await r.readexactly(sz + 2)
        else:
            cl = 0
            for ln in hd.split(b"\r\n"):
                if ln.lower().startswith(b"content-length:"):
                    cl = int(ln.split(b":")[1])
            await asyncio.wait_for(r.readexactly(cl), a.timeout)
            ttft = time.perf_counter() - t0
        keep = b"connection: close" not in hl
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, OSError) as exc:
        st["timeout"] += 1
        status = -1
        key = (
            type(exc).__name__,
            "stream" if req["stream"] else "nonstream",
            "err" if req["err"] else "ok",
            req["total"] // 5000 * 5,
        )
        st["exc"][key] = st["exc"].get(key, 0) + 1
    finally:
        st["inflight"] -= 1
        if rw is not None:
            if keep:
                pool.put(rw)
            else:
                rw[1].close()
    if status != -1:
        lat = time.perf_counter() - t0
        cls = "err" if req["err"] else ("stream" if req["stream"] else "nonstream")
        st["lat"][cls].append(lat)
        if req["stream"] and ttft is not None and not req["err"]:
            st["ttft"].append(ttft)
        st["status"][status] = st["status"].get(status, 0) + 1
        st["responded"] += 1
        st["responded_all"] += 1
        st["win"].setdefault(int(req["t"] // 5), []).append(lat)


async def main(a):
    keys, models = a.keys.split(","), a.models.split(",")
    a.nkeys, a.nmodels = len(keys), len(models)
    sched = build_schedule(a)
    text = make_text(a.seed)
    pool = Pool(a.port)
    for i, req in enumerate(sched):
        req["seq"] = i
    if a.spec_out:
        with open(a.spec_out, "w") as f:
            for req in sched:
                f.write(
                    json.dumps(
                        dict(
                            seq=req["seq"],
                            stream=req["stream"],
                            err=req["err"],
                            ttft=req["ttft"],
                            total=req["total"],
                            ptok=req["size"] // 4,
                            otok=max(1, req["size"] // 800),
                        )
                    )
                    + "\n"
                )
    st = {
        "inflight": 0,
        "peak": 0,
        "responded_all": 0,
        "stale_retry": 0,
        "exc": {},
        "timeout": 0,
        "responded": 0,
        "status": {},
        "ttft": [],
        "lat": {"stream": [], "nonstream": [], "err": []},
        "win": {},
        "sched_lag": [],
    }
    t_start = time.perf_counter()
    tasks = []

    async def fire(req):
        st["sched_lag"].append(time.perf_counter() - t_start - req["t"])
        await one(req, a, pool, keys, models, text, st)

    measured_from = None
    for req in sched:
        d = t_start + req["t"] - time.perf_counter()
        if d > 0:
            await asyncio.sleep(d)
        if measured_from is None and req["t"] >= a.warmup:
            measured_from = len(tasks)
            for c in st["lat"].values():
                c.clear()
            st["ttft"].clear()
            st["status"].clear()
            st["win"].clear()
            st["responded"] = 0
            st["timeout"] = 0
            st["peak"] = st["inflight"]
        tasks.append(asyncio.create_task(fire(req)))
    await asyncio.gather(*tasks)
    meas = [r for r in sched if r["t"] >= a.warmup]
    allv = st["lat"]["stream"] + st["lat"]["nonstream"] + st["lat"]["err"]
    print(
        json.dumps(
            {
                "profile": a.profile,
                "rate_mult": a.rate_mult,
                "scheduled": len(meas),
                "peak_sched_rps": max(
                    (
                        sum(1 for r in meas if int(r["t"]) == s)
                        for s in {int(r["t"]) for r in meas}
                    ),
                    default=0,
                ),
                "scheduled_total": len(sched),
                "responded_total": st["responded_all"],
                "responded": st["responded"],
                "timeouts": st["timeout"],
                "stale_retries": st["stale_retry"],
                "failures_by_kind": {
                    "|".join(map(str, k)): v for k, v in st["exc"].items()
                },
                "errors_injected": sum(1 for r in meas if r["err"]),
                "status": {str(k): v for k, v in st["status"].items()},
                "inflight_peak": st["peak"],
                "all_ms": summ(allv),
                "stream_ms": summ(st["lat"]["stream"]),
                "nonstream_ms": summ(st["lat"]["nonstream"]),
                "err_ms": summ(st["lat"]["err"]),
                "ttft_ms": summ(st["ttft"]),
                "sched_lag_ms": summ(st["sched_lag"]),
                "p99_by_5s": {
                    str(k * 5): [len(v), pct(v, 0.99)]
                    for k, v in sorted(st["win"].items())
                },
            }
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--profile", default="prod", choices=[*PROFILES, "steady"])
    ap.add_argument("--rate", type=float, default=10.0, help="for --profile steady")
    ap.add_argument("--rate-mult", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=240)
    ap.add_argument("--warmup", type=float, default=20)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument(
        "--tscale", type=float, default=1.0, help="scale upstream latencies"
    )
    ap.add_argument("--body-scale", type=float, default=1.0)
    ap.add_argument("--stream-frac", type=float, default=0.76)
    ap.add_argument("--err-stream", type=float, default=0.02)
    ap.add_argument("--err-nonstream", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--spec-out",
        default=None,
        help="write the per-request mock spec here and tag requests 'User-Agent: pm-<seq>' (semantic check)",
    )
    asyncio.run(main(ap.parse_args()))
