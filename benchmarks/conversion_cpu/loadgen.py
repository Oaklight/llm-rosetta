"""Open-loop load generator over the SYNTHETIC workload (see workload.py).

Sends streamed ``/v1/messages`` requests at ``--rate`` req/s (Poisson arrivals)
with ``x-claude-code-session-id``.  Also pings a 404 path every 50 ms: its
latency is the event-loop lag seen by an unrelated short request.  Records, per
request, TTFB and the inter-chunk gaps of the SSE stream.
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
import aiohttp

sys.path.insert(0, os.path.dirname(__file__))
import workload

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:18080")
ap.add_argument("--rate", type=float, default=5.0)
ap.add_argument("--duration", type=float, default=60.0)
ap.add_argument("--sessions", type=int, default=6)
ap.add_argument("--start-k", type=int, default=201)
ap.add_argument("--no-session", action="store_true")
ap.add_argument("--n-messages", type=int, default=400, help="messages per conversation")
ap.add_argument("--mix", choices=["mixed"], default=None)
ap.add_argument(
    "--ping-path", default="/__lag", help="a 404: cheap, still a full short request"
)
ap.add_argument(
    "--replay",
    default=None,
    help="PRIVATE JSONL of recorded bodies (see replay_dumps.py): replay each "
    "messages->chat_completions body once, in ts order, with its session id; "
    "no data is printed or written, only aggregates",
)
ap.add_argument(
    "--sequential",
    action="store_true",
    help="with --replay: one request at a time (the upstream digest order is "
    "then the replay order)",
)
ap.add_argument(
    "--mutate",
    action="store_true",
    help="with --replay --sequential: after each body of 128 or more messages, "
    "also send edited variants of it (tool renamed, old message edited, "
    "cache_control moved, history compacted, system changed, option changed); "
    "the digests of off and prefix runs must still be equal",
)
ap.add_argument(
    "--expand",
    type=int,
    default=0,
    help="with --replay: send the last N+1 valid prefixes of each long recorded "
    "body as consecutive turns, sessions interleaved (derived data, see "
    "replay_dumps.expand_turns)",
)
ap.add_argument("--pid", type=int, required=True, help="gateway PID, for /proc CPU")
ap.add_argument("--out", required=True)
ap.add_argument("--label", default="")
args = ap.parse_args()

HZ = os.sysconf("SC_CLK_TCK")


def tree(pid):
    """``pid`` and every descendant (the pool's workers are children)."""
    kids = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                t = open(f"/proc/{name}/stat").read()
                kids.setdefault(int(t[t.rfind(")") + 2 :].split()[1]), []).append(
                    int(name)
                )
            except OSError:
                pass
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def _cpu_one(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            t = fh.read()
    except OSError:
        return 0.0
    f = t[t.rfind(")") + 2 :].split()
    return (int(f[11]) + int(f[12])) / HZ


def thread_cpu(pid):
    """Per-thread utime+stime of one process, by tid."""
    out = {}
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            t = open(f"/proc/{pid}/task/{tid}/stat").read()
            f = t[t.rfind(")") + 2 :].split()
            out[int(tid)] = (int(f[11]) + int(f[12])) / HZ
    except OSError:
        pass
    return out


def cpu_s(pid):
    """CPU of the gateway plus its live workers (own utime+stime only)."""
    return sum(_cpu_one(p) for p in tree(pid))


def rss(pid):
    total = 0.0
    for p in tree(pid):
        try:
            for row in open(f"/proc/{p}/status"):
                if row.startswith("VmRSS"):
                    total += int(row.split()[1]) / 1024
        except OSError:
            pass
    return total


def pct(xs, p):
    xs = sorted(xs)
    return (
        xs[min(len(xs) - 1, int(p / 100 * (len(xs) - 1) + 0.5))] if xs else float("nan")
    )


def _mutations(b: dict):
    """Edited copies of a Messages body; each is a request a client could send."""
    import copy

    msgs = b.get("messages") or []
    if len(msgs) < 128:
        return
    if b.get("tools"):
        m = copy.deepcopy(b)
        m["tools"][0]["name"] = str(m["tools"][0]["name"]) + "_x"
        yield "tool_renamed", m
    m = copy.deepcopy(b)
    for msg in m["messages"][5:40]:
        c = msg.get("content")
        if isinstance(c, str):
            msg["content"] = c + " (edited)"
            break
        if isinstance(c, list) and c and isinstance(c[0], dict) and c[0].get("text"):
            c[0]["text"] = c[0]["text"] + " (edited)"
            break
    yield "old_message_edited", m
    m = copy.deepcopy(b)
    last = m["messages"][-1]
    if isinstance(last.get("content"), str):
        last["content"] = [{"type": "text", "text": last["content"]}]
    if isinstance(last.get("content"), list) and last["content"]:
        if isinstance(last["content"][-1], dict):
            last["content"][-1]["cache_control"] = {"type": "ephemeral"}
    yield "cache_control_moved", m
    for i in range(len(msgs) // 2, len(msgs) - 4):
        c = msgs[i].get("content")
        plain = isinstance(c, str) or not any(
            isinstance(x, dict) and x.get("type") == "tool_result" for x in c or ()
        )
        if msgs[i].get("role") == "user" and plain:
            m = copy.deepcopy(b)
            m["messages"] = [
                {"role": "user", "content": "summary of the conversation so far"}
            ] + m["messages"][i:]
            yield "compacted", m
            break
    m = copy.deepcopy(b)
    m["system"] = "a different system prompt"
    yield "system_changed", m
    m = copy.deepcopy(b)
    m["max_tokens"] = int(m.get("max_tokens", 1000)) + 1
    yield "option_changed", m


def _interleave(recs: list[dict]) -> list[dict]:
    """Turn j of every session, then turn j + 1: sessions run side by side."""
    by: dict[str, list[dict]] = {}
    for r in recs:
        by.setdefault(r["sess"], []).append(r)
    rows = list(by.values())
    out: list[dict] = []
    for j in range(max(len(x) for x in rows)):
        out += [x[j] for x in rows if j < len(x)]
    return out


def _replay_bodies() -> list[tuple[bytes, str | None]]:
    """The encoded bodies to send, in order, with the session each belongs to."""
    import replay_dumps

    recs = [
        r
        for r in replay_dumps.load(args.replay, replayable=True, expand=args.expand)
        if r["src"] == "messages" and r["fmt"] == "chat_completions"
    ]
    if args.expand:
        recs = _interleave(recs)
    bodies = []
    last_long: dict[str, dict] = {}
    for r in recs:
        b = json.loads(r["raw"])
        b["model"] = "claude-sonnet-5-5"  # the benchmark config's only model
        b["stream"] = True  # the fake upstream always streams
        bodies.append((json.dumps(b).encode(), r["sess"]))
        if args.mutate and r["sess"] and len(b.get("messages") or []) >= 128:
            last_long[r["sess"]] = b
    # After the plain pass every session's cursor is primed: re-send its last long
    # body between the edited variants, so each variant is tried against a cursor
    # that holds that session's history.
    for sess, b in last_long.items():
        again = json.dumps(b).encode()
        bodies.append((again, sess))
        for _kind, mb in _mutations(b):
            bodies.append((json.dumps(mb).encode(), sess))
            bodies.append((again, sess))
    return bodies


async def replay_main():
    """One open-loop pass over recorded bodies (bodies never leave memory)."""
    bodies = _replay_bodies()
    rng = random.Random(5)
    res, lag = [], []
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as http:

        async def one(raw, sess):
            h = {
                "content-type": "application/json",
                "anthropic-version": "2023-06-01",
                "x-api-key": "x",
            }
            if sess and not args.no_session:
                h["x-claude-code-session-id"] = sess
            t0 = time.perf_counter()
            try:
                async with http.post(
                    args.url + "/v1/messages", data=raw, headers=h
                ) as r:
                    status, ttfb = r.status, None
                    async for _ in r.content.iter_any():
                        ttfb = ttfb or time.perf_counter() - t0
                res.append(
                    {"status": status, "ttfb": ttfb, "total": time.perf_counter() - t0}
                )
            except Exception as e:  # noqa
                res.append(
                    {
                        "status": -1,
                        "err": type(e).__name__,
                        "ttfb": None,
                        "total": time.perf_counter() - t0,
                    }
                )

        async def pinger(stop):
            while not stop.is_set():
                t0 = time.perf_counter()
                try:
                    async with http.get(args.url + args.ping_path) as r:
                        await r.read()
                    lag.append(time.perf_counter() - t0)
                except Exception:
                    pass
                await asyncio.sleep(0.05)

        stop = asyncio.Event()
        pt = asyncio.create_task(pinger(stop))
        c0, w0 = cpu_s(args.pid), time.perf_counter()
        tasks = []
        for raw, sess in bodies:
            if args.sequential:
                await one(raw, sess)
                continue
            tasks.append(asyncio.create_task(one(raw, sess)))
            await asyncio.sleep(rng.expovariate(args.rate))
        await asyncio.gather(*tasks)
        c1, w1 = cpu_s(args.pid), time.perf_counter()
        stop.set()
        await pt
        counters = None
        try:  # the counters of ``server.prefix_cache`` (open admin in this bench)
            async with http.get(args.url + "/admin/api/metrics") as r:
                counters = (await r.json()).get("prefix_cache")
        except Exception:  # noqa: BLE001
            counters = None
    ok = [r for r in res if r["status"] == 200]
    codes = {}
    for r in res:
        k = str(r.get("err", r["status"]))
        codes[k] = codes.get(k, 0) + 1
    out = {
        "label": args.label,
        "rate": args.rate,
        "requests": len(res),
        "ok": len(ok),
        "status_counts": codes,
        "wall_s": round(w1 - w0, 1),
        "throughput_rps": round(len(ok) / (w1 - w0), 2),
        "gateway_cpu_s": round(c1 - c0, 2),
        "gateway_cpu_ms_per_req": round((c1 - c0) / max(1, len(res)) * 1e3, 1),
        "gateway_cpu_cores": round((c1 - c0) / (w1 - w0), 3),
        "gateway_rss_mb": round(rss(args.pid)),
        "ttfb_p50_ms": round(pct([r["ttfb"] for r in ok], 50) * 1e3),
        "ttfb_p95_ms": round(pct([r["ttfb"] for r in ok], 95) * 1e3),
        "total_p95_ms": round(pct([r["total"] for r in ok], 95) * 1e3),
        "health_p95_ms": round(pct(lag, 95) * 1e3, 1),
        "prefix_cache": counters,
    }
    print(json.dumps(out))
    json.dump({"summary": out}, open(args.out, "w"))


async def main():
    if args.replay:
        return await replay_main()
    convs = [
        workload.Conversation(s + 1, n_messages=args.n_messages, mix=args.mix)
        for s in range(args.sessions)
    ]
    pos = [args.start_k] * args.sessions
    rng = random.Random(5)
    n_total = int(args.rate * args.duration)
    jobs = []
    for _ in range(n_total):
        s = rng.randrange(args.sessions)
        k = min(pos[s], args.n_messages - 1 - (1 - args.n_messages % 2))
        pos[s] += 2
        jobs.append((s, k))
    # Pre-encode bodies so the generator's own CPU stays out of the way.
    t_enc = time.time()
    bodies = {}
    for s, k in set(jobs):
        bodies[(s, k)] = json.dumps(convs[s].request(k)).encode()
    print(
        f"encoded {len(bodies)} bodies in {time.time() - t_enc:.1f}s, mean {sum(map(len, bodies.values())) / len(bodies) / 1024:.0f} KB",
        file=sys.stderr,
    )

    res, lag = [], []
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as http:

        async def one(s, k):
            h = {
                "content-type": "application/json",
                "anthropic-version": "2023-06-01",
                "x-api-key": "x",
            }
            if not args.no_session:
                h.update(convs[s].headers())
            t0 = time.perf_counter()
            try:
                async with http.post(
                    args.url + "/v1/messages", data=bodies[(s, k)], headers=h
                ) as r:
                    status = r.status
                    ttfb = None
                    last = None
                    gaps = []
                    async for chunk in r.content.iter_any():
                        now = time.perf_counter()
                        if ttfb is None:
                            ttfb = now - t0
                        else:
                            gaps.append(now - last)
                        last = now
                res.append(
                    {
                        "s": s,
                        "k": k,
                        "status": status,
                        "ttfb": ttfb,
                        "total": time.perf_counter() - t0,
                        "gaps": gaps,
                    }
                )
            except Exception as e:  # noqa
                res.append(
                    {
                        "s": s,
                        "k": k,
                        "status": -1,
                        "err": repr(e)[:80],
                        "ttfb": None,
                        "total": time.perf_counter() - t0,
                        "gaps": [],
                    }
                )

        async def pinger(stop):
            while not stop.is_set():
                t0 = time.perf_counter()
                try:
                    async with http.get(args.url + args.ping_path) as r:
                        await r.read()
                    lag.append(time.perf_counter() - t0)
                except Exception:
                    pass
                await asyncio.sleep(0.05)

        # warm: a few requests per session so the first-cold cost is not in the window
        for s in range(args.sessions):
            await one(s, args.start_k - 2)
        res.clear()
        stop = asyncio.Event()
        pt = asyncio.create_task(pinger(stop))
        (
            c0,
            w0,
        ) = cpu_s(args.pid), time.perf_counter()
        m0 = _cpu_one(args.pid)
        th0 = thread_cpu(args.pid)
        tasks = []
        for s, k in jobs:
            tasks.append(asyncio.create_task(one(s, k)))
            await asyncio.sleep(rng.expovariate(args.rate))
        await asyncio.gather(*tasks)
        c1, w1 = cpu_s(args.pid), time.perf_counter()
        m1 = _cpu_one(args.pid)
        th1 = thread_cpu(args.pid)
        stop.set()
        await pt
    ok = [r for r in res if r["status"] == 200]
    gaps = [g for r in ok for g in r["gaps"]]
    out = {
        "label": args.label,
        "rate": args.rate,
        "requests": len(res),
        "ok": len(ok),
        "errors": sorted(
            {r.get("err", r["status"]) for r in res if r["status"] != 200}, key=str
        )[:3],
        "wall_s": round(w1 - w0, 1),
        "throughput_rps": round(len(ok) / (w1 - w0), 2),
        "gateway_cpu_s": round(c1 - c0, 2),
        "main_threads_ms_per_req": dict(
            sorted(
                (
                    (
                        ("main" if t == args.pid else str(t)),
                        round((c - th0.get(t, 0)) / max(1, len(res)) * 1e3, 1),
                    )
                    for t, c in th1.items()
                ),
                key=lambda kv: -kv[1],
            )[:4]
        ),
        "main_process_cpu_ms_per_req": round((m1 - m0) / max(1, len(res)) * 1e3, 1),
        "gateway_cpu_ms_per_req": round((c1 - c0) / max(1, len(res)) * 1e3, 1),
        "gateway_cpu_cores": round((c1 - c0) / (w1 - w0), 3),
        "gateway_rss_mb": round(rss(args.pid)),
        "ttfb_p50_ms": round(pct([r["ttfb"] for r in ok], 50) * 1e3),
        "ttfb_p95_ms": round(pct([r["ttfb"] for r in ok], 95) * 1e3),
        "ttfb_p99_ms": round(pct([r["ttfb"] for r in ok], 99) * 1e3),
        "total_p50_ms": round(pct([r["total"] for r in ok], 50) * 1e3),
        "total_p95_ms": round(pct([r["total"] for r in ok], 95) * 1e3),
        "chunk_gap_p50_ms": round(pct(gaps, 50) * 1e3, 1),
        "chunk_gap_p95_ms": round(pct(gaps, 95) * 1e3, 1),
        "chunk_gap_p99_ms": round(pct(gaps, 99) * 1e3, 1),
        "health_p50_ms": round(pct(lag, 50) * 1e3, 1),
        "health_p95_ms": round(pct(lag, 95) * 1e3, 1),
        "health_p99_ms": round(pct(lag, 99) * 1e3, 1),
        "health_max_ms": round(max(lag) * 1e3, 1),
    }
    print(json.dumps(out))
    json.dump(
        {
            "summary": out,
            "results": [{k: v for k, v in r.items() if k != "gaps"} for r in res],
        },
        open(args.out, "w"),
    )


asyncio.run(main())
