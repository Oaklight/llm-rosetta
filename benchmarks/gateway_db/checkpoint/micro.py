# ruff: noqa: E401, E701, E702, E731, E741, UP031
"""Writer commit latency vs WAL checkpoint policy (stdlib sqlite3 only).

Policies: inline (default autocheckpoint=1000), off (autocheckpoint=0, no
checkpoint), bg (autocheckpoint=0 + PASSIVE from a second connection when the
WAL exceeds --threshold and the writer is idle), hold (like inline but a reader
keeps a snapshot open to show WAL growth).
Usage: python micro.py POLICY DBDIR [--n 400] [--seed 1]
"""

import argparse, json, os, random, sqlite3, threading, time


def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, int(q * len(a)))] if a else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", choices=["inline", "ac4k", "ac16k", "off", "bg", "hold"])
    ap.add_argument("dir")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blob-frac", type=float, default=0.05)
    ap.add_argument("--threshold", type=int, default=16 << 20)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    path = os.path.join(a.dir, f"m_{a.policy}.db")
    for s in ("", "-wal", "-shm"):
        try:
            os.remove(path + s)
        except FileNotFoundError:
            pass
    w = sqlite3.connect(path, isolation_level=None)
    w.execute("PRAGMA journal_mode=WAL")
    w.execute("PRAGMA synchronous=NORMAL")
    w.execute("CREATE TABLE b(id INTEGER PRIMARY KEY, body BLOB)")
    w.execute("CREATE TABLE r(id INTEGER PRIMARY KEY, x TEXT)")
    if a.policy in ("off", "bg"):
        w.execute("PRAGMA wal_autocheckpoint=0")
    if a.policy in ("ac4k", "ac16k"):
        w.execute(
            "PRAGMA wal_autocheckpoint=%d" % (4000 if a.policy == "ac4k" else 16000)
        )
    rd = None
    if a.policy == "hold":
        rd = sqlite3.connect(path, isolation_level=None)
        rd.execute("BEGIN")
        rd.execute("SELECT count(*) FROM r").fetchone()
    stop = threading.Event()
    last = [0.0]
    ck = []
    walmax = [0]

    def walsize():
        try:
            return os.path.getsize(path + "-wal")
        except OSError:
            return 0

    def bg():
        c = sqlite3.connect(path, isolation_level=None)
        while not stop.is_set():
            walmax[0] = max(walmax[0], walsize())
            if (
                a.policy == "bg"
                and walsize() > a.threshold
                and time.monotonic() - last[0] > 0.05
            ):
                t = time.perf_counter()
                row = c.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
                ck.append((time.perf_counter() - t, row))
            time.sleep(0.01)

    th = threading.Thread(target=bg)
    th.start()
    rnd = random.Random(a.seed)
    small, blob, io0 = [], [], open("/proc/self/io").read()
    for i in range(a.n):
        big = rnd.random() < a.blob_frac
        size = min(5_400_000, int(rnd.lognormvariate(11.6, 1.2))) if big else 0
        t = time.perf_counter()
        w.execute("BEGIN")
        w.execute("INSERT INTO r(x) VALUES (?)", ("x" * 200,))
        if big:
            w.execute("INSERT INTO b(body) VALUES (?)", (rnd.randbytes(size),))
        w.execute("COMMIT")
        d = time.perf_counter() - t
        last[0] = time.monotonic()
        (blob if big else small).append(d)
        time.sleep(0.003)
    stop.set()
    th.join()
    wb = lambda s: int(
        [l for l in s.splitlines() if l.startswith("write_bytes")][0].split()[1]
    )
    out = dict(
        policy=a.policy,
        n=a.n,
        commits_small=len(small),
        commits_blob=len(blob),
        small_p50_ms=pct(small, 0.5) * 1e3,
        small_p99_ms=pct(small, 0.99) * 1e3,
        small_max_ms=max(small) * 1e3,
        blob_p50_ms=pct(blob, 0.5) * 1e3,
        blob_p99_ms=pct(blob, 0.99) * 1e3,
        blob_max_ms=max(blob, default=0) * 1e3,
        wal_max_mb=walmax[0] / 1e6,
        wal_final_mb=walsize() / 1e6,
        ckpts=len(ck),
        ckpt_max_ms=max((c[0] for c in ck), default=0) * 1e3,
        write_bytes=wb(open("/proc/self/io").read()) - wb(io0),
    )
    print(json.dumps(out))


main()
