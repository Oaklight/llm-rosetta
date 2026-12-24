"""Orchestrate one benchmark cell: scratch data dir, mock upstream, gateway, load.

Everything is local and synthetic: keys are generated here, the upstream is
mock_upstream.py, the data dir is a fresh scratch directory.
Example:
  python run.py --conc 64 --stream --spread --out results/base.jsonl --label base
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # benchmarks/gateway_db
MP = Path(__file__).resolve().parent
PY = sys.executable
NKEYS, NMODELS = 32, 8


async def seed(data_dir: str, prefill: int, nkeys: int):
    from llm_rosetta_gateway.keystore import KeyStore

    ks = await KeyStore.create(os.path.join(data_dir, "keys.db"))
    keys = []
    for i in range(nkeys):
        _id, raw = await ks.create_key(
            label=f"bench{i}", manual_key=f"sk-bench-{i:04d}-synthetic"
        )
        keys.append(raw)
    await ks.close()
    if prefill:
        from llm_rosetta_gateway.observability.persistence import PersistenceManager

        pm = await PersistenceManager.create(data_dir, backup=False)
        rows = [
            {
                "id": f"pre{i}",
                "timestamp": f"2026-01-01T00:{i // 60 % 60:02d}:{i % 60:02d}.{i % 1000:03d}+00:00",
                "model": "m0",
                "source_provider": "chat_completions",
                "target_provider": "chat_completions",
                "is_stream": False,
                "status_code": 200,
                "duration_ms": 12.0,
                "api_key_label": "bench0",
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "model_type": "llm",
            }
            for i in range(prefill)
        ]
        for j in range(0, len(rows), 1000):
            await pm.insert_log_entries(rows[j : j + 1000])
        await pm.close()
    return keys


def main():  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--duration", type=float, default=10)
    ap.add_argument("--warmup", type=float, default=2)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--spread", action="store_true")
    ap.add_argument(
        "--no-log", action="store_true", help="control: request_log.add is a no-op"
    )
    ap.add_argument(
        "--noise", action="store_true", help="admin/maintenance noise during the run"
    )
    ap.add_argument("--prefill", type=int, default=50000)
    ap.add_argument("--up-latency-ms", type=float, default=5)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--template-db",
        default=None,
        help="copy this prebuilt data dir (gateway.db) instead of prefill",
    )
    ap.add_argument(
        "--limit",
        action="store_true",
        help="run the gateway in a 3-CPU / 4 GiB cgroup scope (prod envelope)",
    )
    ap.add_argument("--keep", action="store_true")
    ap.add_argument(
        "--gw-cpus", default="0-2", help="AllowedCPUs for the gateway scope"
    )
    ap.add_argument("--other-cpus", default=None, help="taskset list for mock+loadgen")
    ap.add_argument("--quota", default="300%")
    ap.add_argument("--server", default="bench_server.py", help="file in HERE or MP")
    ap.add_argument("--serve-args", default="", help="extra args for the gateway")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--profile", action="store_true", help="cProfile + per-thread CPU")
    a = ap.parse_args()

    scratch = tempfile.mkdtemp(prefix="gwbench-")
    data = os.path.join(scratch, "data")
    os.makedirs(data)
    up_port, gw_port = 18000 + os.getpid() % 1000, 19000 + os.getpid() % 1000
    if a.template_db:
        for f in os.listdir(a.template_db):
            if f.startswith("gateway.db"):
                subprocess.run(
                    ["cp", "--reflink=auto", os.path.join(a.template_db, f), data],
                    check=True,
                )
    keys = asyncio.run(seed(data, 0 if a.template_db else a.prefill, NKEYS))
    models = [f"m{i}" for i in range(NMODELS)]
    cfg = {
        "config_version": 6,
        "providers": {
            "mock": {
                "type": "chat_completions",
                "api_key": "mock-upstream-key",
                "base_url": f"http://127.0.0.1:{up_port}/v1",
            }
        },
        "models": {m: "mock" for m in models},
        "server": {"host": "127.0.0.1", "port": gw_port, "data_dir": data},
    }
    cfg_path = os.path.join(scratch, "config.jsonc")
    json.dump(cfg, open(cfg_path, "w"))
    env = dict(
        os.environ,
        BENCH_STATS_PATH=os.path.join(scratch, "stats.json"),
        BENCH_DATA_DIR=data,
        BENCH_NO_REQUEST_LOG="1" if a.no_log else "0",
        BENCH_NOISE="1" if a.noise else "0",
        BENCH_PROFILE="1" if a.profile else "0",
        BENCH_SCRATCH=scratch,
        PYTHONUNBUFFERED="1",
    )
    procs = []
    try:
        TS = ["taskset", "-c", a.other_cpus] if a.other_cpus else []
        up = subprocess.Popen(
            TS
            + [
                PY,
                str(HERE / "mock_upstream.py"),
                str(up_port),
                "--latency-ms",
                str(a.up_latency_ms),
            ]
        )
        procs.append(up)
        prefix = (
            [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "-p",
                "MemoryMax=4G",
                "-p",
                "MemorySwapMax=0",
                "-p",
                f"CPUQuota={a.quota}",
                "-p",
                f"AllowedCPUs={a.gw_cpus}",
            ]
            if a.limit
            else []
        )
        gw = subprocess.Popen(
            prefix
            + [
                PY,
                str(MP / a.server if (MP / a.server).exists() else HERE / a.server),
                "--config",
                cfg_path,
                "--no-banner",
            ]
            + (["--workers", str(a.workers)] if a.workers > 1 else [])
            + a.serve_args.split(),
            env=env,
            stdout=open(os.path.join(scratch, "gw.log"), "w"),
            stderr=subprocess.STDOUT,
        )
        procs.append(gw)
        import socket

        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", gw_port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise SystemExit("gateway did not start; see " + scratch + "/gw.log")
        # SO_REUSEPORT balances at accept(): a keep-alive client that connects
        # before the last worker listens stays on the early ones.
        for _ in range(300):
            if _listeners(gw_port) >= a.workers:
                break
            time.sleep(0.1)
        else:
            raise SystemExit("not all workers listening; see " + scratch + "/gw.log")
        time.sleep(0.5)
        lg_args = TS + [
            PY,
            str(HERE / "loadgen.py"),
            "--port",
            str(gw_port),
            "--keys",
            ",".join(keys),
            "--models",
            ",".join(models),
            "--conc",
            str(a.conc),
            "--duration",
            str(a.duration),
            "--warmup",
            str(a.warmup),
            "--seed",
            str(a.seed),
        ]
        if a.stream:
            lg_args.append("--stream")
        if a.spread:
            lg_args.append("--spread")
        # warm-up window ends inside loadgen; reset gateway counters just before measurement
        lg = subprocess.Popen(lg_args, stdout=subprocess.PIPE, text=True)
        time.sleep(a.warmup)
        os.kill(gw.pid, signal.SIGUSR2)
        cpu0 = _cpu(gw.pid)
        lg0, up0 = _cpu(lg.pid), _cpu(up.pid)
        lg_last = [lg0]

        def _poll_lg():
            while lg.poll() is None:
                lg_last[0] = max(lg_last[0], _cpu(lg.pid))
                time.sleep(0.4)

        import threading

        threading.Thread(target=_poll_lg, daemon=True).start()
        th0 = _threads(gw.pid)
        out, _ = lg.communicate()
        cpu1 = _cpu(gw.pid)
        lg1, up1 = lg_last[0], _cpu(up.pid)
        th1 = _threads(gw.pid)
        os.kill(gw.pid, signal.SIGUSR1)
        time.sleep(0.3)
        res = json.loads(out.strip().splitlines()[-1])
        st = _merge_stats(os.path.join(scratch, "stats.json"))
        n = max(1, res["requests"])
        res.update(
            label=a.label,
            no_log=a.no_log,
            noise=a.noise,
            db=st,
            per_request={
                "sql_calls": round(st["calls"] / n, 2),
                "commits": round(st["commits"] / n, 3),
                "exec_ms": round(st["exec_total_s"] / n * 1e3, 3),
                "queue_wait_ms": round(st["queue_wait_total_s"] / n * 1e3, 3),
            },
            gw_cpu_s=round(cpu1 - cpu0, 2),
            loadgen_cpu_s=round(lg1 - lg0, 2),
            mock_cpu_s=round(up1 - up0, 2),
            workers=a.workers,
            gw_threads={
                k: round(v - th0.get(k, 0), 2)
                for k, v in th1.items()
                if v - th0.get(k, 0) >= 0.01
            },
            host={
                "node": platform.node(),
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
                "sqlite": __import__("sqlite3").sqlite_version,
                "limit": a.limit,
                "loadavg": os.getloadavg(),
                "gw_cpus": a.gw_cpus,
                "other_cpus": a.other_cpus,
                "template_db": bool(a.template_db),
            },
        )
        line = json.dumps(res)
        print(line)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            open(a.out, "a").write(line + "\n")
    finally:
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(5)
            except Exception:
                p.kill()
        if not a.keep:
            shutil.rmtree(scratch, ignore_errors=True)


def _listeners(port):
    """Number of LISTEN sockets bound to *port* (SO_REUSEPORT gives one per worker)."""
    n = 0
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in open(f).read().splitlines()[1:]:
                cols = line.split()
                if cols[3] == "0A" and int(cols[1].rsplit(":", 1)[1], 16) == port:
                    n += 1
        except OSError:
            pass
    return n


def _merge_stats(path):
    """One stats dict from stats.json or the per-worker stats.json.w<i> files."""
    d = os.path.dirname(path)
    files = [os.path.join(d, f) for f in os.listdir(d) if f.startswith("stats.json.w")]
    if not files:
        return json.load(open(path))
    parts = [json.load(open(f)) for f in sorted(files)]
    out = {
        "workers_reporting": len(parts),
        "calls_by_worker": [p["calls"] for p in parts],
    }
    for k in (
        "commits",
        "rollbacks",
        "calls",
        "queue_wait_total_s",
        "exec_total_s",
        "cpu_s",
        "wal_bytes",
    ):
        out[k] = (
            sum(p[k] for p in parts) if k != "wal_bytes" else max(p[k] for p in parts)
        )
    for k in (
        "queue_wait_p50_ms",
        "queue_wait_p99_ms",
        "queue_wait_max_ms",
        "loop_lag_p50_ms",
        "loop_lag_p99_ms",
        "loop_lag_max_ms",
    ):
        out[k] = max(p[k] for p in parts)
    out["rss_max_mb"] = sum(p["rss_max_mb"] for p in parts)
    kinds = {}
    for p in parts:
        for k, v in p["exec_by_kind_s"].items():
            kinds[k] = kinds.get(k, 0) + v
    out["exec_by_kind_s"] = kinds
    out["stmts"], out["by_sql"] = {}, {}
    return out


def _tree(pid):
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                pp = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
            except Exception:
                continue
            kids.setdefault(pp, []).append(int(d))
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def _cpu(pid):
    """utime+stime of the process and all its descendants (a supervisor + workers)."""
    tot = 0.0
    for p in _tree(pid):
        try:
            f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            tot += (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except Exception:
            pass
    return tot


def _threads(pid):
    """Per-thread CPU seconds: {pid/name: s} over the process tree."""
    r = {}
    for p in _tree(pid):
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                st = open(f"/proc/{p}/task/{t}/stat").read()
                nm = st.split("(", 1)[1].rsplit(")", 1)[0]
                f = st.rsplit(")", 1)[1].split()
                r[f"{p}/{t}/{nm}"] = (int(f[11]) + int(f[12])) / os.sysconf(
                    "SC_CLK_TCK"
                )
        except Exception:
            pass
    return r


if __name__ == "__main__":
    main()
