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

HERE = Path(__file__).resolve().parent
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


def main():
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
        PYTHONUNBUFFERED="1",
    )
    procs = []
    try:
        up = subprocess.Popen(
            [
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
                "CPUQuota=300%",
                "-p",
                "AllowedCPUs=0-2",
            ]
            if a.limit
            else []
        )
        gw = subprocess.Popen(
            prefix
            + [PY, str(HERE / "bench_server.py"), "--config", cfg_path, "--no-banner"],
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
        time.sleep(0.5)
        lg_args = [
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
        out, _ = lg.communicate()
        cpu1 = _cpu(gw.pid)
        os.kill(gw.pid, signal.SIGUSR1)
        time.sleep(0.3)
        res = json.loads(out.strip().splitlines()[-1])
        st = json.load(open(os.path.join(scratch, "stats.json")))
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
            host={
                "node": platform.node(),
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
                "sqlite": __import__("sqlite3").sqlite_version,
                "limit": a.limit,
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


def _cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


if __name__ == "__main__":
    main()
