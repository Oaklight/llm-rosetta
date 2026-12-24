"""One prodmix cell: copy template data dir, mock upstream, instrumented gateway, open-loop load, verify.

  python run.py --template DIR --gw-cpus 18-20 --aux-cpus 21-23 --limit --label base --out r.jsonl
The gateway code is whatever PYTHONPATH points at, so an A/B driver only changes PYTHONPATH.
After the load the gateway gets SIGTERM; the runner times the graceful shutdown, then opens the
DB read-only and checks accounting (rows vs responses, usage write-backs, dumps vs injected errors).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
NKEYS, NMODELS = 32, 8


def _cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def _ncpu(spec):
    n = 0
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        n += int(hi or lo) - int(lo) + 1
    return n


def _nofile(pid):
    """Soft and hard ``Max open files`` of a process, or ``None``."""
    try:
        for ln in open(f"/proc/{pid}/limits"):
            if ln.startswith("Max open files"):
                f = ln.split()
                return [int(f[3]), int(f[4])]
    except OSError:
        pass
    return None


def _psi():
    """First line of ``/proc/pressure/io``, or ``None`` where PSI is absent."""
    try:
        return open("/proc/pressure/io").read().split("\n")[0]
    except OSError:
        return None


def _semantic(a, data, scratch, since):
    """Join persisted rows to the mock spec (``--semantic-check``); ``None`` when off."""
    if not a.semantic_check:
        return None
    sys.path.insert(0, str(HERE))
    import semantic as sem

    rows, unmatched = sem.collect(
        f"{data}/gateway.db", os.path.join(scratch, "spec.jsonl"), since
    )
    if a.semantic_rows:
        sem.dump_rows(rows, a.semantic_rows)
    return sem.summarize(rows, unmatched, a.semantic_tol_ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--template",
        required=True,
        help="data dir built by make_db.py (copied per cell)",
    )
    ap.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument(
        "--gw-cpus", default=None, help="e.g. 18-20 (taskset for the gateway)"
    )
    ap.add_argument("--aux-cpus", default=None, help="e.g. 21-23 (upstream + loadgen)")
    ap.add_argument(
        "--limit",
        action="store_true",
        help="systemd scope: CPUQuota = gw cores, MemoryMax=4G, no swap",
    )
    ap.add_argument(
        "--noise",
        action="store_true",
        help="dashboard polling + maintenance in the gateway",
    )
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument(
        "--extra-env", action="append", default=[], help="K=V passed to the gateway"
    )
    ap.add_argument("--profile", default="prod")
    ap.add_argument("--duration", type=float, default=240)
    ap.add_argument("--warmup", type=float, default=20)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--rate-mult", type=float, default=1.0)
    ap.add_argument("--tscale", type=float, default=1.0)
    ap.add_argument("--body-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--semantic-check",
        action="store_true",
        help="tag requests, join persisted rows to the mock spec and report timing/usage/profile semantics",
    )
    ap.add_argument("--semantic-tol-ms", type=float, default=250.0)
    ap.add_argument(
        "--semantic-rows",
        default=None,
        help="also dump the joined rows (for semantic_diff.py)",
    )
    a = ap.parse_args()

    scratch = tempfile.mkdtemp(prefix="pmix-", dir=a.scratch)
    data = os.path.join(scratch, "data")
    os.makedirs(data)
    for f in os.listdir(a.template):
        if f.startswith(("gateway.db", "keys.db")) and not f.endswith(("-wal", "-shm")):
            subprocess.run(
                ["cp", "--reflink=auto", os.path.join(a.template, f), data], check=True
            )
    os.sync()  # fixture copy must not leave write-back for the measured window
    keys = [f"sk-bench-{i:04d}-synthetic" for i in range(NKEYS)]
    models = [f"m{i}" for i in range(NMODELS)]
    up_port, gw_port = 20000 + os.getpid() % 2000, 22000 + os.getpid() % 2000
    cfg = {
        "config_version": 6,
        "providers": {
            "mock": {
                "type": "chat_completions",
                "api_key": "mock-key",
                "base_url": f"http://127.0.0.1:{up_port}/v1",
            }
        },
        "models": {m: "mock" for m in models},
        "server": {
            "host": "127.0.0.1",
            "port": gw_port,
            "data_dir": data,
            "request_log": {
                "success_max": 1_000_000,
                "error_max": 5000,
                "max_age_days": 15,
            },
        },
    }
    cfg_path = os.path.join(scratch, "config.jsonc")
    json.dump(cfg, open(cfg_path, "w"))
    env = dict(
        os.environ,
        BENCH_STATS_PATH=os.path.join(scratch, "stats.json"),
        BENCH_DATA_DIR=data,
        BENCH_NO_REQUEST_LOG="0",
        BENCH_NOISE="1" if a.noise else "0",
        PYTHONUNBUFFERED="1",
    )
    for kv in a.extra_env:
        k, _, v = kv.partition("=")
        env[k] = v
    ts = lambda cpus: ["taskset", "-c", cpus] if cpus else []  # noqa: E731
    procs = []
    try:
        procs.append(
            subprocess.Popen(
                ts(a.aux_cpus) + [PY, str(HERE / "upstream.py"), str(up_port)]
            )
        )
        prefix = ts(a.gw_cpus)
        if a.limit:
            n = _ncpu(a.gw_cpus) if a.gw_cpus else 3
            prefix = [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "-p",
                "MemoryMax=4G",
                "-p",
                "MemorySwapMax=0",
                "-p",
                f"CPUQuota={n * 100}%",
            ] + (["-p", f"AllowedCPUs={a.gw_cpus}"] if a.gw_cpus else [])
        load0 = open("/proc/loadavg").read().split()[:3]
        t_launch = time.time()
        gw = subprocess.Popen(
            prefix + [PY, str(HERE / "server.py"), "--config", cfg_path, "--no-banner"],
            env=env,
            stdout=open(os.path.join(scratch, "gw.log"), "w"),
            stderr=subprocess.STDOUT,
        )
        procs.append(gw)
        import socket

        for _ in range(600):
            try:
                socket.create_connection(("127.0.0.1", gw_port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise SystemExit("gateway did not start; see " + scratch + "/gw.log")
        startup_s = round(time.time() - t_launch, 2)
        time.sleep(1.0)
        psi0 = _psi()
        t_load = time.time()
        lg = subprocess.Popen(
            ts(a.aux_cpus)
            + [
                PY,
                str(HERE / "loadgen.py"),
                "--port",
                str(gw_port),
                "--keys",
                ",".join(keys),
                "--models",
                ",".join(models),
                "--profile",
                a.profile,
                "--rate",
                str(a.rate),
                "--rate-mult",
                str(a.rate_mult),
                "--duration",
                str(a.duration),
                "--warmup",
                str(a.warmup),
                "--tscale",
                str(a.tscale),
                "--body-scale",
                str(a.body_scale),
                "--seed",
                str(a.seed),
            ]
            + (
                ["--spec-out", os.path.join(scratch, "spec.jsonl")]
                if a.semantic_check
                else []
            ),
            stdout=subprocess.PIPE,
            text=True,
        )
        nofile = {"gateway": _nofile(gw.pid), "loadgen": _nofile(lg.pid)}
        time.sleep(a.warmup + 0.2)
        os.kill(gw.pid, signal.SIGUSR2)
        cpu0 = _cpu(gw.pid)
        out, _ = lg.communicate()
        cpu1 = _cpu(gw.pid)
        os.kill(gw.pid, signal.SIGUSR1)
        time.sleep(0.5)
        res = json.loads(out.strip().splitlines()[-1])
        st = json.load(open(os.path.join(scratch, "stats.json")))
        # graceful shutdown timing
        t0 = time.time()
        gw.send_signal(signal.SIGTERM)
        try:
            gw.wait(60)
            shutdown_s = round(time.time() - t0, 2)
        except Exception:
            gw.kill()
            shutdown_s = None
        # accounting check (read-only)
        db = sqlite3.connect(f"file:{data}/gateway.db?mode=ro", uri=True)
        from datetime import datetime, timezone

        since = datetime.fromtimestamp(t_load, timezone.utc).isoformat()
        q = lambda s, *p: db.execute(s, p).fetchone()[0]  # noqa: E731
        rows_new = q("select count(*) from request_log where timestamp>=?", since)
        acct = {
            "rows_new": rows_new,
            "stream_ok_null_tokens": q(
                "select count(*) from request_log where timestamp>=? and is_stream=1 and status_code<400 and total_tokens is null",
                since,
            ),
            "stream_ok_null_ttft": q(
                "select count(*) from request_log where timestamp>=? and is_stream=1 and status_code<400 and ttft_ms is null",
                since,
            ),
            "dumps_new": q(
                "select count(*) from error_dumps where timestamp>=?", since
            ),
            "rows_err_new": q(
                "select count(*) from request_log where timestamp>=? and status_code>=400",
                since,
            ),
            "db_bytes": os.path.getsize(f"{data}/gateway.db"),
            "wal_bytes_final": os.path.getsize(f"{data}/gateway.db-wal")
            if os.path.exists(f"{data}/gateway.db-wal")
            else 0,
        }
        db.close()
        semantic = _semantic(a, data, scratch, since)
        # accounting covers the whole run (warm-up included): compare with scheduled_total / responded_total
        acct["rows_missing"] = max(0, res["responded_total"] - rows_new)
        n = max(1, res["responded"])
        res.update(
            loadavg_end=open("/proc/loadavg").read().split()[:3],
            loadavg_start=load0,
            label=a.label,
            noise=a.noise,
            db=st,
            accounting=acct,
            semantic=semantic,
            nofile=nofile,
            io_psi=[psi0, _psi()],
            startup_s=startup_s,
            shutdown_s=shutdown_s,
            per_request={
                "sql_calls": round(st["calls"] / n, 2),
                "commits": round(st["commits"] / n, 3),
                "exec_ms": round(st["exec_total_s"] / n * 1e3, 3),
                "queue_wait_ms": round(st["queue_wait_total_s"] / n * 1e3, 3),
            },
            gw_cpu_s=round(cpu1 - cpu0, 2),
            measure_s=round(a.duration, 1),
            host={
                "node": platform.node(),
                "python": platform.python_version(),
                "sqlite": sqlite3.sqlite_version,
                "gw_cpus": a.gw_cpus,
                "aux_cpus": a.aux_cpus,
                "limit": a.limit,
                "pythonpath_head": os.environ.get("PYTHONPATH", "")[:120],
            },
        )
        line = json.dumps(res)
        print(line)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            open(a.out, "a").write(line + "\n")
    finally:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(5)
            except Exception:
                p.kill()
        if not a.keep:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
