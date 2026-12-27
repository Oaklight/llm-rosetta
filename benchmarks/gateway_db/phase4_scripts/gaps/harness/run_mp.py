"""One prodmix cell: copy template data dir, mock upstream, instrumented gateway, open-loop load, verify.

  python run.py --template DIR --gw-cpus 18-20 --aux-cpus 21-23 --limit --label base --out r.jsonl
The gateway code is whatever PYTHONPATH points at, so an A/B driver only changes PYTHONPATH.
After the load the gateway gets SIGTERM; the runner times the graceful shutdown, then opens the
DB read-only and checks accounting (rows vs responses, usage write-backs, dumps vs injected errors).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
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


def _scope_of(pid):
    """Cgroup scope and affinity of *pid* (evidence only)."""
    out = {"pid": pid}
    try:
        cg = open(f"/proc/{pid}/cgroup").read().strip()
        out["cgroup"] = cg
        m = re.search(r"0::(\S+)", cg)
        if m:
            base = "/sys/fs/cgroup" + m.group(1)
            for k, fn in (
                ("memory_max", "memory.max"),
                ("memory_swap_max", "memory.swap.max"),
                ("memory_current", "memory.current"),
                ("memory_peak", "memory.peak"),
                ("memory_events", "memory.events"),
                ("cpu_max", "cpu.max"),
                ("cpuset_effective", "cpuset.cpus.effective"),
            ):
                try:
                    out[k] = open(os.path.join(base, fn)).read().strip()
                except OSError:
                    out[k] = None
        st = open(f"/proc/{pid}/status").read().splitlines()
        out["cpus_allowed_list"] = next(
            (
                ln.split(":", 1)[1].strip()
                for ln in st
                if ln.startswith("Cpus_allowed_list:")
            ),
            None,
        )
        out["nofile"] = _nofile(pid)
    except OSError as exc:
        out["error"] = str(exc)
    return out


def _find_server_pids(scratch):
    """PIDs of server.py processes started for *scratch*."""
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            cmd = (
                open(d + "/cmdline", "rb")
                .read()
                .replace(b"\0", b" ")
                .decode("utf-8", "replace")
            )
        except OSError:
            continue
        if (
            ("server.py" in cmd or "server_mp.py" in cmd)
            and "--config" in cmd
            and scratch in cmd
        ):
            out.append(int(d.rsplit("/", 1)[1]))
    return sorted(out)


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


def main():  # noqa: C901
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
    ap.add_argument("--workers", type=int, default=1)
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
        if f.startswith(("gateway.db", "keys.db", "dumps.db")) and not f.endswith(
            ("-wal", "-shm")
        ):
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
            # Local harness patch (not upstream): lambda10's user systemd manager
            # delegates the memory controller but not cpu/cpuset, so CPUQuota and
            # AllowedCPUs are silently ineffective.  Pin the gateway inside the
            # scope with taskset for the isolated 3-CPU / 4-GiB envelope; the
            # MemoryMax/MemorySwapMax cgroup limits are enforced and verified.
            prefix = [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "-p",
                "MemoryMax=4G",
                "-p",
                "MemorySwapMax=0",
            ] + (["taskset", "-c", a.gw_cpus] if a.gw_cpus else [])
        load0 = open("/proc/loadavg").read().split()[:3]
        t_launch = time.time()
        gw = subprocess.Popen(
            prefix
            + [PY, str(HERE / "server_mp.py"), "--config", cfg_path, "--no-banner"]
            + (["--workers", str(a.workers)] if a.workers > 1 else []),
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
        for _ in range(600):
            if _listeners(gw_port) >= a.workers:
                break
            time.sleep(0.1)
        else:
            raise SystemExit("not all workers listening; see " + scratch + "/gw.log")
        startup_s = round(time.time() - t_launch, 2)
        time.sleep(1.0)
        srv_start = _find_server_pids(scratch)
        scope_start = _scope_of(gw.pid)
        if srv_start:
            scope_start["server_pid"] = srv_start[0]
            scope_start["server"] = _scope_of(srv_start[0])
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
        up0, lg_last = _cpu(procs[0].pid), [0.0]
        lg0 = _cpu(lg.pid)
        import threading

        def _poll():
            while lg.poll() is None:
                lg_last[0] = max(lg_last[0], _cpu(lg.pid))
                time.sleep(0.4)

        threading.Thread(target=_poll, daemon=True).start()
        out, _ = lg.communicate()
        cpu1 = _cpu(gw.pid)
        up1 = _cpu(procs[0].pid)
        os.kill(gw.pid, signal.SIGUSR1)
        # Local harness robustness fix (not upstream): under the 4 GiB scope the
        # SIGUSR1 snapshot's sorts can take longer than the original fixed 0.5 s;
        # wait up to 30 s for a parseable stats.json before failing.
        stats_file = os.path.join(scratch, "stats.json")
        st = None
        deadline = time.time() + 30.0
        while time.time() < deadline:
            try:
                if (
                    os.path.exists(stats_file) and os.path.getsize(stats_file) > 0
                ) or any(os.path.getsize(f) > 0 for f in glob.glob(stats_file + ".w*")):
                    st = _merge_stats(os.path.join(scratch, "stats.json"))
                    break
            except (ValueError, OSError):
                pass
            time.sleep(0.05)
        if st is None:
            gw_log = os.path.join(scratch, "gw.log")
            tail = ""
            if os.path.exists(gw_log):
                tail = open(gw_log).read()[-2000:]
            raise SystemExit(
                f"gateway stats.json not written within 30s (gw poll={gw.poll()}):\n{tail}"
            )
        srv_live = _find_server_pids(scratch)
        scope_live = _scope_of(gw.pid)
        if srv_live:
            scope_live["server_pid"] = srv_live[0]
            scope_live["server"] = _scope_of(srv_live[0])
        res = json.loads(out.strip().splitlines()[-1])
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
        # Local harness extension (not upstream): record both DB files and verify
        # that new error dumps' body hashes exist in the active body store.
        db_files = {
            f: os.path.getsize(os.path.join(data, f))
            for f in sorted(os.listdir(data))
            if f.endswith((".db", "-wal"))
        }
        dumps_db = os.path.join(data, "dumps.db")
        body_store = dumps_db if os.path.exists(dumps_db) else f"{data}/gateway.db"
        refs = [
            r[0]
            for r in db.execute(
                "SELECT body_hash FROM error_dumps WHERE timestamp>=? AND body_hash IS NOT NULL",
                (since,),
            )
        ]
        try:
            bdb = sqlite3.connect(f"file:{body_store}?mode=ro", uri=True)
            found = sum(
                1
                for h in refs
                if bdb.execute(
                    "SELECT 1 FROM dump_bodies WHERE hash=?", (h,)
                ).fetchone()
            )
            body_store_rows = bdb.execute(
                "SELECT COUNT(*) FROM dump_bodies"
            ).fetchone()[0]
            bdb.close()
        except Exception as exc:  # noqa: BLE001
            found = None
            body_store_rows = None
            acct["body_store_error"] = str(exc)
        acct["db_files"] = db_files
        acct["body_store"] = os.path.basename(body_store)
        acct["new_err_dump_body_refs"] = len(refs)
        acct["new_err_dump_bodies_found"] = found
        acct["body_store_rows"] = body_store_rows
        acct["dumps_db_bytes"] = db_files.get("dumps.db", 0)
        acct["dumps_wal_bytes_final"] = db_files.get("dumps.db-wal", 0)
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
            loadgen_cpu_s=round(max(0.0, lg_last[0] - lg0), 2),
            mock_cpu_s=round(up1 - up0, 2),
            workers=a.workers,
            measure_s=round(a.duration, 1),
            scope={
                "start": scope_start,
                "live": scope_live,
                "server_pids_start": srv_start,
                "server_pids_live": srv_live,
                "wrapper_pid": gw.pid,
            },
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
    """utime+stime of the process and every descendant."""
    tot = 0.0
    for p in _tree(pid):
        try:
            f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            tot += (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except Exception:
            pass
    return tot


def _listeners(port):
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


_MAXKEYS = ("p50", "p95", "p99", "max", "lag", "wal", "over")


def _merge(a, b, key=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return {
            k: _merge(a.get(k), b.get(k), k)
            if k in a and k in b
            else a.get(k, b.get(k))
            for k in {**a, **b}
        }
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return max(a, b) if any(t in key for t in _MAXKEYS) else a + b
    return a


def _merge_stats(path):
    d = os.path.dirname(path)
    files = sorted(
        os.path.join(d, f) for f in os.listdir(d) if f.startswith("stats.json.w")
    )
    if not files:
        return json.load(open(path))
    parts = [json.load(open(f)) for f in files]
    out = parts[0]
    for p in parts[1:]:
        out = _merge(out, p)
    out["workers_reporting"] = len(parts)
    out["calls_by_worker"] = [p.get("calls", 0) for p in parts]
    return out


if __name__ == "__main__":
    main()
