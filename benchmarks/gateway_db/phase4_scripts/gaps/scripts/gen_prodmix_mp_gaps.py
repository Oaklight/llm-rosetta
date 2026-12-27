"""Derive ``run_mp.py`` / ``server_mp.py`` next to the coordinator's prodmix harness.

The shared prodmix files stay untouched; this script writes two generated
siblings that add ``--workers N`` (a supervisor with N SO_REUSEPORT workers):
per-worker stats files merged into one record, a wait until all N workers
listen, CPU summed over the process tree, loadgen/mock CPU per cell.

    python gen_prodmix_mp.py <path to benchmarks/gateway_db/prodmix>
"""

from __future__ import annotations

import sys
from pathlib import Path

SERVER = '''"""prodmix server.py for ``--workers N``: one stats file per worker."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server  # noqa: E402,F401  (patches bench_server's snapshot/reset)
import bench_server as B  # noqa: E402

_dump = B.dump


def dump(*a):
    idx, base = os.environ.get("LLM_ROSETTA_WORKER_INDEX"), os.environ.get("BENCH_STATS_PATH")
    if idx is None or not base:
        return _dump(*a)
    os.environ["BENCH_STATS_PATH"] = f"{base}.w{idx}"
    try:
        _dump(*a)
    finally:
        os.environ["BENCH_STATS_PATH"] = base


B.dump = dump
if __name__ == "__main__":
    sys.exit(B.main())
'''

HELPERS = '''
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
        return {k: _merge(a.get(k), b.get(k), k) if k in a and k in b else a.get(k, b.get(k)) for k in {**a, **b}}
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return max(a, b) if any(t in key for t in _MAXKEYS) else a + b
    return a


def _merge_stats(path):
    d = os.path.dirname(path)
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("stats.json.w"))
    if not files:
        return json.load(open(path))
    parts = [json.load(open(f)) for f in files]
    out = parts[0]
    for p in parts[1:]:
        out = _merge(out, p)
    out["workers_reporting"] = len(parts)
    out["calls_by_worker"] = [p.get("calls", 0) for p in parts]
    return out

'''


def patch(run: str) -> str:
    def sub(old: str, new: str) -> None:
        nonlocal run
        if old not in run:
            raise SystemExit(f"prodmix run.py changed; cannot find: {old[:60]!r}")
        run = run.replace(old, new, 1)

    sub(
        '    ap.add_argument("--profile"',
        '    ap.add_argument("--workers", type=int, default=1)\n    ap.add_argument("--profile"',
    )
    sub(
        'str(HERE / "server.py"), "--config", cfg_path, "--no-banner"]',
        'str(HERE / "server_mp.py"), "--config", cfg_path, "--no-banner"]\n            + (["--workers", str(a.workers)] if a.workers > 1 else [])',
    )
    sub(
        "        startup_s = round(time.time() - t_launch, 2)",
        '        for _ in range(600):\n            if _listeners(gw_port) >= a.workers:\n                break\n            time.sleep(0.1)\n        else:\n            raise SystemExit("not all workers listening; see " + scratch + "/gw.log")\n        startup_s = round(time.time() - t_launch, 2)',
    )
    sub(
        "        cpu0 = _cpu(gw.pid)\n",
        "        cpu0 = _cpu(gw.pid)\n        up0, lg_last = _cpu(procs[0].pid), [0.0]\n        lg0 = _cpu(lg.pid)\n        import threading\n\n        def _poll():\n            while lg.poll() is None:\n                lg_last[0] = max(lg_last[0], _cpu(lg.pid))\n                time.sleep(0.4)\n\n        threading.Thread(target=_poll, daemon=True).start()\n",
    )
    sub(
        "        cpu1 = _cpu(gw.pid)\n",
        "        cpu1 = _cpu(gw.pid)\n        up1 = _cpu(procs[0].pid)\n",
    )
    sub(
        "st = json.load(open(stats_file))",
        'st = _merge_stats(os.path.join(scratch, "stats.json"))',
    )
    sub(
        'if "server.py" in cmd and "--config" in cmd and scratch in cmd:',
        'if ("server.py" in cmd or "server_mp.py" in cmd) and "--config" in cmd and scratch in cmd:',
    )
    sub(
        "if os.path.exists(stats_file) and os.path.getsize(stats_file) > 0:",
        'if (os.path.exists(stats_file) and os.path.getsize(stats_file) > 0) or any(os.path.getsize(f) > 0 for f in glob.glob(stats_file + ".w*")):',
    )
    sub(
        "            gw_cpu_s=round(cpu1 - cpu0, 2),",
        "            gw_cpu_s=round(cpu1 - cpu0, 2),\n            loadgen_cpu_s=round(max(0.0, lg_last[0] - lg0), 2),\n            mock_cpu_s=round(up1 - up0, 2),\n            workers=a.workers,",
    )
    sub('if __name__ == "__main__":', HELPERS + 'if __name__ == "__main__":')
    return run


def main() -> None:
    d = Path(sys.argv[1])
    (d / "server_mp.py").write_text(SERVER)
    (d / "run_mp.py").write_text(patch((d / "run.py").read_text()))
    print("wrote", d / "run_mp.py", d / "server_mp.py")


if __name__ == "__main__":
    main()
