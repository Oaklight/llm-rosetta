# ruff: noqa: E401, E501, E701, E702, E731, UP031, C901
#!/usr/bin/env python3
"""Sample the gateway systemd scope cgroup and process limits while cells run."""

import glob, json, os, re, time

ROOT = "/tmp/gwbench-db-gaps"
OUT = os.path.join(ROOT, "logs", "scope_watch.jsonl")


def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None


def find_gateways():
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        pid = int(d.rsplit("/", 1)[1])
        try:
            cmd = (
                open(d + "/cmdline", "rb")
                .read()
                .replace(b"\0", b" ")
                .decode("utf-8", "replace")
                .strip()
            )
        except OSError:
            continue
        if (
            ("server.py" in cmd or "server_mp.py" in cmd)
            and "--config" in cmd
            and ROOT + "/scratch/" in cmd
        ):
            out.append((pid, cmd))
    return out


seen = {}
while True:
    now = time.time()
    for pid, cmd in find_gateways():
        cg = read(f"/proc/{pid}/cgroup") or ""
        m = re.search(r"0::(/\S+)", cg)
        path = m.group(1) if m else ""
        cgdir = "/sys/fs/cgroup" + path if path else ""
        rec = {
            "ts": round(now, 3),
            "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "pid": pid,
            "cmd": cmd,
            "cgroup": path,
            "cpu_max": read(cgdir + "/cpu.max") if cgdir else None,
            "cpuset": read(cgdir + "/cpuset.cpus.effective") if cgdir else None,
            "memory_max": read(cgdir + "/memory.max") if cgdir else None,
            "memory_swap_max": read(cgdir + "/memory.swap.max") if cgdir else None,
            "memory_current": read(cgdir + "/memory.current") if cgdir else None,
            "memory_peak": read(cgdir + "/memory.peak") if cgdir else None,
            "memory_events": read(cgdir + "/memory.events") if cgdir else None,
            "cpu_stat": read(cgdir + "/cpu.stat") if cgdir else None,
            "nofile": next(
                (
                    ln.strip()
                    for ln in (read(f"/proc/{pid}/limits") or "").splitlines()
                    if ln.startswith("Max open files")
                ),
                None,
            ),
            "cpus_allowed_list": next(
                (
                    ln.split(":", 1)[1].strip()
                    for ln in (read(f"/proc/{pid}/status") or "").splitlines()
                    if ln.startswith("Cpus_allowed_list:")
                ),
                None,
            ),
            "io_pressure": read(cgdir + "/io.pressure") if cgdir else None,
        }
        if now - seen.get(pid, 0) >= 2.0:
            seen[pid] = now
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
    time.sleep(0.5)
