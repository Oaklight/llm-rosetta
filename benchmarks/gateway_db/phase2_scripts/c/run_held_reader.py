# ruff: noqa: E401, E501, E701, E702, E731, UP031, C901
#!/usr/bin/env python3
"""Gateway held-reader cell: run one prodmix cell (run.py --keep) while a read
snapshot is held across part of the measured window, and record the WAL trajectory.

The gateway code and prodmix run.py are unchanged; only the driver is added.
"""

import argparse, fcntl, glob, hashlib, json, os, sqlite3, subprocess, sys, threading, time

ROOT = "/tmp/gwbench-c3"
RUN_PY = os.path.join(ROOT, "harness/benchmarks/gateway_db/prodmix/run.py")


def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None


def proc_start_epoch(pid):
    try:
        rest = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        start = int(rest[19]) / os.sysconf("SC_CLK_TCK")
        btime = int(
            next(ln.split()[1] for ln in open("/proc/stat") if ln.startswith("btime"))
        )
        return btime + start
    except Exception:
        return None


def find_pid(match):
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
        if match(cmd):
            return pid, cmd
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["base", "off", "pol16"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-out", required=True)
    ap.add_argument("--duration", type=float, default=240)
    ap.add_argument("--warmup", type=float, default=20)
    ap.add_argument("--hold-s", type=float, default=90)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    scratch = os.path.join(
        ROOT, "scratch", "held-" + a.label + "-" + time.strftime("%Y%m%d-%H%M%S")
    )
    os.makedirs(scratch, exist_ok=True)
    env = dict(os.environ)
    env.update(
        PYTHONNOUSERSITE="1",
        TMPDIR=scratch,
        PYTHONPATH=":".join(
            [
                f"{ROOT}/trees/{a.variant}/packages/llm-rosetta/src",
                f"{ROOT}/trees/{a.variant}/packages/llm-rosetta-gateway/src",
                f"{ROOT}/lib",
            ]
        ),
    )
    env.pop("LLM_ROSETTA_WAL_CHECKPOINT_THRESHOLD", None)
    if a.variant == "off":
        env["LLM_ROSETTA_WAL_CHECKPOINT_THRESHOLD"] = "1099511627776"
    elif a.variant == "pol16":
        env["LLM_ROSETTA_WAL_CHECKPOINT_THRESHOLD"] = "16777216"
    lock = open(os.path.join(ROOT, "disk.lock"), "w")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    log_path = os.path.join(ROOT, "logs", f"held-{a.label}.log")
    meta_path = os.path.join(ROOT, "logs", f"held-{a.label}-meta.json")
    traj_path = os.path.join(ROOT, "logs", f"held-{a.label}-wal.jsonl")
    cmd = [
        sys.executable,
        RUN_PY,
        "--template",
        os.path.join(ROOT, "tpl"),
        "--scratch",
        scratch,
        "--gw-cpus",
        "30-32",
        "--aux-cpus",
        "33-35",
        "--limit",
        "--keep",
        "--label",
        a.label,
        "--out",
        a.raw_out,
        "--profile",
        "prod",
        "--duration",
        str(a.duration),
        "--warmup",
        str(a.warmup),
    ]
    with open(os.path.join(ROOT, "logs", "cells.log"), "a") as f:
        f.write(
            f"HELD_START {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} label={a.label} variant={a.variant} threshold={env.get('LLM_ROSETTA_WAL_CHECKPOINT_THRESHOLD', '<unset>')} scratch={scratch} hold_s={a.hold_s}\n"
        )
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, env=env, stdout=open(log_path, "w"), stderr=subprocess.STDOUT
    )
    cfg = None
    for _ in range(600):
        hits = glob.glob(os.path.join(scratch, "pmix-*/config.jsonc"))
        if hits:
            cfg = hits[0]
            break
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    if cfg is None:
        proc.wait(timeout=10)
        raise SystemExit(f"config not found; see {log_path}")
    pmix = os.path.dirname(cfg)
    data = os.path.join(pmix, "data")
    db_path = os.path.join(data, "gateway.db")
    wal_path = db_path + "-wal"
    port = json.load(open(cfg))["server"]["port"]
    gw_pid, gw_cmd = None, None
    lg_pid, lg_cmd = None, None
    t_load = None
    for _ in range(1200):
        if gw_pid is None:
            gw_pid, gw_cmd = find_pid(lambda c: "server.py" in c and cfg in c)
        if lg_pid is None:
            lg_pid, lg_cmd = find_pid(
                lambda c: "loadgen.py" in c and f"--port {port}" in c
            )
        if lg_pid is not None:
            t_load = proc_start_epoch(lg_pid) or time.time()
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    if t_load is None:
        t_load = time.time()
    samples = []
    state = {"label": "pre", "stop": False}

    def sample():
        while not state["stop"]:
            try:
                sz = os.path.getsize(wal_path)
            except OSError:
                sz = 0
            samples.append((round(time.time() - t_load, 3), sz, state["label"]))
            time.sleep(0.1)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    # wait for warm-up plus 2 s into the measured window
    while time.time() < t_load + a.warmup + 2.0 and proc.poll() is None:
        time.sleep(0.05)
    reader = None
    hold_start_s = hold_end_s = None
    wal_hold_start = wal_release = None
    try:
        if proc.poll() is None:
            reader = sqlite3.connect(db_path, timeout=10, isolation_level=None)
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM request_log").fetchone()
            hold_start_s = round(time.time() - t_load, 3)
            try:
                wal_hold_start = os.path.getsize(wal_path)
            except OSError:
                wal_hold_start = 0
            state["label"] = "hold"
            time.sleep(a.hold_s)
            try:
                wal_release = os.path.getsize(wal_path)
            except OSError:
                wal_release = 0
            hold_end_s = round(time.time() - t_load, 3)
            state["label"] = "release"
            reader.execute("COMMIT")
            reader.close()
            reader = None
        proc.wait(timeout=a.duration + a.warmup + a.hold_s + 300)
    except Exception as exc:  # noqa: BLE001
        state["label"] = f"error:{exc}"
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=30)
    state["label"] = "done"
    time.sleep(0.3)
    state["stop"] = True
    th.join(timeout=2)
    rel = []
    if hold_end_s is not None:
        for x in samples:
            rel.append(x)
    for x in samples:
        try:
            with open(traj_path, "a") as f:
                f.write(
                    json.dumps({"t_s": x[0], "wal_bytes": x[1], "state": x[2]}) + "\n"
                )
        except Exception:
            pass

    # locate post-release samples
    def wal_at(t):
        best = None
        for ts, sz, _ in samples:
            if ts <= t:
                best = sz
        return best

    peak_hold = max(
        (
            sz
            for ts, sz, st in samples
            if st in ("hold", "pre") and ts <= (hold_end_s or 0)
        ),
        default=0,
    )
    peak_all = max((sz for _, sz, _ in samples), default=0)
    block = {
        "label": a.label,
        "variant": a.variant,
        "threshold_env": env.get("LLM_ROSETTA_WAL_CHECKPOINT_THRESHOLD"),
        "scratch": scratch,
        "pmix": pmix,
        "db_path": db_path,
        "gw_pid": gw_pid,
        "gw_cmd": gw_cmd,
        "loadgen_pid": lg_pid,
        "loadgen_cmd": lg_cmd,
        "t_load_epoch": t_load,
        "hold_start_s": hold_start_s,
        "hold_end_s": hold_end_s,
        "hold_s_requested": a.hold_s,
        "wal_bytes_at_hold_start": wal_hold_start,
        "wal_bytes_max_during_hold": peak_hold,
        "wal_bytes_at_release": wal_release,
        "wal_bytes_max_all": peak_all,
        "wal_bytes_release_plus_1s": wal_at((hold_end_s or 0) + 1.0),
        "wal_bytes_release_plus_5s": wal_at((hold_end_s or 0) + 5.0),
        "wal_bytes_release_plus_15s": wal_at((hold_end_s or 0) + 15.0),
        "wal_bytes_release_plus_30s": wal_at((hold_end_s or 0) + 30.0),
        "wal_bytes_final_sample": samples[-1][1] if samples else None,
        "samples_n": len(samples),
        "trajectory_path": traj_path,
        "run_rc": proc.returncode,
        "log_path": log_path,
        "raw_out": a.raw_out,
    }
    try:
        h = hashlib.sha256()
        with open(db_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        block["db_bytes"] = os.path.getsize(db_path)
        block["db_sha256"] = h.hexdigest()
    except OSError as exc:
        block["db_hash_error"] = str(exc)
    # raw record written by run.py
    rec = None
    if os.path.exists(a.raw_out):
        lines = [ln for ln in open(a.raw_out).read().splitlines() if ln.strip()]
        if lines:
            rec = json.loads(lines[-1])
    if rec is None:
        # try the cell log stdout's last json line
        for ln in reversed((read(log_path) or "").splitlines()):
            try:
                rec = json.loads(ln)
                break
            except Exception:
                continue
    if rec is None:
        rec = {"label": a.label, "error": "no result record"}
    rec["held_reader"] = block
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    with open(meta_path, "w") as f:
        json.dump(block, f, indent=1)
    with open(os.path.join(ROOT, "logs", "cells.log"), "a") as f:
        f.write(
            f"HELD_END {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} label={a.label} rc={proc.returncode} wall_s={round(time.time() - t0, 1)}\n"
        )
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
