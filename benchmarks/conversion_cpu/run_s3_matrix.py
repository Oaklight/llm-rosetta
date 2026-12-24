"""Matched-repetition driver for bench_s3.py (run on the benchmark host).

For every workload class, ``--reps`` repetitions of (cache off, cache prefix)
with the order alternating per repetition (off,prefix / prefix,off / ...), so a
slow drift of the host cannot favour one side.  Each repetition is a fresh
process (cold interpreter, cold caches), pinned to one core.  One JSON line per
run goes to ``--out``; ``summarize_s3.py`` turns it into median [min-max].
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# class name -> bench_s3.py arguments (SYNTHETIC; see workload.py)
CLASSES = {
    "short120": ["--profile", "short120", "--turns", "40"],
    "base400": ["--profile", "base400", "--turns", "24"],
    "long1000": ["--profile", "long1000", "--turns", "14"],
    "long2000": ["--profile", "long2000", "--turns", "10"],
    "long3000": ["--profile", "long3000", "--turns", "8"],
    "mixed600": ["--profile", "mixed600", "--turns", "14"],
    "mixed1200": ["--profile", "mixed1200", "--turns", "8"],
    "base400_events": [
        "--profile",
        "base400",
        "--turns",
        "40",
        "--compaction",
        "0.05",
        "--toolchange",
        "0.05",
    ],
    "mixed600_events": [
        "--profile",
        "mixed600",
        "--turns",
        "30",
        "--compaction",
        "0.05",
        "--toolchange",
        "0.05",
    ],
    # history length sweep (break-even): same base shape, growing start
    "h40": [
        "--profile",
        "base400",
        "--start-k",
        "41",
        "--n-messages",
        "140",
        "--turns",
        "40",
    ],
    "h80": [
        "--profile",
        "base400",
        "--start-k",
        "81",
        "--n-messages",
        "180",
        "--turns",
        "40",
    ],
    "h160": [
        "--profile",
        "base400",
        "--start-k",
        "161",
        "--n-messages",
        "260",
        "--turns",
        "40",
    ],
    "h240": [
        "--profile",
        "base400",
        "--start-k",
        "241",
        "--n-messages",
        "340",
        "--turns",
        "40",
    ],
    # real-traffic event rates (2.3% compaction, 2.3% tool-set change), long run
    "base400_real_events": [
        "--profile",
        "base400",
        "--start-k",
        "101",
        "--n-messages",
        "420",
        "--turns",
        "120",
        "--compaction",
        "0.023",
        "--toolchange",
        "0.023",
    ],
    "long1000_real_events": [
        "--profile",
        "long1000",
        "--turns",
        "60",
        "--compaction",
        "0.023",
        "--toolchange",
        "0.023",
    ],
    "mixed600_real_events": [
        "--profile",
        "mixed600",
        "--turns",
        "60",
        "--compaction",
        "0.023",
        "--toolchange",
        "0.023",
    ],
    # one cold request per session: the miss path with no cursor (cost of the
    # second pipeline run plus the key chain); sessions=2, turns=1
    "cold_h160": [
        "--profile",
        "base400",
        "--start-k",
        "161",
        "--n-messages",
        "260",
        "--turns",
        "1",
    ],
    "cold_long1000": ["--profile", "long1000", "--turns", "1"],
    "cold_mixed600": ["--profile", "mixed600", "--turns", "1"],
    # worst case: the tool set changes on EVERY turn, so the cursor never hits
    "h160_allmiss": [
        "--profile",
        "base400",
        "--start-k",
        "161",
        "--n-messages",
        "260",
        "--turns",
        "30",
        "--toolchange",
        "1.0",
    ],
    "long1000_allmiss": [
        "--profile",
        "long1000",
        "--turns",
        "14",
        "--toolchange",
        "1.0",
    ],
    "mixed600_allmiss": [
        "--profile",
        "mixed600",
        "--turns",
        "14",
        "--toolchange",
        "1.0",
    ],
    # the metadata resolver on (one store lookup per tool call of the prefix)
    "long1000_resolver": ["--profile", "long1000", "--turns", "14", "--resolver"],
    "mixed600_resolver": ["--profile", "mixed600", "--turns", "14", "--resolver"],
    "base400_nosession": ["--profile", "base400", "--turns", "24", "--no-session"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=list(CLASSES))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--core", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    with open(args.out, "a") as fh:
        for name in args.classes:
            for rep in range(args.reps):
                order = ["off", "prefix"] if rep % 2 == 0 else ["prefix", "off"]
                for cache in order:
                    cmd = [
                        "taskset",
                        "-c",
                        str(args.core),
                        args.python,
                        os.path.join(HERE, "bench_s3.py"),
                        *CLASSES[name],
                        "--cache",
                        cache,
                        "--label",
                        f"{name}/{cache}/{rep}",
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    line = res.stdout.strip().splitlines()[-1] if res.stdout else ""
                    try:
                        d = json.loads(line)
                    except ValueError:
                        d = {"error": (res.stderr or line)[-400:]}
                    d.update(cls=name, rep=rep, order=order.index(cache))
                    fh.write(json.dumps(d) + "\n")
                    fh.flush()


if __name__ == "__main__":
    main()
