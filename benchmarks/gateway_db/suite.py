"""Matched A/B suite: run every cell on each variant tree, interleaved, N repetitions.

Usage: python suite.py ROOT PROFILE REPS [--template-db DIR]
  ROOT has base/ and opt/ source trees (packages/*/src), a benchmarks/gateway_db harness,
  and results/.  PROFILE is "open" (no cgroup, 50k-row prefill) or "prod" (3 CPU / 4 GiB
  scope, synthetic multi-GiB-class DB copied per cell).
Cell order is shuffled per repetition with a fixed seed; base/opt alternate within a cell.
"""

import os
import random
import subprocess
import sys
import time

root, profile, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
tmpl = (
    sys.argv[sys.argv.index("--template-db") + 1]
    if "--template-db" in sys.argv
    else None
)
PY = sys.executable
RUN = os.path.join(root, "benchmarks/gateway_db/run.py")
if profile == "open":
    cells = [
        ["--conc", str(c), "--spread"] for c in (1, 8, 32, 64, 128, 256, 512, 1024)
    ]
    cells += (
        [
            ["--conc", str(c), "--stream", s]
            for c in (8, 64, 256)
            for s in ([], ["--spread"])
        ]
        if False
        else []
    )
    for c in (8, 64, 256):
        cells += [
            ["--conc", str(c), "--stream"],
            ["--conc", str(c), "--stream", "--spread"],
            ["--conc", str(c)],
        ]
    cells += [["--conc", str(c), "--spread", "--noise"] for c in (64, 256)]
    cells += [["--conc", "64", "--spread", "--no-log"]]
    extra = ["--prefill", "50000", "--duration", "10", "--warmup", "2"]
elif (
    profile == "open3"
):  # three-way follow-up: base vs opt vs opt2 on the cells that mattered
    cells = [["--conc", str(c), "--spread"] for c in (8, 64, 256, 1024)]
    cells += [
        ["--conc", "64", "--stream", "--spread"],
        ["--conc", "256", "--spread", "--noise"],
    ]
    extra = ["--prefill", "50000", "--duration", "10", "--warmup", "2"]
else:
    cells = [["--conc", str(c), "--spread", "--noise"] for c in (8, 64, 256)]
    cells += [
        ["--conc", "64", "--stream", "--spread", "--noise"],
        ["--conc", "64", "--noise"],
    ]
    extra = ["--limit", "--duration", "15", "--warmup", "3"] + (
        ["--template-db", tmpl] if tmpl else []
    )
rng = random.Random(1234)
out = os.path.join(root, "results", os.environ.get("OUT_NAME", f"{profile}.jsonl"))
total = reps * len(cells) * len(os.environ.get("VARIANTS", "base,opt").split(","))
n = 0
for rep in range(reps):
    order = cells[:]
    rng.shuffle(order)
    for cell in order:
        variants = os.environ.get("VARIANTS", "base,opt").split(",")
        if rep % 2:
            variants = variants[::-1]
        for v in variants:
            n += 1
            env = dict(
                os.environ,
                PYTHONNOUSERSITE="1",
                PYTHONPATH=f"{root}/{v}/packages/llm-rosetta/src:{root}/{v}/packages/llm-rosetta-gateway/src:{root}/lib",
            )
            label = f"{v}|{profile}|rep{rep}|{' '.join(cell)}"
            t = time.time()
            p = subprocess.run(
                [PY, RUN, "--label", label, "--out", out, "--seed", str(rep + 1)]
                + cell
                + extra,
                env=env,
                capture_output=True,
                text=True,
            )
            print(
                f"[{n}/{total}] {label} rc={p.returncode} {time.time() - t:.0f}s",
                flush=True,
            )
            if p.returncode:
                print(p.stderr[-800:], flush=True)
print("SUITE DONE", profile, flush=True)
