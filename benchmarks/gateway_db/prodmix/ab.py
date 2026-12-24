"""Interleaved A/B driver: for each repetition run every variant once, alternating the order.

  python ab.py --variants base=/path/treeA opt=/path/treeB --reps 5 --out r.jsonl -- <run.py args>
A variant is a source tree with packages/*/src; only PYTHONPATH differs between cells.
LIB (typing_extensions etc.) is taken from $PRODMIX_LIB.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", required=True)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--out", required=True)
ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
rest = [x for x in a.rest if x != "--"]
vs = [v.split("=", 1) for v in a.variants]
for rep in range(a.reps):
    order = vs if rep % 2 == 0 else vs[::-1]
    for name, tree in order:
        pp = ":".join(
            [
                f"{tree}/packages/llm-rosetta/src",
                f"{tree}/packages/llm-rosetta-gateway/src",
                os.environ.get("PRODMIX_LIB", ""),
            ]
        )
        env = dict(os.environ, PYTHONPATH=pp, PYTHONNOUSERSITE="1")
        print(f"== rep {rep} variant {name}", flush=True)
        subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "run.py"),
                "--label",
                name,
                "--out",
                a.out,
                *rest,
            ],
            env=env,
            check=False,
        )
