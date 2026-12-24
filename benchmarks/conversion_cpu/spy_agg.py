"""Aggregate a py-spy ``--format raw`` file: inclusive and leaf GIL share per frame.

usage: spy_agg.py file.raw [--top N] [--match substr ...]
Frames are ``function (file:line)``; inclusive shares are per function (any line).
"""

import argparse
import collections
import re

ap = argparse.ArgumentParser()
ap.add_argument("raw")
ap.add_argument("--top", type=int, default=30)
ap.add_argument("--match", nargs="*", default=[])
a = ap.parse_args()
tot = 0
incl, leaf = collections.Counter(), collections.Counter()
for line in open(a.raw):
    stack, n = line.rsplit(" ", 1)
    n = int(n)
    tot += n
    frames = stack.split(";")
    leaf[frames[-1]] += n
    seen = set()
    for f in frames:
        key = re.sub(r":\d+\)$", ")", f)
        if key not in seen:
            seen.add(key)
            incl[key] += n
print(f"samples {tot}")
print("--- inclusive")
rows = [
    (f, n) for f, n in incl.most_common() if not a.match or any(m in f for m in a.match)
]
for f, n in rows[: a.top]:
    print(f"{100 * n / tot:5.1f}% {f[:130]}")
print("--- leaf")
for f, n in leaf.most_common(a.top):
    print(f"{100 * n / tot:5.1f}% {f[:130]}")
