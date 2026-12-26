#!/bin/bash
# Phase B: matched x5 and x10 base/off/pol16, prod profile, 120 s + 20 s warm-up, 3 reps, alternating order.
set -u
ROOT=/tmp/gwbench-c3
OUT=$ROOT/results/c3-x5-x10.jsonl
for level in 5 10; do
  for r in 1 2 3; do
    if [ $((r % 2)) = 1 ]; then V="base off pol16"; else V="pol16 off base"; fi
    for v in $V; do
      "$ROOT/bin/cell.sh" "$v-x$level-r$r" "$v" "$OUT" --profile prod --rate-mult "$level" --duration 120 --warmup 20
    done
  done
done
echo X5_X10_DONE >> "$ROOT/logs/phase.done"
