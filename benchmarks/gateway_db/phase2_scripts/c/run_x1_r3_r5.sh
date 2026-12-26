#!/bin/bash
# Phase A: complete matched x1 base/off/pol16 reps 3-5 (240 s + 20 s warm-up, alternating order).
set -u
ROOT=/tmp/gwbench-c3
OUT=$ROOT/results/c3-x1-r3-r5.jsonl
for r in 3 4 5; do
  if [ $((r % 2)) = 1 ]; then V="base off pol16"; else V="pol16 off base"; fi
  for v in $V; do
    "$ROOT/bin/cell.sh" "$v-r$r" "$v" "$OUT" --profile prod --duration 240 --warmup 20
  done
done
echo X1_R3_R5_DONE >> "$ROOT/logs/phase.done"
