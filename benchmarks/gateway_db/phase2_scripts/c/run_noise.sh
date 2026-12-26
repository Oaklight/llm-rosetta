#!/bin/bash
# Phase C: dashboard/maintenance noise check, matched base/off/pol16, x1 240 s + 20 s warm-up, one matched repetition.
set -u
ROOT=/tmp/gwbench-c3
OUT=$ROOT/results/c3-noise.jsonl
for r in 1; do
  if [ $((r % 2)) = 1 ]; then V="base off pol16"; else V="pol16 off base"; fi
  for v in $V; do
    "$ROOT/bin/cell.sh" "$v-noise-r$r" "$v" "$OUT" --profile prod --duration 240 --warmup 20 --noise
  done
done
echo NOISE_DONE >> "$ROOT/logs/phase.done"
