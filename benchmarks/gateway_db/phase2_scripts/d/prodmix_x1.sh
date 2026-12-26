#!/bin/bash
# Candidate D acceptance experiment: matched prodmix x1 prod, 240 s + 20 s warm-up,
# 3 reps alternating base/split order.
set -u
ROOT=/tmp/gwbench-db-accept
OUT=$ROOT/results/phase2-d-lambda10-prodmix-x1.jsonl
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then V="base split"; else V="split base"; fi
  for v in $V; do
    $ROOT/bin/cell.sh "$v-r$r" "$v" "$OUT" --profile prod --duration 240 --warmup 20 \
      --semantic-check --semantic-tol-ms 250 --semantic-rows "$ROOT/results/sem-rows-$v-r$r.jsonl"
  done
done
echo D_MATRIX_DONE >> "$ROOT/logs/phase.done"
