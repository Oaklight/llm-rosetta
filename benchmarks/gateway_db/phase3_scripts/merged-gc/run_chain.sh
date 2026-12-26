#!/bin/bash
# Merged-head durable group-commit validation and x1-x5 onset sweep.
# x1 production peak: 3 alternating reps, 240 s + 20 s, semantic check + rows.
# calm: 2 alternating reps, 120 s + 10 s (no-low-load-penalty check).
# onset x2/x3/x4/x5: 2 alternating reps each, 120 s + 20 s (one full prod cycle), semantic check.
set -u
ROOT=/tmp/gwbench-db-remaining
mkdir -p "$ROOT/results" "$ROOT/logs" "$ROOT/scratch"

cell() {
  local label=$1 variant=$2 out=$3; shift 3
  "$ROOT/bin/cell.sh" "$label" "$variant" "$out" "$@" || echo "FAILED $label rc=$?" >> "$ROOT/logs/failures.log"
}

# x1 production peak (acceptance arm)
OUT=$ROOT/results/remaining-x1.jsonl
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then V="base gc"; else V="gc base"; fi
  for v in $V; do
    cell "$v-x1-r$r" "$v" "$OUT" --profile prod --duration 240 --warmup 20 \
      --semantic-check --semantic-tol-ms 250 --semantic-rows "$ROOT/results/semrows-$v-x1-r$r.jsonl"
  done
done
echo X1_DONE >> "$ROOT/logs/phase.done"

# calm (low-load check)
OUT=$ROOT/results/remaining-calm.jsonl
for r in 1 2; do
  if [ $((r % 2)) = 1 ]; then V="base gc"; else V="gc base"; fi
  for v in $V; do
    cell "$v-calm-r$r" "$v" "$OUT" --profile calm --duration 120 --warmup 10 \
      --semantic-check --semantic-tol-ms 250
  done
done
echo CALM_DONE >> "$ROOT/logs/phase.done"

# onset sweep x2 x3 x4 x5
for lv in 2 3 4 5; do
  OUT=$ROOT/results/remaining-x${lv}.jsonl
  for r in 1 2; do
    if [ $((r % 2)) = 1 ]; then V="base gc"; else V="gc base"; fi
    for v in $V; do
      cell "$v-x${lv}-r$r" "$v" "$OUT" --profile prod --rate-mult "$lv" --duration 120 --warmup 20 \
        --semantic-check --semantic-tol-ms 250
    done
  done
  echo "X${lv}_DONE" >> "$ROOT/logs/phase.done"
done
echo CHAIN_DONE >> "$ROOT/logs/phase.done"
