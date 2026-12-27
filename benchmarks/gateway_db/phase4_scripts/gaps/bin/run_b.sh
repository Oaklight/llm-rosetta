#!/bin/bash
# Candidate B missing load/semantic cells: x1 quiet (3 reps) + noise (2 reps), x2-x5 (2 reps each)
# matched base vs b_tag, alternating order per rep, 30-32/33-35, FD 65536, 3 CPU / 4 GiB scope.
set -u
ROOT=/tmp/gwbench-db-gaps
cd "$ROOT"
cell() {
  local label=$1 variant=$2 out=$3; shift 3
  "$ROOT/bin/cell.sh" "$label" "$variant" "$out" --profile prod --semantic-check \
    --semantic-tol-ms 250 --semantic-rows "$ROOT/results/semrows-${label}.jsonl" "$@" \
    || echo "FAILED $label rc=$?" >> "$ROOT/logs/failures.log"
}
# x1 quiet, production peak
OUT=$ROOT/results/b-x1.jsonl
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then V="base cand"; else V="cand base"; fi
  for v in $V; do
    if [ "$v" = base ]; then T=base; else T=b_tag; fi
    cell "$v-b-x1-r$r" "$T" "$OUT" --duration 180 --warmup 20
  done
done
echo B_X1_DONE >> "$ROOT/logs/phase.done"
# x1 noise, production peak
OUT=$ROOT/results/b-x1-noise.jsonl
for r in 1 2; do
  if [ $((r % 2)) = 1 ]; then V="base cand"; else V="cand base"; fi
  for v in $V; do
    if [ "$v" = base ]; then T=base; else T=b_tag; fi
    cell "$v-b-x1noise-r$r" "$T" "$OUT" --duration 120 --warmup 20 --noise
  done
done
echo B_NOISE_DONE >> "$ROOT/logs/phase.done"
# x2-x5 onset coverage
for lv in 2 3 4 5; do
  OUT=$ROOT/results/b-x${lv}.jsonl
  for r in 1 2; do
    if [ $((r % 2)) = 1 ]; then V="base cand"; else V="cand base"; fi
    for v in $V; do
      if [ "$v" = base ]; then T=base; else T=b_tag; fi
      cell "$v-b-x${lv}-r$r" "$T" "$OUT" --duration 120 --warmup 20 --rate-mult "$lv"
    done
  done
  echo "B_X${lv}_DONE" >> "$ROOT/logs/phase.done"
done
echo B_DONE >> "$ROOT/logs/phase.done"
