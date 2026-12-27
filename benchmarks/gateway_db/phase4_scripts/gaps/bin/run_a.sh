#!/bin/bash
# Candidate A clean attribution arms: base vs write-behind 2x2 (batch 1/64 x profile path python/sql)
# plus base, x1 prod profile, 3 balanced reps, 120 s measured + 20 s warm-up, semantic check.
set -u
ROOT=/tmp/gwbench-db-gaps
cd "$ROOT"
OUT=$ROOT/results/a-attrib-x1.jsonl
cell() {
  local label=$1 variant=$2; shift 2
  "$ROOT/bin/cell.sh" "$label" "$variant" "$OUT" --profile prod --duration 120 --warmup 20 \
    --semantic-check --semantic-tol-ms 250 --semantic-rows "$ROOT/results/semrows-${label}.jsonl" "$@" \
    || echo "FAILED $label rc=$?" >> "$ROOT/logs/failures.log"
}
AENV64=(--extra-env REQUEST_LOG_FLUSH_MS=5 --extra-env REQUEST_LOG_BATCH_ROWS=64)
AENV1=(--extra-env REQUEST_LOG_FLUSH_MS=5 --extra-env REQUEST_LOG_BATCH_ROWS=1)
cell base-a-r1 base
cell py64-a-r1 a_tag "${AENV64[@]}"
cell py1-a-r1 a_b1 "${AENV1[@]}"
cell sql64-a-r1 a_sql "${AENV64[@]}"
cell sql1-a-r1 a_sql_b1 "${AENV1[@]}"
echo A_REP1_DONE >> "$ROOT/logs/phase.done"
cell sql1-a-r2 a_sql_b1 "${AENV1[@]}"
cell sql64-a-r2 a_sql "${AENV64[@]}"
cell py1-a-r2 a_b1 "${AENV1[@]}"
cell py64-a-r2 a_tag "${AENV64[@]}"
cell base-a-r2 base
echo A_REP2_DONE >> "$ROOT/logs/phase.done"
cell py1-a-r3 a_b1 "${AENV1[@]}"
cell sql64-a-r3 a_sql "${AENV64[@]}"
cell sql1-a-r3 a_sql_b1 "${AENV1[@]}"
cell base-a-r3 base
cell py64-a-r3 a_tag "${AENV64[@]}"
echo A_DONE >> "$ROOT/logs/phase.done"
