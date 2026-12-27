#!/bin/bash
set -u
ROOT=/tmp/gwbench-db-gaps
cd "$ROOT"
OUT=$ROOT/results/e-feasibility-DIAG.jsonl
"$ROOT/bin/cell_e.sh" e-w2-e-x1-r1 e 2 "$OUT" --profile prod --duration 120 --warmup 20 \
  --semantic-check --semantic-tol-ms 250 --semantic-rows "$ROOT/results/semrows-e-w2-e-x1-r1.jsonl" \
  || echo "FAILED e-w2-e-x1-r1 rc=$?" >> "$ROOT/logs/failures.log"
echo E2_W2_X1_DONE >> "$ROOT/logs/phase.done"
"$ROOT/bin/cell_e.sh" e-w4-e-x1-r1 e 4 "$OUT" --profile prod --duration 120 --warmup 20 \
  --semantic-check --semantic-tol-ms 250 --semantic-rows "$ROOT/results/semrows-e-w4-e-x1-r1.jsonl" \
  || echo "FAILED e-w4-e-x1-r1 rc=$?" >> "$ROOT/logs/failures.log"
echo E2_W4_X1_DONE >> "$ROOT/logs/phase.done"
OUT10=$ROOT/results/e-x10-probe-DIAG.jsonl
"$ROOT/bin/cell_e.sh" base-e-x10-r1 base 1 "$OUT10" --profile prod --rate-mult 10 --duration 100 --warmup 20 \
  --semantic-check --semantic-tol-ms 250 \
  || echo "FAILED base-e-x10-r1 rc=$?" >> "$ROOT/logs/failures.log"
echo E2_X10_BASE_DONE >> "$ROOT/logs/phase.done"
"$ROOT/bin/cell_e.sh" e-w2-e-x10-r1 e 2 "$OUT10" --profile prod --rate-mult 10 --duration 100 --warmup 20 \
  --semantic-check --semantic-tol-ms 250 \
  || echo "FAILED e-w2-e-x10-r1 rc=$?" >> "$ROOT/logs/failures.log"
echo E2_X10_W2_DONE >> "$ROOT/logs/phase.done"
if [ -f "$ROOT/logs/scope_watch.pid" ]; then kill "$(cat "$ROOT/logs/scope_watch.pid")" 2>/dev/null || true; fi
echo E_DONE >> "$ROOT/logs/phase.done"
echo E_ALL_DONE >> "$ROOT/logs/phase.done"
