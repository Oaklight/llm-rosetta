#!/usr/bin/env bash
# Usage: matrix.sh OUT.jsonl LABEL   (run from the repo root with the llm-rosetta env's python)
set -u
OUT=$1; LABEL=$2; P=${PYTHON:-python}
R="$P benchmarks/gateway_db/run.py --label $LABEL --out $OUT --duration ${DUR:-8} --warmup 2 --prefill 50000"
for c in 1 8 32 64 128 256 512 1024; do
  $R --conc $c --spread        >/dev/null   # non-stream, spread, logging on
  $R --conc $c --spread --no-log >/dev/null # control: request-log write off
done
for c in 8 64 256 512; do
  $R --conc $c --stream >/dev/null           # stream, hotspot (1 key, 1 model)
  $R --conc $c --stream --spread >/dev/null  # stream, spread
  $R --conc $c                  >/dev/null   # non-stream hotspot
done
for c in 64 256; do $R --conc $c --spread --noise >/dev/null; done
echo done
