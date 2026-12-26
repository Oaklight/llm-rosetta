#!/bin/bash
# Phase D: held-reader gateway cells, base -> off -> pol16, x1 prod 240 s + 20 s warm-up, 90 s reader hold.
set -u
ROOT=/tmp/gwbench-c3
OUT=$ROOT/results/c3-held-reader.jsonl
RAW=$ROOT/results/c3-held-reader-raw.jsonl
for v in base off pol16; do
  python3 "$ROOT/bin/run_held_reader.py" --variant "$v" --label "$v-held" --out "$OUT" --raw-out "$RAW" \
    --duration 240 --warmup 20 --hold-s 90
done
echo HELD_DONE >> "$ROOT/logs/phase.done"
