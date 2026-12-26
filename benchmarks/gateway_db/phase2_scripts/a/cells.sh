#!/usr/bin/env bash
# usage: cells.sh <label-suffix> <reps> <extra run.py args...>   (runs on lambda10, block 18-23)
set -u
sfx=$1 reps=$2; shift 2
A=/tmp/gwbench-phase2/a; LIB=/tmp/gwbench-phase2/lib
BASE=/tmp/gwbench-phase2/base; CAND=$A/tree
out=$A/results/phase2-a-prodmix-$sfx.jsonl
export TMPDIR=$A PYTHONNOUSERSITE=1
cell() { # name tree flush
  PYTHONPATH=$2/packages/llm-rosetta/src:$2/packages/llm-rosetta-gateway/src:$LIB \
  flock /tmp/gwbench-phase2/disk.lock \
  python3 $CAND/benchmarks/gateway_db/prodmix/run.py --template $A/tpl --gw-cpus 18-20 --aux-cpus 21-23 --limit \
    --label "$1" --out "$out" --extra-env REQUEST_LOG_FLUSH_MS=$3 "${@:4}" >> $A/cells-$sfx.log 2>&1
}
for r in $(seq 1 $reps); do
  if (( r % 2 )); then cell base $BASE 0 "$@"; cell gc5 $CAND 5 "$@"; else cell gc5 $CAND 5 "$@"; cell base $BASE 0 "$@"; fi
done
echo done >> $A/cells-$sfx.log
