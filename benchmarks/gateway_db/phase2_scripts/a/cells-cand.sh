#!/usr/bin/env bash
# candidate-only cells (base cells already valid); usage: cells-cand.sh <suffix> <reps> <run.py args>
sfx=$1 reps=$2; shift 2
A=/tmp/gwbench-phase2/a; LIB=/tmp/gwbench-phase2/lib; CAND=$A/tree
export TMPDIR=$A PYTHONNOUSERSITE=1
for r in $(seq 1 $reps); do
  PYTHONPATH=$CAND/packages/llm-rosetta/src:$CAND/packages/llm-rosetta-gateway/src:$LIB flock /tmp/gwbench-phase2/disk.lock python3 $CAND/benchmarks/gateway_db/prodmix/run.py --template $A/tpl --gw-cpus 18-20 --aux-cpus 21-23 --limit --label gc5 --out $A/results/phase2-a-prodmix-$sfx-gc5.jsonl --extra-env REQUEST_LOG_FLUSH_MS=5 "$@" >> $A/cells-cand-$sfx.log 2>&1
done
