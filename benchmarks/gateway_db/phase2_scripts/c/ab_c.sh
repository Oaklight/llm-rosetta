#!/bin/bash
# matched interleaved A/B: base vs off vs pol16, one flock per cell
cd /tmp/gwbench-phase2/c
LIB=/tmp/gwbench-phase2/lib
OUT=${1:-ab_prod.jsonl}; shift
REPS=5
for r in $(seq 1 $REPS); do
  if [ $((r%2)) = 1 ]; then V="base off pol16"; else V="pol16 off base"; fi
  for v in $V; do
    export PYTHONNOUSERSITE=1 TMPDIR=$PWD PYTHONPATH=$PWD/trees/$v/packages/llm-rosetta/src:$PWD/trees/$v/packages/llm-rosetta-gateway/src:$LIB
    flock ../disk.lock python3 prodmix/benchmarks/gateway_db/prodmix/run.py --template tpl --scratch $PWD/scratch --gw-cpus 30-32 --aux-cpus 33-35 --limit --label $v-r$r --out $OUT --profile prod --duration 240 --warmup 20 "$@"
  done
done
echo DONE >> ab_c.done
