#!/bin/bash
cd /tmp/gwbench-phase2/h
export PYTHONNOUSERSITE=1 TMPDIR=$PWD PYTHONPATH=$PWD/tree/packages/llm-rosetta/src:$PWD/tree/packages/llm-rosetta-gateway/src:/tmp/gwbench-phase2/lib
P=tree/benchmarks/gateway_db/prodmix
[ -d tpl1 ] || taskset -c 12-17 python3 $P/make_db.py tpl1 --scale 1
for m in 1 5; do for rep in 1 2 3; do
 taskset -c 12-17 true
 python3 $P/run.py --template tpl1 --gw-cpus 12-14 --aux-cpus 15-17 --limit --label base-x$m --profile prod --rate-mult $m --duration 240 --warmup 20 --out h-base-prodmix.jsonl >/dev/null 2>&1
done; done
echo done > go.done
