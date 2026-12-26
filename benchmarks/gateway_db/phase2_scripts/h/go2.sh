#!/bin/bash
cd /tmp/gwbench-phase2/h
export PYTHONNOUSERSITE=1 TMPDIR=$PWD PYTHONPATH=$PWD/tree/packages/llm-rosetta/src:$PWD/tree/packages/llm-rosetta-gateway/src:/tmp/gwbench-phase2/lib
P=tree/benchmarks/gateway_db/prodmix
for cell in "1 1" "5 1" "1 2" "5 2" "1 3"; do set -- $cell
 flock /tmp/gwbench-phase2/disk.lock python3 $P/run.py --template tpl1 --gw-cpus 12-14 --aux-cpus 15-17 --limit --label base-x$1 --profile prod --rate-mult $1 --duration 240 --warmup 20 --out h-base-prodmix.jsonl >/dev/null 2>&1
 sleep 10
done
echo done > go.done
