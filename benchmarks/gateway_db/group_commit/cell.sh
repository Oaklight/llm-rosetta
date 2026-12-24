#!/usr/bin/env bash
# usage: cell.sh <variant tree dir> <label> <out.jsonl> <run.py args...>
# One matched cell: FD limit 65536 for gateway and loadgen, PYTHONPATH = tree only.
set -uo pipefail
R=$HOME/rosetta-gc
tree=$1; label=$2; out=$3; shift 3
ulimit -n 65536
export PYTHONNOUSERSITE=1 PYTHONPATH=$tree/packages/llm-rosetta/src:$tree/packages/llm-rosetta-gateway/src:$R/lib
python3 $R/harness/gateway_db/prodmix/run.py --template $R/tpl --scratch $R/scratch --gw-cpus 0-2 --aux-cpus 3-5 --limit --label "$label" --out "$out" "$@"
