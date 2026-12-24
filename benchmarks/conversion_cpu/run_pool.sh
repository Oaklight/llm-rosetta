#!/bin/bash
# usage: run_pool.sh <label> <json c|py> <pool spec> [loadgen args...]
# Gateway + workers share cores 4-6 (the 3-CPU budget); fake upstream core 7; loadgen cores 8-11.
# POOL env: extra LLM_ROSETTA_CONVERSION_POOL_* variables are inherited from the caller.
set -u
GWC=${GW_CORES:-4-6}; UPC=${UP_CORE:-7}; LGC=${LG_CORES:-8-11}; GP=${GPORT:-18080}; UP_PORT=${UPORT:-18081}
LABEL=$1; JSONMODE=$2; POOL=$3; shift 3
ROOT=${ROOT:-$HOME/perf-pool}; VENV=$ROOT/venv; WT=${WT:-$ROOT/wt}
OUT=${OUT:-$ROOT/out}; mkdir -p $OUT; export LLM_ROSETTA_HOME=$ROOT/home-$LABEL; rm -rf $LLM_ROSETTA_HOME; mkdir -p $LLM_ROSETTA_HOME
export LLM_ROSETTA_CONVERSION_POOL=$POOL LLM_ROSETTA_CONVERSION_POOL_STATS=$OUT/$LABEL.pool.json
PRE="import sys; "
# spawned workers do not inherit the _json block; a sitecustomize-free way is PYTHONSTARTUP-less: set it via env hook
if [ "$JSONMODE" = py ]; then export PYTHONPATH=$ROOT/nojson:${PYTHONPATH:-}; fi
sed "s/18081/$UP_PORT/" ${CFG:-$ROOT/config.jsonc} > $OUT/$LABEL.config.jsonc; CFG=$OUT/$LABEL.config.jsonc
taskset -c $UPC $VENV/bin/python $WT/benchmarks/conversion_cpu/fake_upstream.py --port $UP_PORT --log $OUT/$LABEL.upstream.log --digests $OUT/$LABEL.digests >/dev/null 2>&1 & UP=$!
taskset -c $GWC ${SPYCMD:-} $VENV/bin/python -c "${PRE}from llm_rosetta_gateway import main; sys.argv=['g','--config','${CFG:-$ROOT/config.jsonc}','--host','127.0.0.1','--port','$GP','--no-banner','--data-dir','$LLM_ROSETTA_HOME']; raise SystemExit(main())" >$OUT/$LABEL.gw.log 2>&1 & GW=$!
if [ -n "${SPY:-}" ]; then sleep 4; REAL=$(pgrep -P $GW | head -1); fi
for i in $(seq 60); do curl -s -o /dev/null http://127.0.0.1:$GP/health && break; sleep 0.3; done
taskset -c $LGC $VENV/bin/python $WT/benchmarks/conversion_cpu/loadgen.py --url http://127.0.0.1:$GP --pid ${REAL:-$GW} --label $LABEL --out $OUT/$LABEL.e2e.json "$@" 2>&1 | grep -v '^encoded'
sleep 2.5
kill $GW $UP 2>/dev/null; sleep 2; kill -9 $GW $UP 2>/dev/null; pkill -f "multiprocessing.spawn.*$LABEL" 2>/dev/null; true
