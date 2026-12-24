#!/bin/bash
# usage: run_e2e.sh <label> <venv> <json c|py> [loadgen args...]
# Gateway pinned to GW_CORES (default 4-6), fake upstream UP_CORES (7), load generator LG_CORES (8-11).
# UPSTREAM_ARGS passes flags to fake_upstream.py (e.g. "--shape realistic --chunks 400 --gap 0").
# GWPORT / UPPORT move the gateway and upstream ports (the config's base_url must match UPPORT).
# TREE selects the source tree on PYTHONPATH (A/B of two checkouts).
set -u
[ -n "${TREE:-}" ] && export PYTHONPATH=$TREE/packages/llm-rosetta/src:$TREE/packages/llm-rosetta-gateway/src
LABEL=$1; VENV=$2; JSONMODE=$3; shift 3
ROOT=${ROOT:-$HOME/perf-bench}; WT=${WT:-$HOME/perf-wt}
OUT=$ROOT/out; mkdir -p $OUT; export LLM_ROSETTA_HOME=$ROOT/e2e/home-$LABEL; rm -rf $LLM_ROSETTA_HOME; mkdir -p $LLM_ROSETTA_HOME
# ptrace_scope=1 forbids attaching to a non-child, so with SPY=1 py-spy starts the gateway itself.
SPYCMD=""
if [ -n "${SPY:-}" ]; then SPYCMD="$ROOT/vbr/bin/py-spy record -d 200 -r 100 --nonblocking --gil -f raw -o $ROOT/out/$LABEL.spy.raw --"; fi
taskset -c ${UP_CORES:-7} $ROOT/vbr/bin/python $WT/benchmarks/conversion_cpu/fake_upstream.py --port ${UPPORT:-18081} ${UPSTREAM_ARGS:-} --log $OUT/$LABEL.upstream.log --digests $OUT/$LABEL.sha.log >/dev/null 2>&1 & UP=$!
if [ "$JSONMODE" = py ]; then
  taskset -c ${GW_CORES:-4-6} $SPYCMD $VENV/bin/python -c "import sys; sys.modules['_json']=None; from llm_rosetta_gateway import main; sys.argv=['g','--config','${CFG:-$ROOT/e2e/config.jsonc}','--host','127.0.0.1','--port','${GWPORT:-18080}','--no-banner','--data-dir','$LLM_ROSETTA_HOME']; raise SystemExit(main())" >$OUT/$LABEL.gw.log 2>&1 & GW=$!
else
  taskset -c ${GW_CORES:-4-6} $SPYCMD $VENV/bin/python -c "import sys; from llm_rosetta_gateway import main; sys.argv=['g','--config','${CFG:-$ROOT/e2e/config.jsonc}','--host','127.0.0.1','--port','${GWPORT:-18080}','--no-banner','--data-dir','$LLM_ROSETTA_HOME']; raise SystemExit(main())" >$OUT/$LABEL.gw.log 2>&1 & GW=$!
fi
if [ -n "${SPY:-}" ]; then sleep 3; REAL=$(pgrep -P $GW | head -1); else REAL=$GW; fi
for i in $(seq 50); do curl -s -o /dev/null http://127.0.0.1:${GWPORT:-18080}/health && break; sleep 0.3; done
curl -s http://127.0.0.1:${GWPORT:-18080}/health | head -c 100; echo
taskset -c ${LG_CORES:-8-11} $ROOT/vbr/bin/python $WT/benchmarks/conversion_cpu/loadgen.py --url http://127.0.0.1:${GWPORT:-18080} --pid $REAL --label $LABEL --out $OUT/$LABEL.e2e.json "$@" 2>&1 | grep -v '^encoded' 
kill ${REAL:-$GW} $UP 2>/dev/null; sleep 3; kill -9 $GW ${REAL:-$GW} $UP 2>/dev/null
