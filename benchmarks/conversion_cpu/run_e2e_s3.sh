#!/bin/bash
# usage: run_e2e_s3.sh <label> <venv> <off|prefix> [loadgen args...]   (DIGESTS=<file> keeps the sha1 of each upstream body)
# S3 end-to-end: gateway (optionally with the prefix-cache experiment) + fake upstream + open-loop load.
# Cores: GWC gateway (3), UPC upstream, LGC load generator.  Experiment only.
set -u
LABEL=$1; VENV=$2; MODE=$3; shift 3
ROOT=${ROOT:-$HOME/perf-s3}; WT=${WT:-$HOME/perf-s3/src}
GWC=${GWC:-16-18}; UPC=${UPC:-19}; LGC=${LGC:-20-23}; PORT=${PORT:-18280}; UPPORT=${UPPORT:-18281}
OUT=$ROOT/out; mkdir -p $OUT $ROOT/e2e
sed "s/18081/$UPPORT/" $HOME/perf-bench/e2e/config.jsonc > $ROOT/e2e/config-$LABEL.jsonc
export LLM_ROSETTA_HOME=$ROOT/e2e/home-$LABEL; rm -rf $LLM_ROSETTA_HOME; mkdir -p $LLM_ROSETTA_HOME
# off|prefix: the gateway setting ``server.prefix_cache.enabled`` (default off).
if [ "$MODE" = prefix ]; then
  python3 - "$ROOT/e2e/config-$LABEL.jsonc" <<'PY'
import json, sys
p = sys.argv[1]
cfg = json.load(open(p))
cfg.setdefault("server", {})["prefix_cache"] = {"enabled": True}
json.dump(cfg, open(p, "w"))
PY
fi
taskset -c $UPC $HOME/perf-bench/vbr/bin/python $WT/benchmarks/conversion_cpu/fake_upstream.py --port $UPPORT --log $OUT/$LABEL.upstream.log --digests ${DIGESTS:-/dev/null} ${UPSTREAM_ARGS:-} >/dev/null 2>&1 & UP=$!
taskset -c $GWC $VENV/bin/python -c "import sys; from llm_rosetta_gateway import main; sys.argv=['g','--config','$ROOT/e2e/config-$LABEL.jsonc','--host','127.0.0.1','--port','$PORT','--no-banner','--data-dir','$LLM_ROSETTA_HOME']; raise SystemExit(main())" >$OUT/$LABEL.gw.log 2>&1 & GW=$!
for i in $(seq 60); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; sleep 0.3; done
taskset -c $LGC $HOME/perf-bench/vbr/bin/python $WT/benchmarks/conversion_cpu/loadgen.py --url http://127.0.0.1:$PORT --pid $GW --label $LABEL --out $OUT/$LABEL.e2e.json "$@" 2>&1 | grep -v '^encoded'
kill $GW $UP 2>/dev/null; sleep 2; kill -9 $GW $UP 2>/dev/null
