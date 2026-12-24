#!/bin/bash
# Interleaved matched A/B on ONE host: baseline tree (no --workers) vs this tree with --workers 1..4.
# usage: matrix.sh <root> <reps> <out.jsonl> <run.py args shared by every cell...>
# Variants alternate order per repetition.  Run under: flock -x locks/host-b02 matrix.sh ...
ROOT=$1; REPS=$2; OUT=$3; shift 3
LIB=/tmp/gwbench-phase2/lib
BASE=/tmp/gwbench-phase2/base
VARS="base w1 w2 w3 w4"
for r in $(seq 1 "$REPS"); do
  V=$VARS; [ $((r % 2)) = 0 ] && V="w4 w3 w2 w1 base"
  for v in $V; do
    case $v in
      base) TREE=$BASE; W=1 ;;
      w*)   TREE=$ROOT/tree; W=${v#w} ;;
    esac
    PYTHONNOUSERSITE=1 TMPDIR=$ROOT \
    PYTHONPATH=$TREE/packages/llm-rosetta/src:$TREE/packages/llm-rosetta-gateway/src:$LIB \
    python3 $ROOT/tree/benchmarks/gateway_db/multiproc/run.py --workers $W \
      --gw-cpus ${GW_CPUS:-42-44} --other-cpus ${AUX_CPUS:-45-47} --limit --server bench_server_prof.py \
      --label "$v-r$r" --out "$OUT" "$@" > /dev/null 2> "$ROOT/out/last.err" \
      || { echo "cell $v r$r FAILED"; tail -3 "$ROOT/out/last.err"; }
    echo "done $v r$r $(date +%T)"
  done
done
