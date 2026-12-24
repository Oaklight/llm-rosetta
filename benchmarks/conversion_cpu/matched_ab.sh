#!/bin/bash
# usage: matched_ab.sh <name> <reps> <json c|py> <label=tree>... -- [loadgen args...]
# Matched repetitions of N variants.  Each tree is a checkout (packages/*/src) that
# PYTHONPATH selects.  The order rotates every repetition so no variant always runs
# first or last.  Output: out/<name>_<label>_r<i>.{e2e.json,sha.log,...}; the
# gateway runs on cores 4-6, the fake upstream on 7, the load generator on 8-11.
set -u
NAME=$1; REPS=$2; J=$3; shift 3
VARIANTS=(); while [ "$1" != "--" ]; do VARIANTS+=("$1"); shift; done; shift
ROOT=${ROOT:-$HOME/perf-bench}; WT=${WT:-$HOME/perf-wt}; export CFG=${CFG:-$ROOT/e2e/config_caps.jsonc}
N=${#VARIANTS[@]}
for i in $(seq 1 $REPS); do
  for j in $(seq 0 $((N - 1))); do
    pair=${VARIANTS[$(((i - 1 + j) % N))]}; L=${pair%%=*}; T=${pair#*=}
    PYTHONPATH=$T/packages/llm-rosetta/src:$T/packages/llm-rosetta-gateway/src \
      $WT/benchmarks/conversion_cpu/run_e2e.sh ${NAME}_${L}_r$i $ROOT/vbr $J "$@" >/dev/null 2>&1
  done
done
echo done > $ROOT/out/${NAME}.finished
