#!/bin/bash
# Serial matrix for the pool prototype.  Run on lambda10: bash matrix_pool.sh [phase]
# Each run: 3 cores for gateway + workers, upstream fixed 1.16 s, 6 sessions, ~0.7 MB bodies.
cd "$(dirname "$0")"; R=run_pool.sh; M=$HOME/perf-pool/out/matrix.jsonl
run() { # label json pool [env...] -- loadgen args
  local label=$1 js=$2 pool=$3; shift 3
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" bash $R "$label" "$js" "$pool" "$@" 2>&1 | tail -1 | sed "s/^/$label\t/" >> $M
}
if [ "${1:-all}" = all ] || [ "$1" = rate5 ]; then
for js in c py; do
  run ${js}_inline   $js inline        X=1 -- --rate 5 --duration 60
  run ${js}_p1_aff   $js process:1     X=1 -- --rate 5 --duration 60
  run ${js}_p2_aff   $js process:2     X=1 -- --rate 5 --duration 60
done
run c_thread1      c thread:1        X=1 -- --rate 5 --duration 60
run c_p2_noaff     c process:2       LLM_ROSETTA_CONVERSION_POOL_AFFINITY=0 -- --rate 5 --duration 60
run c_p2_json      c process:2       LLM_ROSETTA_CONVERSION_POOL_WIRE=json -- --rate 5 --duration 60
run c_inline_nosess c inline         X=1 -- --rate 5 --duration 60 --no-session
run c_p2_nosess    c process:2       X=1 -- --rate 5 --duration 60 --no-session
run py_p2_noaff    py process:2      LLM_ROSETTA_CONVERSION_POOL_AFFINITY=0 -- --rate 5 --duration 60
fi
if [ "${1:-all}" = all ] || [ "$1" = stress ]; then
for rate in 10 15 20 25; do
  run s${rate}_inline c inline    X=1 -- --rate $rate --duration 40
  run s${rate}_p1     c process:1 X=1 -- --rate $rate --duration 40
  run s${rate}_p2     c process:2 X=1 -- --rate $rate --duration 40
done
fi
