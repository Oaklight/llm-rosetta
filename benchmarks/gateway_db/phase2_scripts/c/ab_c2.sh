#!/bin/bash
# remaining cells (reps 3-5), no global flock; own CPUs/scratch/ports; records concurrent load
cd /tmp/gwbench-phase2/c
LIB=/tmp/gwbench-phase2/lib
snap(){ echo "$(date +%T) $1 la=$(cut -d" " -f1-3 /proc/loadavg) io_psi=$(sed -n 1p /proc/pressure/io | cut -d" " -f2) other_gateways=$(pgrep -f "prodmix/.*(server|server_mp).py" | wc -l) other_runs=$(pgrep -f "prodmix/.*run(_mp)?.py" | wc -l)" >> cells_nolock.log; }
for r in 3 4 5; do
  if [ $((r%2)) = 1 ]; then V="base off pol16"; else V="pol16 off base"; fi
  for v in $V; do
    export PYTHONNOUSERSITE=1 TMPDIR=$PWD PYTHONPATH=$PWD/trees/$v/packages/llm-rosetta/src:$PWD/trees/$v/packages/llm-rosetta-gateway/src:$LIB
    snap "start $v-r$r"
    python3 prodmix/benchmarks/gateway_db/prodmix/run.py --template tpl --scratch $PWD/scratch --gw-cpus 30-32 --aux-cpus 33-35 --limit --label $v-r$r --out ab_prod_nolock.jsonl --profile prod --duration 240 --warmup 20
    snap "end $v-r$r"
  done
done
echo DONE >> ab_c2.done
