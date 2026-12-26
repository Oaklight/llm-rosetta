#!/bin/bash
# stall.sh N : baseline-only cells with an event trace (lambda10, cpus 36-41)
cd /tmp/gwbench-phase2/d
export PYTHONNOUSERSITE=1 PYTHONPATH=tree/packages/llm-rosetta/src:tree/packages/llm-rosetta-gateway/src:../lib
for rep in $(seq 1 $1); do
  rm -rf run && cp -r tmpl_base run && sync && sleep 2
  la=$(cut -d' ' -f1 /proc/loadavg)
  systemd-run --user --scope -q -p AllowedCPUs=36-38 -p CPUQuota=300% -p MemoryMax=4G -p MemorySwapMax=0 python3 tree/benchmarks/gateway_db/dumpsplit/bench.py run run --label base --seconds 40 --log-rps 44 --dump-rps 0.66 --seed $rep --events ev_$rep.json \
    | python3 -c "import sys,json;d=json.loads(sys.stdin.read());d.update(host='lambda10',scen='stall',rep=$rep,loadavg=$la);print(json.dumps(d))" >> res_stall.jsonl
  rm -rf run
done
