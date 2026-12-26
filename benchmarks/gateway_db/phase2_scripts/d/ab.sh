#!/bin/bash
# ab.sh SCEN LOGRPS DUMPRPS REPS  — matched interleaved A/B on lambda10 (cpus 36-41)
cd /tmp/gwbench-phase2/d
export PYTHONNOUSERSITE=1 PYTHONPATH=tree/packages/llm-rosetta/src:tree/packages/llm-rosetta-gateway/src:../lib
out=res_$1.jsonl
for rep in $(seq 1 $4); do
  if [ $((rep % 2)) -eq 1 ]; then order="base split"; else order="split base"; fi
  for v in $order; do
    rm -rf run && cp -r tmpl_$v run && sync && sleep 2
    flag=""; [ $v = split ] && flag="--split"
    la=$(cut -d' ' -f1 /proc/loadavg)
    systemd-run --user --scope -q -p AllowedCPUs=36-38 -p CPUQuota=300% -p MemoryMax=4G -p MemorySwapMax=0 \
      python3 tree/benchmarks/gateway_db/dumpsplit/bench.py run run --label $v --seconds 30 --log-rps $2 --dump-rps $3 --seed $rep $flag \
      | python3 -c "import sys,json;d=json.loads(sys.stdin.read());d.update(host='lambda10',scen='$1',rep=$rep,loadavg=$la);print(json.dumps(d))" >> $out
    rm -rf run
  done
done
