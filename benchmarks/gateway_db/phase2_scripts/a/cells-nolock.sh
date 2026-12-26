#!/usr/bin/env bash
# candidate-only cells, NO disk.lock (user order); records concurrency + IO counters per cell
# usage: cells-nolock.sh <suffix> <reps> <run.py args>
sfx=$1 reps=$2; shift 2
A=/tmp/gwbench-phase2/a; LIB=/tmp/gwbench-phase2/lib; CAND=$A/tree
export TMPDIR=$A PYTHONNOUSERSITE=1
snap() { python3 - <<PY
import json,time
d={}
for l in open("/proc/diskstats"):
    f=l.split()
    if f[2] in ("md126","sda","sdb"): d[f[2]]={"w_ios":int(f[7]),"w_sec":int(f[9]),"w_ms":int(f[10]),"io_ticks":int(f[12])}
print(json.dumps({"t":time.time(),"disk":d,"psi_io":open("/proc/pressure/io").read().split("\n")[0],"load":open("/proc/loadavg").read().split()[:3],
 "concurrent":[open("/proc/%s/cmdline"%p).read().replace("\0"," ")[-150:] for p in __import__("os").listdir("/proc") if p.isdigit() and "prodmix/run.py" in (open("/proc/%s/cmdline"%p).read() if __import__("os").access("/proc/%s/cmdline"%p,4) else "")]}))
PY
}
for r in $(seq 1 $reps); do
  s=$(snap)
  PYTHONPATH=$CAND/packages/llm-rosetta/src:$CAND/packages/llm-rosetta-gateway/src:$LIB python3 $CAND/benchmarks/gateway_db/prodmix/run.py --template $A/tpl --gw-cpus 18-20 --aux-cpus 21-23 --limit --label gc5 --out $A/results/phase2-a-prodmix-$sfx-gc5.jsonl --extra-env REQUEST_LOG_FLUSH_MS=5 "$@" >> $A/cells-cand-$sfx.log 2>&1
  e=$(snap)
  echo "{\"cell\":$r,\"start\":$s,\"end\":$e}" >> $A/results/phase2-a-prodmix-$sfx-concurrency.jsonl
done
