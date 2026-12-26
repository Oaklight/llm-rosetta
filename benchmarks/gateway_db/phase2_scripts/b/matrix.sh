#!/bin/bash
# Candidate B matched A/B on lambda10 block 24-29 (gw 24-26, aux 27-29), 3 CPU/4 GiB cgroup.
cd /tmp/gwbench-phase2/b || exit 1
export PYTHONNOUSERSITE=1 TMPDIR=$PWD PRODMIX_LIB=/tmp/gwbench-phase2/lib
mkdir -p results
BASE=/tmp/gwbench-phase2/base; CAND=$PWD/tree
COMMON="--template tpl --gw-cpus 24-26 --aux-cpus 27-29 --limit --profile prod --duration 180 --warmup 45"
for rep in 0 1 2 3 4; do
  for cond in quiet noise; do
    if [ $((rep % 2)) -eq 0 ]; then V="base=$BASE cand=$CAND"; else V="cand=$CAND base=$BASE"; fi
    EXTRA=""; [ $cond = noise ] && EXTRA="--noise"
    OUT=results/phase2-b-prodmix-$cond.jsonl
    echo "### rep=$rep cond=$cond loadavg=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)" >> results/phase2-b-progress.log
    flock /tmp/gwbench-phase2/disk.lock python3 tree/benchmarks/gateway_db/prodmix/ab.py --variants $V --reps 1 --out $OUT -- $COMMON $EXTRA >> results/phase2-b-run.log 2>&1
    sleep 10
  done
done
echo DONE >> results/phase2-b-progress.log
