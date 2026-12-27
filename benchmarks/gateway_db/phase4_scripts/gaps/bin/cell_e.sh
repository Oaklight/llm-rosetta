#!/bin/bash
# One E feasibility prodmix cell (multi-worker via run_mp.py) on lambda10.
# usage: cell_e.sh LABEL VARIANT WORKERS OUT [extra run_mp args...]
set -u
ROOT=/tmp/gwbench-db-gaps
LABEL=$1; VARIANT=$2; WORKERS=$3; OUT=$4; shift 4
export PYTHONNOUSERSITE=1
export TMPDIR=$ROOT/scratch
export PYTHONPATH=$ROOT/trees/$VARIANT/packages/llm-rosetta/src:$ROOT/trees/$VARIANT/packages/llm-rosetta-gateway/src:$ROOT/lib
ulimit -n 65536
cd "$ROOT"
{
  echo "CELL_START $(date -u +%FT%TZ) label=$LABEL variant=$VARIANT workers=$WORKERS out=$OUT nofile_soft=$(ulimit -n) loadavg=$(cat /proc/loadavg) psi_io=$(head -1 /proc/pressure/io) psi_cpu=$(head -1 /proc/pressure/cpu)"
  printf 'CELL_CMD %s\n' "python3 $ROOT/harness/benchmarks/gateway_db/prodmix/run_mp.py --workers $WORKERS --template $ROOT/tpl_base --scratch $ROOT/scratch --gw-cpus 30-32 --aux-cpus 33-35 --limit --label $LABEL --out $OUT $*"
} >> "$ROOT/logs/cells.log"
timeout 420 flock "$ROOT/disk.lock" python3 "$ROOT/harness/benchmarks/gateway_db/prodmix/run_mp.py" \
  --workers "$WORKERS" --template "$ROOT/tpl_base" --scratch "$ROOT/scratch" --gw-cpus 30-32 --aux-cpus 33-35 --limit \
  --label "$LABEL" --out "$OUT" "$@" > "$ROOT/logs/${LABEL}.log" 2>&1
rc=$?
{
  echo "CELL_END $(date -u +%FT%TZ) label=$LABEL rc=$rc loadavg=$(cat /proc/loadavg) psi_io=$(head -1 /proc/pressure/io) psi_cpu=$(head -1 /proc/pressure/cpu)"
} >> "$ROOT/logs/cells.log"
exit $rc
