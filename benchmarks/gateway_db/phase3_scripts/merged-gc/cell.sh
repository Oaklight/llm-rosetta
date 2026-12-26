#!/bin/bash
# One matched prodmix cell for the merged-head durable group-commit validation
# on lambda10 in isolated dir /tmp/gwbench-db-remaining.
# usage: cell.sh LABEL VARIANT OUT [extra run.py args...]
set -u
ROOT=/tmp/gwbench-db-remaining
LABEL=$1; VARIANT=$2; OUT=$3; shift 3
export PYTHONNOUSERSITE=1
export TMPDIR=$ROOT/scratch
export PYTHONPATH=$ROOT/trees/$VARIANT/packages/llm-rosetta/src:$ROOT/trees/$VARIANT/packages/llm-rosetta-gateway/src:$ROOT/lib
case "$VARIANT" in
  base|gc) : ;;
  *) echo "unknown variant $VARIANT" >&2; exit 2 ;;
esac
ulimit -n 65536
cd "$ROOT"
{
  echo "CELL_START $(date -u +%FT%TZ) label=$LABEL variant=$VARIANT out=$OUT nofile_soft=$(ulimit -n) loadavg=$(cat /proc/loadavg) psi_io=$(head -1 /proc/pressure/io) psi_cpu=$(head -1 /proc/pressure/cpu)"
  printf 'CELL_CMD %s\n' "python3 $ROOT/harness/benchmarks/gateway_db/prodmix/run.py --template $ROOT/tpl_base --scratch $ROOT/scratch --gw-cpus 30-32 --aux-cpus 33-35 --limit --label $LABEL --out $OUT $*"
} >> "$ROOT/logs/cells.log"
flock "$ROOT/disk.lock" python3 "$ROOT/harness/benchmarks/gateway_db/prodmix/run.py" \
  --template "$ROOT/tpl_base" --scratch "$ROOT/scratch" --gw-cpus 30-32 --aux-cpus 33-35 --limit \
  --label "$LABEL" --out "$OUT" "$@" > "$ROOT/logs/${LABEL}.log" 2>&1
rc=$?
{
  echo "CELL_END $(date -u +%FT%TZ) label=$LABEL rc=$rc loadavg=$(cat /proc/loadavg) psi_io=$(head -1 /proc/pressure/io) psi_cpu=$(head -1 /proc/pressure/cpu)"
} >> "$ROOT/logs/cells.log"
exit $rc
