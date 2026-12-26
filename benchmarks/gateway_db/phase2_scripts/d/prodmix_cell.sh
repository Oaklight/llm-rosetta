#!/bin/bash
# One matched prodmix cell for the candidate-D acceptance test (lambda10, new dir).
# usage: cell.sh LABEL VARIANT OUT [extra run.py args...]
set -u
ROOT=/tmp/gwbench-db-accept
LABEL=$1; VARIANT=$2; OUT=$3; shift 3
export PYTHONNOUSERSITE=1
export TMPDIR=$ROOT/scratch
export PYTHONPATH=$ROOT/trees/$VARIANT/packages/llm-rosetta/src:$ROOT/trees/$VARIANT/packages/llm-rosetta-gateway/src:$ROOT/lib
unset LLM_ROSETTA_SPLIT_DUMPS
TPL=$ROOT/tpl_base
case "$VARIANT" in
  base) : ;;
  split)
    export LLM_ROSETTA_SPLIT_DUMPS=1
    TPL=$ROOT/tpl_split
    ;;
  *) echo "unknown variant $VARIANT" >&2; exit 2 ;;
esac
ulimit -n 65536
cd "$ROOT"
{
  echo "CELL_START $(date -u +%FT%TZ) label=$LABEL variant=$VARIANT out=$OUT template=$TPL split_env=${LLM_ROSETTA_SPLIT_DUMPS-<unset>} nofile_soft=$(ulimit -n) loadavg=$(cat /proc/loadavg) psi_io=$(head -1 /proc/pressure/io) psi_cpu=$(head -1 /proc/pressure/cpu)"
  printf 'CELL_CMD %s\n' "python3 $ROOT/harness/benchmarks/gateway_db/prodmix/run.py --template $TPL --scratch $ROOT/scratch --gw-cpus 30-32 --aux-cpus 33-35 --limit --label $LABEL --out $OUT $*"
} >> "$ROOT/logs/cells.log"
flock "$ROOT/disk.lock" python3 "$ROOT/harness/benchmarks/gateway_db/prodmix/run.py" \
  --template "$TPL" --scratch "$ROOT/scratch" --gw-cpus 30-32 --aux-cpus 33-35 --limit \
  --label "$LABEL" --out "$OUT" "$@" > "$ROOT/logs/${LABEL}.log" 2>&1
rc=$?
{
  echo "CELL_END $(date -u +%FT%TZ) label=$LABEL rc=$rc loadavg=$(cat /proc/loadavg) psi_io=$(head -1 /proc/pressure/io) psi_cpu=$(head -1 /proc/pressure/cpu)"
} >> "$ROOT/logs/cells.log"
exit $rc
