#!/bin/bash
# Candidate D failure-recovery experiments (persistence/prototype level), isolated 3 CPU / 4 GiB scope.
set -u
ROOT=/tmp/gwbench-db-gaps
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$ROOT/trees/d/packages/llm-rosetta/src:$ROOT/trees/d/packages/llm-rosetta-gateway/src:$ROOT/lib
ulimit -n 65536
cd "$ROOT"
mkdir -p d-runs/crash d-runs/sweep d-runs/wal d-runs/prune d-runs/prune5 d-runs/backup
scope() {
  systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- taskset -c 30-32 "$@"
}
echo D_START $(date -u +%FT%TZ) >> logs/phase.done
scope python3 scripts/d_crash_recovery.py --workdir d-runs/crash --trials 5 --base-trials 2 --target-acks 60 > logs/d-crash-recovery.log 2>&1
echo "D_CRASH rc=$?" >> logs/phase.done
scope python3 scripts/d_sweep_crash.py --workdir d-runs/sweep --n-orphans 30000 --n-refs 100 --trials 4 > logs/d-sweep-crash.log 2>&1
echo "D_SWEEP rc=$?" >> logs/phase.done
scope python3 scripts/d_wal_sample.py --workdir d-runs/wal --rows 500 --body-bytes 65536 > logs/d-wal-sample.log 2>&1
echo "D_WAL rc=$?" >> logs/phase.done
scope python3 scripts/d_prune_bench.py --workdir d-runs/prune --cap 10000 --inserts 300 --modes unique,shared --out d_prune_bench_1x.json > logs/d-prune-1x.log 2>&1
echo "D_PRUNE1X rc=$?" >> logs/phase.done
scope python3 scripts/d_prune_bench.py --workdir d-runs/prune5 --cap 50000 --inserts 50 --modes unique --out d_prune_bench_5x.json > logs/d-prune-5x.log 2>&1
echo "D_PRUNE5X rc=$?" >> logs/phase.done
scope python3 scripts/d_backup_bench.py --workdir d-runs/backup --template "$ROOT/tpl_base" --label base1x > logs/d-backup-base1x.log 2>&1
echo "D_BACKUP_BASE rc=$?" >> logs/phase.done
scope python3 scripts/d_backup_bench.py --workdir d-runs/backup --template "$ROOT/tpl_split" --label split1x --split > logs/d-backup-split1x.log 2>&1
echo "D_BACKUP_SPLIT rc=$?" >> logs/phase.done
echo D_DONE >> logs/phase.done
