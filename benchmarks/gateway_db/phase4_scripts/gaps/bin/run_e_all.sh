#!/bin/bash
# Candidate E invariant re-check + prodmix feasibility cells, isolated 3 CPU / 4 GiB scope.
set -u
ROOT=/tmp/gwbench-db-gaps
cd "$ROOT"
mkdir -p trees/e/tests/gateway
cp scripts/invariants_xfail.py trees/e/tests/gateway/test_multiproc_invariants.py
sha256sum trees/e/tests/gateway/test_multiproc_invariants.py > logs/e-invariants-sha.txt
echo E_PREP_START $(date -u +%FT%TZ) >> logs/phase.done
(
  cd trees/e
  PYTHONPATH=$ROOT/trees/e/packages/llm-rosetta/src:$ROOT/trees/e/packages/llm-rosetta-gateway/src:$ROOT/lib \
    python3 -m pytest -q tests/gateway/test_multiproc_invariants.py
) > logs/e-invariants.log 2>&1
echo "E_INVARIANTS rc=$?" >> logs/phase.done
python3 scripts/gen_prodmix_mp_gaps.py "$ROOT/harness/benchmarks/gateway_db/prodmix" > logs/e-gen.log 2>&1
sha256sum harness/benchmarks/gateway_db/prodmix/run_mp.py harness/benchmarks/gateway_db/prodmix/server_mp.py >> logs/e-invariants-sha.txt
# rotate scope watcher
if [ -f logs/scope_watch.pid ]; then
  kill "$(cat logs/scope_watch.pid)" 2>/dev/null || true
  sleep 1
fi
[ -f logs/scope_watch.jsonl ] && mv logs/scope_watch.jsonl logs/scope_watch-ab.jsonl
nohup setsid python3 bin/scope_watch.py > logs/scope_watch-e.out 2>&1 &
echo $! > logs/scope_watch.pid
bash bin/run_e.sh
rc=$?
kill "$(cat logs/scope_watch.pid)" 2>/dev/null || true
echo "E_ALL_DONE rc=$rc" >> logs/phase.done
