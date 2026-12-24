# Phase 2 candidate C (WAL checkpoint scheduling) - evidence manifest

Verdict: NOT merge-worthy. No end-to-end gain (request/TTFT p99 identical), commit tail not separated
(n too small), WAL footprint 4-27x the 5 MB baseline (off: 135 MB, policy@16MB: 22-31 MB).

| file | host | regime | status |
|---|---|---|---|
| phase2-c-micro-lambda10.jsonl | lambda10 CPU 30-35, disk.lock | locked | VALID (6 policies x 5 reps; interrupted first run's complete cells kept) |
| phase2-c-micro-build01.jsonl | anl-build01 CPU 0-2, slot-b01 | locked | DIAGNOSTIC (auxiliary host; never compared with lambda10) |
| phase2-c-gateway-ab-locked.jsonl | lambda10 30-32/33-35, prodmix 1f029446 | disk.lock | VALID: base/off/pol16 reps 1-2, accounting rows_missing=0 |
| phase2-c-gateway-ab-unlocked.jsonl | lambda10 same block | no lock | DIAGNOSTIC: base-r3, off-r3 only (load up to 12.6; PSI full not recorded; stopped by user decision) |
| phase2-c-pytest-run1.tree-state | anl-build01 | - | 82 passed, exit 0 (see below); the `.log` and `.cells.log` named elsewhere in this note are not archived |

Not run: pol16-r3..r5, base/off r4-r5, x5/x10, dashboard noise, held-reader gateway cell.
Indicative only (x1, btrfs, unpinned): WAL trajectory showed ~59 MB with a pinned reader, recovery to ~2.5 MB on release,
and 0.8-1.0 s commit stalls coinciding with TRUNCATE; not reproduced/measured on lambda10.

pytest attestation: host anl-build01; tree = rev 0f7437b1 + the dirty files in phase2-c-pytest-run1.tree-state
(rsync of the worktree, no .git); command: `PYTHONNOUSERSITE=1 PYTHONPATH=<c/pylib>:<tree>/packages/*/src flock slot-b01
python3 -m pytest tests/gateway/test_wal_checkpoint_policy.py tests/gateway/test_persistence_sqlite.py tests/gateway/test_layers.py -q`;
exit 0; "82 passed in 17.76s"; log phase2-c-pytest-run1.log. Later edits after that run: none to src/tests.
