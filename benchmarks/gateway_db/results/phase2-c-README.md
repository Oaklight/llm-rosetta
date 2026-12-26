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

## Follow-up matrix on lambda10 (2026-12-26, isolated 3 CPU / 4 GiB)

Prompted by #2226 to finish the matrix listed as "Not run" above. Inert benchmark evidence only; no runtime, schema or test
change. Raw launchers are in `../phase2_scripts/c/`. **No production changes; no raw production data (synthetic mock upstream
and generated DB only).**

**Reconstruction and scope.** Host lambda10 (48 CPU, 251 GiB, Ubuntu 22.04.5, Python 3.10.12, SQLite 3.37.2, kernel
5.15.0-177). Base tree `git archive 0f7437b1`; candidate trees `off` and `pol16` are the base + 
`../prototypes/C-wal-checkpoint-policy.patch` (patch sha256 `a443ec48...`; applies cleanly; patched tree source sha256
`f25d10e7...`, `checkpoint.py` `2c0a4667...`). `off` and `pol16` have identical source and use the prototype's
`LLM_ROSETTA_WAL_CHECKPOINT_THRESHOLD` switch: unset for `base`; `1099511627776` (1 TiB, never reached) for `off`
(`wal_autocheckpoint=0`, no policy in practice); `16777216` for `pol16`. Candidate tests:
`tests/gateway/test_wal_checkpoint_policy.py` + `test_persistence_sqlite.py` + `test_layers.py` = **82 passed in 15.13s**
(matches the earlier 82 passed attestation). Fresh template: `make_db.py --scale 1 --seed 7` (181341 request_log, 2400
error_dumps, 2631 dump_bodies, 861675520 bytes; sha256 `421c9920...`).

Gateway pinned to CPUs 30-32 (aux 33-35), systemd user scope `MemoryMax=4G`, `MemorySwapMax=0`, plus `taskset -c 30-32`
inside the scope (the local harness diff is in `phase2_scripts/c/harness-run-local.diff`). On lambda10 the user manager
delegates the memory controller but not cpu/cpuset, so `CPUQuota`/`AllowedCPUs` are silently ineffective; the earlier
locked cells did not verify CPU pinning. FD soft/hard limit 65536/65536 in the x1/x5/noise cells (recorded as `nofile`);
the held-reader DIAG cells ran at the host default soft limit 1024/1048576 (recorded as `nofile`, matching the archived
locked x1 baseline).
Completed-cell scope verification: `memory.max` 4294967296, `memory.swap.max` 0, `Cpus_allowed_list` 30-32, OOM 0 in
completed cells. Per-cell load/IO PSI (`io_psi`) and `nofile` are recorded in the JSONLs; the host is shared, so `load_end`
and scope-memory boundaries are noted below.

### x1 prod, 240 s + 20 s warm-up, 5 reps (archived r1-r2 + new r3-r5)

New cells: `phase2-c-lambda10-x1-r3-r5-VALID.jsonl` (base/off/pol16, r3-r5 alternating). Combined r1-r5 medians:

| variant | all p50 ms | all p99 ms | TTFT p50 / p99 ms | commit p99 ms | commit >50 / >200 ms (5 reps) | commit max ms | WAL max sampled MB |
|---|---|---|---|---|---|---|---|
| base | 1827 | 25260 | 2071 / 26253 | 28.5 | 177 / 5 (of 36368) | 189-345 | 4.82-5.19 |
| off | 1855 | 25259 | 2076 / 26253 | 32.8 | 198 / 3 (of 36367) | 194-332 | 134.5-135.5 (26-28x) |
| pol16 | 1887 | 25259 | 2081 / 26252 | 27.9 | 175 / 5 (of 36368) | 171-352 | 21.9-30.7 (4.3-5.9x) |

`pol16` final WAL after load (before close) 2.3-10.7 MB. Accounting in all 9 new cells: `rows_missing` 0, stream null
tokens/TTFT 0, `dumps_new == rows_err_new` (32/32), `wal_bytes_final` 0. gw_cpu ~77-82 s, cgroup memory.current max
1.18-1.31 GiB.

### x5 prod, 120 s + 20 s warm-up, 3 reps (`phase2-c-lambda10-x5-VALID.jsonl`)

Each cell 4432 scheduled/responses, 0 timeouts, accounting 0 missing, dumps 94/94, FD 65536.

| variant | all p50 / p99 ms | TTFT p50 / p99 ms | commit p99 ms | commit >50 / >200 ms (3 reps) | commit max ms | WAL max sampled MB (per rep) |
|---|---|---|---|---|---|---|
| base | 52261 / 78866 | 46054 / 63132 | 40.2 | 456 / 137 (of 54804) | 820 / 843 / 839 | 4.89-4.93 |
| off | 52858 / 79038 | 46577 / 63885 | 32.3 | 429 / 132 (of 54808) | 1024 / 846 / 1140 | 346.9-347.5 (~71x) |
| pol16 | 51989 / 78131 | 45660 / 62463 | 34.6 | 439 / 136 (of 54806) | 858 / 985 / 912 | 96.8-223.5 (20-46x) |

The x5 tail count is now large (~136-137 commits >200 ms per variant over 3 reps), and base/pol16/off are within a few
percent of each other; the policy does not lower the tail. At x5 the policy loses its WAL bound (96.8-223.5 MB peak,
far above the 16 MB threshold; final WAL 0.72-1.05 MB after shutdown), while `off` reaches ~347 MB and inline
autocheckpoint stays at 4.9 MB. Gateway CPU ~131 s per 140 s wall (~0.93 core), RSS 3.25-3.39 GB; cgroup memory.current
is pinned at the 4096 MB limit (memory.events `max` ~4.4k-5.9k, OOM 0 in completed cells). One off-x5 attempt was
OOM-killed at the 4 GiB limit (`SIGKILL`); it was retried successfully. One base/off attempt each failed under the old
fixed 0.5 s stats snapshot wait before the local harness fix (removed from the archived rows).

### x10 attempt (not feasible under 4 GiB with FD 65536)

At x10 prod (120 s + 20 s) the open-loop 440 rps peak drives in-flight memory past the 4 GiB scope: base and off gateways
were SIGKILLed when `memory.current` reached 4096 MB (memory.events `max` 5093 / 5230; `gw poll=-9`; timestamps in the
durable log). pol16 was stopped for the same reason. Valid x10 cells remain a matrix gap; the historical E x10 probe
completed only under the default 1024-descriptor limit (inflight_peak 1019, 5495 timeouts), which throttled concurrency
and caused the known FD-refusal artifact.

### Dashboard-noise check (DIAG: `phase2-c-lambda10-noise-DIAG.jsonl`)

x1 prod 240 s + 20 s with `--noise`, one matched rep each (base, off, pol16; host load rose during the trio, loadavg
7.7-12.1 and IO PSI spread 3.0-8.1, so latency is not compared). Accounting 0 missing, dumps 32/32. all p50 ms
1858 / 1971 / 1938; all p99 ~25.26 s for all three; commit max 172 / 409 / 329 ms, over200 0 / 1 / 1; gw_cpu ~289 s
(the noise task adds ~3.5x CPU). WAL max sampled: base 13.68 MB, off 41.47 MB, pol16 37.17 MB (pol16 end 5.69 MB).
The noise task's own PASSIVE checkpoint every 2.5 s changes the WAL footprint of all three variants.

### Held-reader gateway cell (DIAG: `phase2-c-lambda10-held-reader-DIAG.jsonl`)

x1 prod 240 s + 20 s, one read snapshot opened at 22.0 s and released at 112.1 s after load start, matched base -> off ->
pol16. Accounting 0 missing, dumps 32/32. WAL size in MB per phase:

| variant | hold start | max during hold | at release | release+15 s | max all | end |
|---|---|---|---|---|---|---|
| base | 4.31 | 37.03 | 37.03 | 37.03 | 37.04 | 37.04 (no shrink after release) |
| off | 6.67 | 41.12 | 41.35 | 67.72 | 134.94 | 134.82 (grows, no recovery) |
| pol16 | 6.67 | 41.24 | 41.35 | 4.91 | 63.07 | 3.29 (recovers on release) |

The gateway-level cell reproduces the earlier indicative persistence trajectory (~41 MB with a pinned reader,
recovery to ~4.9 MB after release for the policy; base stays at 37 MB and off grows). Latency/TTFT p99 is identical
within noise; commit over200 counts are 0-1 per cell (n too small); host load was 7.5-10.
