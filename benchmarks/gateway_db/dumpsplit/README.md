# Candidate D: dump_bodies split into dumps.db — NEGATIVE RESULT (abandoned)

Question: does moving `dump_bodies` (61% of gateway.db bytes in production) into a sibling `dumps.db` with its own connection/WAL reduce writer stalls, WAL size, or dashboard-read latency?

## Validity correction (2026-12-26)

The original persistence microbenchmark result below is **invalid as evidence against the split**. `bench.py::prefill()`
passed `split_dumps=a.split` (line 50), but `bench.py::run()` called
`PersistenceManager.create(data_dir, backup=False, dump_max=..., success_max=...)` **without** `split_dumps`
(lines 93-95). In the measured cells every `split` row therefore left `dumps.db` at exactly 612,188,160 bytes
(unchanged from the prefilled template) and only ever wrote through the baseline gateway.db path; both arms ran the
baseline storage code. The prototype also had no application wiring (`split_dumps` was only a
`PersistenceManager.create` argument) and no migration for `dump_bodies` already in gateway.db.

## Historical microbenchmark (invalid; kept for provenance)

- `bench.py prefill|run`: one event loop like the gateway; open-loop request_log inserts (44 rps), error dumps (log-normal bodies, p50 112 KB, p99 2 MB, max 5.4 MB; 0.66/s = production peak share, 5/s stress), a dashboard reader every 250 ms, a 5 s WAL checkpoint. Fixture: 181k request_log rows, 2.6k bodies. Synthetic data only. `--split` was intended to enable the (now removed) prototype; `--events` writes an interval trace.
- `prune_bench.py`: at-cap `_prune_error_dumps` scan microbenchmark. Written, NEVER RUN.
- Host lambda10, CPUs 36-41, 3 CPU/4 GiB cgroup, `disk.lock`, `sync` after each fixture copy, 5 interleaved reps per variant.
- Original numbers (`results/phase2-d-lambda10-real-ab.jsonl`, invalid for the split): medians base vs split log p50 0.9/1.0 ms, p99 25.6/22.0 ms, dump p99 44/33 ms, reader p99 6.7/8.1 ms, WAL max 4.0/4.0 MB, checkpoint max 21.5/31.6 ms; 1-2 s writer stalls hit 1/5 base and 2/5 split reps. Both arms executed the baseline path, so this is not a split-vs-base comparison.

## Active prodmix re-test (2026-12-26, lambda10 isolated 3 CPU / 4 GiB)

The earliest missing acceptance experiment was candidate D enabled end-to-end on the accepted prodmix harness (the
written audit is `reports/db-phase2-acceptance-audit-2026-12-26.md`; raw logs stay outside git). Base tree
`git archive 0f7437b1`; candidate tree = base + `../prototypes/D-dumps-split.patch` (sha256 `371a3c12...`), with a
scratch-only env-gated wiring in `app/admin_services.py` (`LLM_ROSETTA_SPLIT_DUMPS=1`, `../phase2_scripts/d/d-app-wiring.patch`)
because the prototype had no app hook. Fresh template `make_db.py --scale 1 --seed 7` (181341 request_log, 2400
error_dumps, 2631 dump_bodies, 861675520 bytes); split-state template `tpl_split` built by moving all 2631 bodies into
`dumps.db` (gateway.db 88,125,440 bytes; dumps.db 767,983,616 bytes; integrity ok). Harness: `../prodmix/` + local
`../phase2_scripts/d/harness-run-d-local.diff` (taskset inside systemd scope, 30 s stats.json wait, copy dumps.db,
record scope and body-store accounting).

Cells: `prod` profile x1, 240 s + 20 s warm-up, 3 reps alternating base/split order, `systemd-run --user --scope
-p MemoryMax=4G -p MemorySwapMax=0 taskset -c 30-32`, aux 33-35, FD 65536, `--semantic-check --semantic-tol-ms 250`.
Raw cells: `results/phase2-d-lambda10-prodmix-x1-VALID.jsonl` (sanitized).

| median of 3 (ms unless noted) | base | split | split vs base |
|---|---|---|---|
| all p50 / p99 | 1864.32 / 25258.85 | 1927.13 / 25257.68 | +3.4% / -0.0% |
| non-stream p50 / p95 / p99 | 450.28 / 4200.02 / 22740.12 | 446.58 / 4192.76 / 22757.56 | -0.8% / -0.2% / +0.1% |
| stream p50 / p99 | 2327.20 / 27578.57 | 2377.09 / 27577.83 | +2.1% / -0.0% |
| TTFT p50 / p99 | 2090.20 / 26252.65 | 2127.07 / 26249.95 | +1.8% / -0.0% |
| commits/req | 4.36 | 4.36 | 0 |
| commit max (3 reps) | 337.92 (337.9/363.5/210.9) | 238.00 (300.7/238.0/189.9) | -30% (n=3) |
| commits >200 ms (3 reps) | 4 (2/1/1) | 3 (2/1/0) | -1 |
| gateway WAL sampled max MB (3 reps) | 4.71 (4.72/4.71/4.71) | 3.99 (3.99/4.00/3.98) | -15% |
| gateway.db / dumps.db bytes | 880,152,576 / 0 | 91,119,616 / 783,654,912 | gateway.db -89.6% |
| gateway CPU s / RSS MB / loop lag p99 ms | 80.53 / 309.72 / 56.06 | 75.82 / 317.84 / 53.06 | -5.9% / +2.6% / -5.3% |

Accounting and correctness were clean in all six cells: `rows_missing 0`, `stream_ok_null_tokens/TTFT 0`,
`dumps_new == rows_err_new` (32/32), status counts identical, timeouts 0, 1708 semantic rows with `unmatched_rows 0`,
0 token mismatches and 0 profile-key-set differences; semantic base-vs-split timing deltas were centred near 0
(p50 ≤1.2 ms; tokens/status identical). Every cell had 32/32 new error-dump body hashes present in the active body
store (`dumps.db` for split, 2695 rows total), proving the split was active. Scope verified per cell and by
`scope_watch.py` (818 samples): `Cpus_allowed_list=30-32`, `memory.max=4294967296`, `memory.swap.max=0`,
`nofile` 65536/65536, `oom=oom_kill=0`, peak cgroup `memory.current` 1.2 GiB (base) / 0.4 GiB (split).

Reading: the split really moves the dump bodies out of gateway.db, but there is **no request latency or TTFT gain** at
production peak (all/stream/TTFT p50 slightly worse within 3-rep shared-host resolution, p99 identical; non-stream p50
within 1%). Commit max and gateway WAL maxima are somewhat lower over 3 reps, not resolved statistically and not
visible end-to-end. Verdict: **NOT merge-worthy / abandoned** — no end-to-end gain, the prototype lacked app wiring,
schema/migration and tests (still absent), and the production-peak bottleneck is not the dump-body write. Remaining
limits: cause of the 1-2 s stalls NOT confirmed; `prune_bench.py` never run; dumps.db's own WAL was not sampled during
the run (only gateway.db-wal); 3 reps on a shared host.

## Stall diagnosis (incomplete)

Baseline-only traced cells (`phase2-d-stall-traces/ev_*.json`, `phase2-d-lambda10-stall-noio.jsonl`): 1 of 7 cells had a ~6 s slow window (88 log inserts of ~0.4 s, from 34.3 s). The bench's own checkpoint started 0.75 s AFTER the window began, and checkpoint, dump and log inserts were all slow together, which points to host I/O contention rather than a checkpoint-behind-reader artifact. This is inference: iowait/PSI was not captured in those cells (sampler wiring bug, fixed afterwards); one PSI cell completed (stall-psi-partial, psi_ev_1.json) and showed no stall. Cause NOT confirmed.

## Limitations

Historical persistence-layer microbenchmark (invalid for split as noted): not the prodmix harness; single host; cgroup+taskset affinity mismatch (39-41 vs 36-38) applied equally to both variants; backup size/time, 5-10x scale and the at-cap prune scan were not measured; earlier lambda10 cells (`DIAGNOSTIC`) had no sync after fixture copy; the 309-test persistence subset passed locally on x1 before the remote-only pytest rule, no remote full-suite run. The 2026-12-26 prodmix re-test is 3 reps at x1 on lambda10 with a fresh template; pytest could not run on lambda10 (no pytest module) and the prototype has no tests.

The prototype patch is archived as `../prototypes/D-dumps-split.patch` (inert, rejected; original commit bfbaac5c). Launchers and local harness/wiring diffs for the prodmix re-test are in `../phase2_scripts/d/`.

## Failure-recovery prototype tests (2026-12-27, lambda10 isolated 3 CPU / 4 GiB)

Bounded persistence/prototype-level failure-recovery experiments (scratch only, no runtime changes; raw JSONs
`../results/phase4-d-*.json`, scripts `../phase4_scripts/gaps/`):

- **SIGKILL during active split writes** (`phase4-d-crash-recovery.json`): 5 split + 2 base trials killed after 60+
  ack lines (delay 0–0.2 s); every trial integrity ok, missing acked rows/prof/ttft/usage/bodies/dumps 0, dangling
  refs 0, orphan bodies 0; unacked in-flight row present in 2 split trials (expected).
- **Orphan sweep crash/race** (`phase4-d-sweep-crash-race.json`): resume after SIGKILL removes 30,000 orphans in
  ~1.0–1.1 s leaving 100 referenced bodies, dangling 0. **Interleaved race failure:** with the dumps lock held,
  a sweep that reads the keep set before another manager inserts a dump body+row deletes the new body
  (`sweep_removed=1`, `body_present_after_sweep=false`, `dangling_refs=1`); the ordered-safe test removes 0 and is
  clean. The cross-file sweep is **not atomic** with concurrent dump insertion.
- **WAL sampling** (`phase4-d-wal-sample.json`): split gateway WAL max 4.165 MB, dumps WAL max 4.194 MB;
  `wal_checkpoint()` truncates gateway WAL to 0 but **leaves dumps.db-wal at 4.194 MB** (never checkpointed);
  close zeroes both.
- **At-cap prune** (`phase4-d-prune-{1x,5x}.json`): cap 10,000 unique below/at-cap p50 0.395/41.04 ms split vs
  0.444/33.09 ms base; 5× cap 50,000 238.56 vs 272.75 ms; no blow-up, rows/bodies preserved, gateway bodies 0 for
  split.
- **Backup** (`phase4-d-backup-{base1x,split1x}.json`): base 861.7 MB backed up in 4.962 s; split stores only
  gateway DB (88.1 MB, 0 bodies) in 0.689 s and **`dumps_db_backed_up=false` — 768 MB dumps.db unbacked**. 5× backup
  not run.

Verdict unchanged: rejected/abandoned, not merge-ready (no wiring/migration/backfill; sweep race, dumps WAL
checkpoint and backup omission are prototype defects).
