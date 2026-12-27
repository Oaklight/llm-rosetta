# Phase-4 remaining-gap scripts and provenance (2026-12-27)

Sanitized scratch launchers, analysis/generator scripts, local patches and logs from the 2026-12-27 lambda10
remaining-gap work (candidate A attribution, B valid coverage, D failure recovery, E prodmix feasibility). Inert
evidence only — the trees, templates and DBs they name are not archived and the scripts are not a runnable suite
without them. Paths sanitized (`/tmp/gwbench-db-gaps` scratch root, `user-UID.slice`, `/home/USER`).

## Layout

| Path | Holds |
|---|---|
| `bin/` | `cell.sh` / `cell_e.sh` (scope launchers with FD limit, loadavg/PSI logging), `run_{a,b,d,e,e2,e_all}.sh` chain runners, `env_capture.sh`, `scope_watch.py` |
| `scripts/` | `analyze_gaps.py` (gate + medians + paired deltas), D prototypes (`d_crash_recovery.py`, `d_sweep_crash.py`, `d_wal_sample.py`, `d_prune_bench.py`, `d_backup_bench.py`), E generator `gen_prodmix_mp_gaps.py` and invariants `invariants_xfail.py` |
| `patches/` | Scratch A arms: `a-sql-profile.diff` (SQL `json_set` inside flush), `a-batch1-fix.diff` (create flusher before `max_rows` wake — fixes original batch=1 bug) |
| `harness/` | Generated multi-worker `run_mp.py` / `server_mp.py` (partitioned stats files, process-tree CPU, listen wait) |
| `logs/` | `cells.log` (start/end loadavg and IO PSI per cell), `failures.txt`, `phase.done`, `e-invariants.txt`, `e-invariants-sha.txt`, `env-2026-12-27.txt` |
| `hashes.txt` | Base/A/B/D/E source hashes, patch hashes, template and harness hashes |

## Provenance and method

- Base `git archive 0f7437b1`; A tag `archive/perf-gdb-a-group-commit` (`0e31763c`) reproduces from
  `../prototypes/A-write-behind-log-queue.patch`; B tag `archive/perf-gdb-b-preagg` (`5308d78d`) reproduces from
  `../prototypes/B-usage-rollup.patch`; D/E trees = base + the archived prototype patches.
- Cells: `systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- taskset -c 30-32 ...`, aux
  CPUs 33-35, `ulimit -n 65536`, `PYTHONNOUSERSITE=1`. lambda10's user manager delegates memory but not
  cpu/cpuset (taskset inside the scope). Every cell records `nofile`, `memory.max`, swap, `cpus_allowed_list`,
  loadavg and IO PSI; `scope_watch.py` sampled the scope every ~2 s.
- Templates `tpl_base` (861,675,520 B, schema v20) and `tpl_split` (gateway 88,125,440 B + dumps 767,983,616 B);
  hashes in `hashes.txt`. Harness = patched prodmix (`run.py` `bc67eea8…`, `loadgen.py` `a521b034…`,
  `bench_server.py` `132b6814…`, `semantic.py` `e278556c…`).
- The first E multi-worker x1 cell failed after load because the scope-patched wait loop required `stats.json` while
  workers write `stats.json.w*`; fixed in `harness/run_mp.py` (wait accepts `stats.json.w*`); `failures.txt` keeps
  the failed attempt.

Archived Python copies were formatted with ruff 0.15.20; hashes in `logs/e-invariants-sha.txt` are of the scratch
originals. Sanitized raw evidence (all JSONL, semantic rows, full scope_watch logs, per-cell logs) is outside git under
`reports/db-phase2-gaps-2026-12-27/raw/`; results summaries are in `../results/phase4-*.jsonl` and
`../results/phase4-lambda10-gaps-README.md`.
