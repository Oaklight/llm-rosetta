# Phase-4 remaining DB acceptance gaps (2026-12-27, lambda10)

Remaining gaps from the acceptance audit (`reports/db-phase2-acceptance-audit-2026-12-26.md`, outside git): candidate A
clean attribution arms, candidate B missing valid load/semantic cells, candidate D failure recovery, candidate E prodmix
feasibility; combined candidates explicitly skipped (no combination cells exist and none qualify). Inert benchmark
evidence only; no runtime, schema, test or docs change. No production changes or raw production data: synthetic mock
upstream, synthetic keys and the generated template DB only.

Host lambda10 (48 CPU, 251 GiB, Ubuntu 22.04.5, kernel 5.15.0-177, Python 3.10.12, SQLite 3.37.2, systemd 249,
git 2.34.1). Every cell ran in a new isolated scope `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0
-- taskset -c 30-32`, aux CPUs 33-35, `ulimit -n 65536`; lambda10's user manager delegates memory but not
cpu/cpuset (taskset inside the scope). `scope_watch` A/B: 3339 samples all `cpus_allowed_list=30-32`,
`memory.max=4294967296`, swap 0, `nofile 65536/65536`, oom/oom_kill 0. Per-cell loadavg and IO PSI are in the
JSONL; `cells.log` in `../phase4_scripts/gaps/logs/`. Full method, tables and limitations: local report
`reports/db-phase2-gaps-2026-12-27.md` and raw archive `reports/db-phase2-gaps-2026-12-27/raw/`.

Provenance: base = `git archive 0f7437b1`; A tag `archive/perf-gdb-a-group-commit` (`0e31763c`), B tag
`archive/perf-gdb-b-preagg` (`5308d78d`), D = base + `../prototypes/D-dumps-split.patch`, E = base +
`../prototypes/E-multiprocess-workers.patch`; scratch A diffs in `../phase4_scripts/gaps/patches/`. Hashes:
`../phase4_scripts/gaps/hashes.txt`.

## Labels and results

| File | Cells | Label | Outcome |
|---|---:|---|---|
| `phase4-a-attrib-lambda10-x1-CHARACTERIZATION.jsonl` | 15 | CHARACTERIZATION | 3 balanced reps × 5 arms (base, py1, py64, sql1, sql64), prod x1 120 s + 20 s, all gates pass. **A remains REJECTED (durability FAIL decisive); attribution is not resurrection.** |
| `phase4-a-semdiff.json` | 12 | CHARACTERIZATION | base-vs-arm semantic diffs, compared 866, 0 only/token/status/keyset diffs, timing p50 ≈ −2 ms |
| `phase4-b-lambda10-x1-VALID.jsonl` | 6 | VALID | x1 quiet 180 s + 20 s, 3 alternating reps, gate clean |
| `phase4-b-lambda10-x1-noise-VALID.jsonl` | 4 | VALID | x1 noise 120 s + 20 s, 2 alternating reps, gate clean |
| `phase4-b-lambda10-x2-VALID.jsonl`, `-x3-VALID.jsonl`, `-x4-VALID.jsonl` | 4 each | VALID | prod rate-mult 2/3/4, 120 s + 20 s, 2 alternating reps, gate clean |
| `phase4-b-lambda10-x5-DIAG.jsonl` | 2 | DIAG | x5 r1 matched pair only; both r2 cells failed at 4 GiB OOM/SIGKILL (`stats.json not written`), excluded from acceptance |
| `phase4-e-lambda10-feasibility-DIAG.jsonl` | 3 | DIAG | x1 bounded feasibility, workers 1/2/4, 1 rep each; gate clean, higher CPU/cgroup memory |
| `phase4-e-lambda10-x10-probe-DIAG.jsonl` | 1 | DIAG | x10 workers 2 overload: 6660 timeouts, 391 null tokens, 322 null TTFT, oom 2 / oom_kill 1, dumps 36/48; x10 base failed at 4 GiB before stats (recorded in `logs/failures.txt`, no row) |
| `phase4-d-crash-recovery.json` | 7 trials | prototype | 5 split + 2 base SIGKILL trials: no missing acked rows/bodies/dumps, dangling 0, orphan 0, unacked in-flight rows 0–1 |
| `phase4-d-sweep-crash-race.json` | 4 + race | prototype | resume/crash sweeps clean; ordered-safe clean; **interleaved race leaves dangling_refs=1** (sweep deletes a body a concurrent writer just referenced) |
| `phase4-d-wal-sample.json` | 2 modes | prototype | split gateway WAL 4.165 MB / dumps WAL 4.194 MB; `wal_checkpoint()` truncates gateway only, leaves dumps WAL unchanged; close zeroes both |
| `phase4-d-prune-1x.json`, `phase4-d-prune-5x.json` | 4 / 2 | prototype | at-cap prune no blow-up at 1×/5×; split slightly slower at 1× unique, faster at 5×; gateway bodies 0 for split |
| `phase4-d-backup-base1x.json`, `phase4-d-backup-split1x.json` | 2 | prototype | split backup stores only gateway DB (88.1 MB, 0 bodies), `dumps_db_backed_up=false` — misses 768 MB dumps.db; 5× backup not run |

## Readings

- **A:** small x1 latency/TTFT/ns-p95 attenuation comes from write-behind acknowledgement/coalescing, already present
  at batch 1 (`sql1` vs base −2.31 commits/req on the same SQL profile path); batch 64 lowers commits/req ≈ 0.65
  further but deltas are mixed and commit p99/max are not lower; SQL `json_set` vs Python flush shows no consistent
  separation. Prototype bug found: original batch=1 returns before creating the flusher task (`a-batch1-fix.diff`
  fixes it). **A remains rejected (durability FAIL).**
- **B:** x1 quiet all p50 1774.77 → 1797.94 ms (+1.3%), ns p50 434.11 → 454.53, TTFT 2054.11 → 2046.64, commits/req
  4.380 → 4.397, CPU 51.40 → 53.31 s; noise p50 1959.67 → 1971.50 ms, CPU 146.26 → 138.02 s (dashboard saving only);
  x2 flat; x3/x4 single-pair swings on shared host (paired signs mixed at x4, commits/req unchanged, slightly higher
  CPU); x5 1 rep flat. **B negative verdict unchanged; coverage x1–x4 + 1 x5 pair clean with FD/scope/semantic.**
- **D:** protocol-level only; no app wiring/migration/backfill; interleaved orphan-sweep race, uncheckpointed dumps
  WAL, backup omission and absent 5× backup are documented defects. **Rejected/abandoned, not merge-ready.**
- **E:** invariants confirmed 2 passed / 9 xfailed (`../phase4_scripts/gaps/logs/e-invariants.txt`). x1 multi-worker
  prodmix feasible/clean at 3 CPU/4 GiB + FD 65536 with +23%/+38% CPU and 2.08/3.01 GB cgroup current for 2/4
  workers; x10 base failed at 4 GiB and x10 w2 overloaded/OOMed. Harness bug fixed (multi-worker stats wait on
  `stats.json.w*`; failed first attempt kept in `logs/failures.txt`). **E abandoned; no multi-process proposal;
  cancelled matrix not resurrected.**
- **Combined candidates:** explicitly skipped — no combination cells exist and no candidate qualifies (A rejected,
  B negative, C not merge-worthy, D rejected, E abandoned).
