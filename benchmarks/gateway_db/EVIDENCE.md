# Gateway database performance evidence (phase 2 and the durable group commit)

This directory archives benchmark tools, sanitized raw results, written reports and inert prototype patches from the
gateway request-log performance research. It changes no runtime code and no schema. Nothing here runs in CI.

Labels used in file names and below: **VALID** (matched, accounting gate passed), **DIAG** / **DIAGNOSTIC**
(diagnostic only, a known confound or a partial run; not for comparison), **FAILED** / **DISCARDED** (kept only where a
report cites them). The phase-2 acceptance criteria are reconstructed from the harness method and verdicts in
[ACCEPTANCE.md](ACCEPTANCE.md) (no original written specification was found).

## Layout

| Path | Holds |
|---|---|
| `prodmix/` | The open-loop, production-shaped harness (latest version: semantic check, stale-connection retry, recorded FD limits and IO pressure) |
| `group_commit/` | Candidate A write-behind notes (`RESULTS.md`, `AUDIT.md`), its kill test `bench.py`, and `matrix.sh` / `cell.sh`, the launchers of the final durable-group-commit matrix |
| `preagg/`, `checkpoint/`, `dumpsplit/`, `multiproc/` | Bench scripts and reports of candidates B, C, D, E |
| `prototypes/` | One `.patch` per rejected candidate. **Inert text**, labelled PROTOTYPE, NOT MERGED. B adds a table (a schema change) and is kept only as evidence |
| `results/phase2-*` | Sanitized raw results of phase 2, per candidate |
| `results/phase3-durable-gc-build02-matrix1-VALID.jsonl` | Raw cells of the final durable group commit matrix |
| `phase2_scripts/` | Sanitized orchestration launchers recovered from the lambda10 phase-2 work dirs (A, B, C, D, h); inert evidence, not a runnable suite without the trees |
| `phase3_scripts/merged-gc/` | Sanitized launchers, harness diff, tree reconstruction, hashes and analysis for the 2026-12-26 merged-head durable-GC re-validation |
| `results/phase4-*` | Sanitized raw results, semantic diffs and README of the 2026-12-27 remaining-gap experiments (A attribution, B coverage, D failure recovery, E prodmix feasibility) |
| `phase4_scripts/gaps/` | Sanitized launchers, analysis prototypes, generator, patches, harness, logs and provenance hashes for the 2026-12-27 remaining-gap experiments |

Sanitizing: user names, home paths and fully qualified host names were replaced (`/tmp/gwbench-phase2`, `USER`, `build02`). The short names of the benchmark hosts (`lambda10`, `anl-build01`, `anl-build02`) and the lock names are kept on purpose, because the reports compare cells by host.
Data is synthetic (mock upstream, generated DB, `sk-bench-*` keys); no real payloads or credentials. The binary cProfile
`.pstats` of candidate E is not archived (the text profile is in the matching `.jsonl`). `multiproc/run.py` expects the prodmix `loadgen.py` beside it and `multiproc/` is archived as evidence, not as a runnable suite. Result files already on master
(`baseline-x1.jsonl`, `c4-*`, ...) are untouched.

## Candidates and verdicts (all except the final one rejected)

| Candidate | Idea | Verdict | Where |
|---|---|---|---|
| A | Write-behind request-log queue | Not durable; its x5 gain came from file-descriptor exhaustion (1024 limit), not from batching. Rejected | `group_commit/RESULTS.md`, `AUDIT.md`, `results/phase2-a-*` |
| B | Hourly usage rollup (new table) | Negative result, not for merge | `preagg/`, `results/phase2-b-*` |
| C | WAL checkpoint policy | No end-to-end gain, WAL footprint 4-27x (follow-up 2026-12-26: x1 4.3-5.9x pol16 / 26-28x off, x5 20-46x pol16 / 71x off, commit tail no separation with large n; x10 OOM under 4 GiB + FD 65536) | `results/phase2-c-README.md` |
| D | `dump_bodies` split into `dumps.db` | Historical microbench never enabled split in the measured run (both arms baseline); active prodmix x1 re-test (2026-12-26, lambda10 3 CPU/4 GiB): no latency/TTFT gain, accounting/semantic clean, gateway.db -90% + dumps.db; rejected. Abandoned | `dumpsplit/README.md`, `results/phase2-d-lambda10-prodmix-x1-VALID.jsonl` |
| E | Multi-process workers | Worse (throughput -10..16%, p99 2-3x), 9 invariants break | `multiproc/REPORT.md` |
| Durable group commit | Leader/follower batch, no timer, ack after COMMIT | Merged as #2176 (see below); merged-head lambda10 re-validation 2026-12-26 confirms fewer commits/stalls, no latency gain, onset by x3 (see below) | `results/phase3-*` |

## Final result: durable acknowledged group commit (merged, #2176)

Host anl-build02, one host for every A/B, FD limit 65536 for gateway and loadgen (recorded in each cell), baseline master
e53ddf6f (v0.14.2), 3-CPU/4 GiB scope, `prod` profile at rate x1/x2/x3/x5 (44 req/s peak x multiplier) and `calm`, 240 s
cells (calm 120 s), 3 reps, base/candidate order alternated. Commands: `group_commit/matrix.sh results.jsonl 3 "calm 1 2 3 5"`
(with `cell.sh`). The matrix ran the tree before the final review fixes (cache-race guard, docstring, `close()`; none on the
hot path) and before a rebase onto later master; it was not re-run on the merged head. Medians of 3, milliseconds:

| level | variant | ns p50 | ns p95 | ns p99 | stream p50 | ttft p50 | rps | commits | commits/req | commit max |
|---|---|---|---|---|---|---|---|---|---|---|
| calm | base | 412 | 827 | 827 | 2152 | 2023 | 0.3 | 136 | 4.1 | 421 |
| calm | gc | 411 | 826 | 826 | 2152 | 2043 | 0.3 | 135 | 4.1 | 469 |
| x1 | base | 444 | 4341 | 20009 | 2280 | 2088 | 7.0 | 3539 | 2.1 | 537 |
| x1 | gc | 437 | 4545 | 20014 | 2243 | 2092 | 7.0 | 2700 | 1.6 | 596 |
| x2 | base | 568 | 9376 | 22473 | 3089 | 2856 | 14.1 | 7075 | 2.1 | 625 |
| x2 | gc | 602 | 9990 | 22470 | 3085 | 2913 | 14.1 | 3792 | 1.1 | 455 |
| x3 | base | 1641 | 19567 | 24907 | 6096 | 4608 | 21.4 | 10703 | 2.1 | 1206 |
| x3 | gc | 1821 | 18291 | 23872 | 6052 | 4567 | 21.4 | 3695 | 0.7 | 442 |
| x5 | base | 47236 | 60669 | 69319 | 53929 | 46530 | 36.1 | 17909 | 2.1 | 2989 |
| x5 | gc | 47649 | 60458 | 65303 | 53899 | 47116 | 36.1 | 2895 | 0.3 | 411 |

Reading: commits per request fall from 2.1 to 0.3 at x5 and the worst commit stall from 2989 to 411 ms; there is no
latency or throughput gain (x3 non-stream p50 is about 11% worse, within what one host and 3 reps can resolve). At x5 the
gateway is bound elsewhere (event loop CPU). Accounting is identical per level: `rows_missing` 0, null tokens and null TTFT 0,
error dumps equal error rows. Calm shows no low-load penalty. Durability evidence (SIGKILL tests with a negative control,
mutation checks, full test suite) is in the #2176 description; it proves process-kill durability, not power-loss fsync
durability, which is unchanged (WAL, `synchronous=NORMAL`).

## Merged-head re-validation and x1-x5 onset (2026-12-26)

The build02 matrix above ran a tree from before the final review fixes on another host without semantic/FD/affinity
verification and was never re-run on the merged head; `group_commit/RESULTS.md` also left the x1-x5 write-lock onset
unmeasured. Both were closed on lambda10 in an isolated 3 CPU / 4 GiB scope (verified `taskset 30-32`, `memory.max
4294967296`, swap 0, `nofile 65536/65536`, 2310 scope-watch samples), with matched `base` = merged head `84ae4ed8`
with the 5 group-commit source files reverted to `14c3df2e^` and `gc` = `84ae4ed8`. All 25 completed cells passed
accounting/semantic/scope gates (`rows_missing 0`, null tokens/TTFT 0, dumps == error rows, `unmatched_rows 0`,
identical status counts, x1 semantic_diff token/status/keyset diffs 0 and timing p50 deltas < 1 ms). Medians
(milliseconds; x1 240 s + 20 s, 3 alternating reps; calm 120 s + 10 s, 2 reps; x2-x4 120 s + 20 s, 2 reps each):

| level | variant | all p50 | ns p50/p95 | stream p50 | TTFT p50 | commits/req | commit p99/max | >200 ms (sum) | WAL max MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| x1 | base | 1790 | 429/3434 | 2225 | 2049 | 2.098 | 46.2/180.7 | 0 | 4.31 |
| x1 | gc | 1835 | 435/4129 | 2257 | 2086 | 1.609 | 30.5/113.8 | 0 | 4.94 |
| x2 | base | 2527 | 565/9145 | 3051 | 2791 | 2.080 | 63.1/343.4 | 4 | 4.56 |
| x2 | gc | 2514 | 564/9649 | 3054 | 2810 | 1.168 | 29.7/204.1 | 1 | 5.15 |
| x3 | base | 13952 | 7084/21934 | 16611 | 9578 | 2.075 | 83.6/337.4 | 19 | 5.19 |
| x3 | gc | 14334 | 9310/23887 | 17004 | 10485 | 0.762 | 36.7/141.8 | 0 | 4.84 |
| x4 | base | 36152 | 32374/43229 | 37445 | 32824 | 2.076 | 90.3/713.2 | 62 | 5.30 |
| x4 | gc | 35481 | 30762/42175 | 36769 | 31770 | 0.544 | 44.8/277.1 | 2 | 5.34 |
| calm | base/gc | 1393/1391 | 273/272 | 2173/2171 | 2048/2045 | 3.410/3.397 | 11.9/12.2 (max 28.8/28.9) | 0/0 | 4.12/4.14 |

Reading: merged-head confirms #2176 at production peak — commits/req 2.098 -> 1.609, commit p99 46 -> 31 ms,
commit max 181 -> 114 ms, >50 ms 86 -> 28, CPU 79.1 -> 76.4 s, no low-load penalty — and **no latency gain**
(all p50 +2.5%, all p99 unchanged, stream p50 +1.4%, TTFT p50 +1.8%, non-stream p95 +20% in 3/3 reps; build02 x1 also
had ns p95 +4.7%). Onset: base all p50 1.79 s (x1) -> 2.53 s (x2) -> 13.95 s (x3) -> 36.15 s (x4) -> 54.03 s (x5);
the effect is clearly visible by x3 and severe at x4, while gc keeps cutting commits/stalls (x4 commits/req 0.54,
commit >200 ms 2 vs 62) without lowering latency. x5 overload memory (tracked separately): cgroup current reached
4.12-4.28 GB against `memory.max` 4 GiB, and one of four cells (`gc-x5-r1`) was SIGKILLed (`gw poll=-9`,
`memory.events max=127`); the 3 completed x5 rows are archived as DIAG, not acceptance. Full cells, scope/load/PSI,
limitations: `results/phase3-durable-gc-merged-lambda10-README.md`; raw cells
`results/phase3-durable-gc-merged-lambda10-{matrix1-VALID,x5-DIAG}.jsonl`; semantic diff
`results/phase3-durable-gc-merged-lambda10-semdiff-x1.json`.

## Candidate D active re-test (2026-12-26)

The historical candidate-D microbenchmark did not enable the split in its measured `run()` cells (`split_dumps` passed
only in `prefill`; both arms ran the baseline path), so its "no difference" result was invalid evidence. Candidate D was
re-run active on the prodmix harness on lambda10 (isolated 3 CPU / 4 GiB, FD 65536, 240 s + 20 s, 3 alternating reps,
semantic check): all accounting/semantic gates clean and 32/32 new dump bodies landed in dumps.db; gateway.db fell
880 MB -> 91 MB (+784 MB dumps.db), but request latency/TTFT did not improve (all p50 +3.4%, stream p50 +2.1%, TTFT
p50 +1.8%, p99 identical; non-stream p50 -0.8%); commit max median 338 -> 238 ms and gateway WAL max 4.71 -> 3.99 MB
over 3 reps, not resolved end-to-end. Verdict unchanged: rejected/abandoned (no gain; prototype still lacks wiring,
migration and tests). Details and limitations: `dumpsplit/README.md`; raw cells sanitized in
`results/phase2-d-lambda10-prodmix-x1-VALID.jsonl`; launchers/diffs in `phase2_scripts/d/`. Cause of the 1-2 s stalls
remains unconfirmed.

## Recovered gaps (2026-12-26)

A recovery pass over the lambda10 work dirs (`/tmp/gwbench-phase2`, `/tmp/gwbench`) reconciled the original
`perf/gateway-db-scale` branch and the sanitized archive above. These small inert files were present on lambda10 but
absent from the archive; they are added here under sanitized paths (`/tmp/gwbench-phase2`, no user names). Raw logs,
operational logs and the generated database/tree copies stay outside git.

- `results/phase2-a-l10-constrained-44rps-DIAG.jsonl` (`DIAG-prefix-immediate-wake-phase2-a-constrained-44rps.jsonl`):
  candidate A immediate-wake constrained 44 rps diagnostic cells (10 records, no accounting block).
- `results/phase2-a-l10-prodmix-smoke-DIAG.jsonl` (`DIAG-prefix-immediate-wake-phase2-a-prodmix-smoke.jsonl`): A
  immediate-wake prodmix smoke pair; accounting gate passed, diagnostic only.
- `results/phase2-a-l10-x1-mixed-DIAG.jsonl` (`archive-phase2-a-prodmix-prod-mixed.jsonl`): an early mixed-order base/gc5
  x1 run. Base cells duplicate the archived x1 base run; gc5 cells differ from the archived gate run and lost 5-7 error
  dumps (`dumps_new` 25-27 vs `rows_err_new` 32), so it stays DIAG and is not a replacement for the archived gate cells.
- `results/phase2-c-lambda10-smoke-DIAG.jsonl` (`c/smoke.jsonl`): candidate C pol16 smoke cell, accounting gate passed.
- `results/phase2-h-lambda10-base-prodmix-DIAG.jsonl` and `...-stale-conn-DIAG.jsonl` (`h/h-base-prodmix*.jsonl`): the h
  baseline/artifact runs on lambda10 (12-14/15-17 CPUs, pre-FD-limit harness). The x5 cells show the stale-connection /
  lost-dump artifact that led to the prodmix stale-connection retry commit; diagnostic only, not matched A/B cells.
- `results/phase2-h-lambda10-sem-base-smoke.jsonl` and `phase2-h-lambda10-sem-base-rows.jsonl`: baseline semantic-check
  summary (`unmatched_rows` 0, 1019 rows) and its raw per-request rows, used to set the semantic tolerance.
- `results/c5-open3-lambda10.jsonl` and `open3-partial-opt2-lambda10.jsonl`: earlier phase-1 candidate history next to
  `c4-*` and `c6-*` (`c5` is the run between them; `open3-partial-opt2` is a partial opt/opt2 run).
- `phase2_scripts/`: the A `cells*.sh`, B `matrix.sh`, C `ab_c*.sh`/`smoke.sh`, D `ab.sh`/`stall.sh` and h `go*.sh`
  launchers recovered from the work dirs. They record the exact commands, CPU blocks, locks and labels; paths are
  sanitized and the source trees/databases they name are not archived.

Not archived by intent: the binary `.pstats` of candidate E (the text profile is in `phase2-e-lambda10-profile-c64.jsonl`),
candidate tree/venv copies, the ~1-2 GiB generated `gateway.db` fixtures, and raw operational logs (`gw.log`,
`cells-*.log`, `phase2-b-run.log`, `coord*.log`, gateway stdout); those remain on lambda10 preserved read-only.

## Phase-4 remaining gaps (2026-12-27)

The 2026-12-26 acceptance audit left four candidate gaps; all were closed or explicitly bounded on lambda10 in a new
isolated 3 CPU / 4 GiB scope (taskset 30-32 inside systemd memory scope, aux 33-35, FD 65536, semantic check and
scope/body-store accounting, verified 3339 A/B scope samples). Inert benchmark evidence only; synthetic mock
upstream, synthetic keys and generated templates. Full report: local `reports/db-phase2-gaps-2026-12-27.md`;
detail: `results/phase4-lambda10-gaps-README.md`; scripts/hashes: `phase4_scripts/gaps/`.

| Gap | Cells | Outcome |
|---|---|---|
| A clean attribution (base, py1, py64, sql1, sql64) | 15 CHARACTERIZATION, prod x1 120 s + 20 s, 3 balanced reps, all gates pass | **A remains REJECTED (durability FAIL decisive).** Small latency/TTFT/ns-p95 attenuation comes from write-behind acknowledgement/coalescing, already present at batch 1 (sql1 vs base −2.31 commits/req on the same SQL profile path); batch 64 lowers commits/req ≈ 0.65 further with mixed latency deltas and no lower commit p99/max; SQL `json_set` vs Python flush shows no consistent separation. Prototype bug found: original batch=1 returns before creating the flusher task (`phase4_scripts/gaps/patches/a-batch1-fix.diff` fixes it). |
| B missing valid load/semantic cells | 24 VALID (x1 quiet 180 s + 20 s 3 reps; x1 noise 120 s + 20 s 2 reps; x2–x4 120 s + 20 s 2 reps each) + 2 x5 DIAG rows | **B negative unchanged.** x1 quiet all p50 +1.3%, ns p50 +4.7%, TTFT −0.4%, CPU +3.7%; noise only dashboard CPU −5.6%; x2 flat; x3/x4 single-pair shared-host swings (x4 paired signs mixed, commits/req unchanged); x5 1 rep flat. Both x5 r2 cells OOMed/SIGKILLed at 4 GiB (`stats.json not written`; memory.current 4.2947/4.2949 GB vs max 4.294967 GB); x5 rows DIAG only. FD/scope/semantic gates clean. |
| D failure recovery (prototype only) | crash/SIGKILL 7 trials, sweep crash+race, WAL sample, at-cap prune 1×/5×, backup 1× | **Not merge-ready; rejected/abandoned.** No missing acknowledged rows/bodies/dumps on SIGKILL; sweep resume clean; but **interleaved orphan-sweep race leaves dangling_refs=1**, `wal_checkpoint()` leaves dumps WAL (4.194 MB) untruncated, backup misses dumps.db (88.1 MB stored of 768 MB dumps), 5× backup not run; no wiring/migration/backfill. |
| E prodmix feasibility | 9 xfailed invariants; x1 workers 1/2/4 (1 rep each); x10 base + w2 probes | **E abandoned.** Invariants confirmed 2 passed / 9 xfailed. x1 multi-worker cells feasible/clean at 3 CPU/4 GiB + FD 65536 (balanced calls; CPU +23%/+38%; cgroup current 2.08/3.01 GB for w2/w4) but x10 base failed at 4 GiB before stats and x10 w2 overloaded/OOMed (6660 timeouts, 391 null tokens, oom 2 / oom_kill 1). No multi-process serving proposal; cancelled matrix not resurrected. |
| Combined candidates | none | **Explicitly skipped** — no combination cells exist and no candidate qualifies (A rejected, B negative, C not merge-worthy, D rejected, E abandoned). |
