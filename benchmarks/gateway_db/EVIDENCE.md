# Gateway database performance evidence (phase 2 and the durable group commit)

This directory archives benchmark tools, sanitized raw results, written reports and inert prototype patches from the
gateway request-log performance research. It changes no runtime code and no schema. Nothing here runs in CI.

Labels used in file names and below: **VALID** (matched, accounting gate passed), **DIAG** / **DIAGNOSTIC**
(diagnostic only, a known confound or a partial run; not for comparison), **FAILED** / **DISCARDED** (kept only where a
report cites them).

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
| Durable group commit | Leader/follower batch, no timer, ack after COMMIT | Merged as #2176 (see below) | `results/phase3-*` |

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
