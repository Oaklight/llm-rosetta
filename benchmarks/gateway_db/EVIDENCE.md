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

Sanitizing: user names, home paths and fully qualified host names were replaced (`/tmp/gwbench-phase2`, `USER`, `build02`). The short names of the benchmark hosts (`lambda10`, `anl-build01`, `anl-build02`) and the lock names are kept on purpose, because the reports compare cells by host.
Data is synthetic (mock upstream, generated DB, `sk-bench-*` keys); no real payloads or credentials. The binary cProfile
`.pstats` of candidate E is not archived (the text profile is in the matching `.jsonl`). `multiproc/run.py` expects the prodmix `loadgen.py` beside it and `multiproc/` is archived as evidence, not as a runnable suite. Result files already on master
(`baseline-x1.jsonl`, `c4-*`, ...) are untouched.

## Candidates and verdicts (all except the final one rejected)

| Candidate | Idea | Verdict | Where |
|---|---|---|---|
| A | Write-behind request-log queue | Not durable; its x5 gain came from file-descriptor exhaustion (1024 limit), not from batching. Rejected | `group_commit/RESULTS.md`, `AUDIT.md`, `results/phase2-a-*` |
| B | Hourly usage rollup (new table) | Negative result, not for merge | `preagg/`, `results/phase2-b-*` |
| C | WAL checkpoint policy | No end-to-end gain, WAL footprint 4-27x | `results/phase2-c-README.md` |
| D | `dump_bodies` split into `dumps.db` | No difference between variants (1-2 s stalls hit both) | `dumpsplit/README.md` |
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
