# Gateway database benchmark

Reproducible, mock-upstream end-to-end benchmark for the gateway's SQLite path. No real provider, credential or production data is involved: keys are synthetic, the upstream is `mock_upstream.py`, the databases are generated.

## Files
| File | Role |
|---|---|
| `mock_upstream.py` | Deterministic Chat Completions upstream (non-stream and SSE, fixed latency) |
| `bench_server.py` | Runs the gateway with instrumentation only (statement/commit counts, worker-queue wait, event-loop lag, RSS, WAL size, per-statement wall time; optional dashboard-noise task). Gateway code is not modified |
| `loadgen.py` | Closed-loop HTTP/1.1 keep-alive load generator (latency, TTFT, errors, timeouts) |
| `run.py` | One cell: scratch data dir, keys, prefill or template DB, optional 3 CPU / 4 GiB cgroup (`--limit`), counters, one JSON line |
| `make_synthetic_db.py` | ~1 GiB synthetic history DB (`--link-dumps` = steady state; without it the error dumps are unlinked, the cold-start/upgrade case) |
| `suite.py` | Matched A/B driver: every cell on each variant tree, interleaved, order alternating per repetition, shuffled with a fixed seed |
| `analyze.py` | Medians per cell, baseline vs candidate |
| `results/*.jsonl` | Raw per-run records (one JSON object per line) |

## Method
- Host: lambda10 (48 CPU, 251 GiB, Python 3.10.12, SQLite 3.37.2), a shared machine; gateway, mock upstream and load generator are separate processes. No GPU. Baseline and candidate ran on the same host, interleaved, same Python and SQLite.
- Baseline: `9bbfdf29` (master at branch point). Candidate: `bb572194` (this PR head when measured). Source trees came from `git archive`, harness identical for both.
- 3 repetitions per cell (cold-start profile: 1), 10 s measured after 2 s warm-up (15 s / 3 s in the constrained profile), medians reported.
- `open`: no limits, 50,000 prefilled `request_log` rows, 5 ms mock upstream.
- `prod envelope`: gateway in `systemd-run --user --scope -p CPUQuota=300% -p AllowedCPUs=0-2 -p MemoryMax=4G -p MemorySwapMax=0`, a fresh copy of a 1.08 GB synthetic DB per cell (50k log rows, 40k error dumps with ~48 KiB bodies), dashboard/maintenance noise on. Mirrors the production envelope (3 vCPU, 3.8 GiB) measured read-only; the production host itself was not touched.
- Noise: every 250 ms the in-process dashboard queries (log page, usage groups, usage by model, rolling tokens; a daily aggregate and WAL checkpoint every 10th round).

## Reproduce
```bash
# trees: ROOT/base (git archive of the baseline), ROOT/opt (candidate), ROOT/benchmarks/gateway_db (this dir)
python make_synthetic_db.py ROOT/synth2 --gib 1.0 --link-dumps
VARIANTS=base,opt OUT_NAME=open.jsonl python suite.py ROOT open3 3
VARIANTS=base,opt OUT_NAME=prod.jsonl python suite.py ROOT prod 3 --template-db ROOT/synth2
python analyze.py results/<file>.jsonl
```
Results files: `c6-*` are the final-code confirmation run quoted in the PR; `final-*`, `c4-*`, `c5-*`, `open-*`, `prod-*` and the partial `open3-partial-opt2-*` are earlier candidate commits kept as history (`prod-lambda10.jsonl` records the write-lock starvation regression that `0fdd4af1` fixed). `baseline-x1.jsonl` is not committed (x1 desktop, not comparable).

## Final results (c6; baseline `9bbfdf29` -> `bb572194`; medians of 3, columns: rps, p50 ms, p99 ms, TTFT p99 ms, SQL calls/req, commits/req, event-loop lag p99 ms, RSS MB, WAL MB, errors+timeouts)

### Open profile
 cell | n | rps base→opt | p50ms base→opt | p99ms base→opt | ttft99 base→opt | sql/req base→opt | commit/req base→opt | qwait/req base→opt | lag99 base→opt | rssMB base→opt | walMB base→opt | err+to base→opt 
---|---|---|---|---|---|---|---|---|---|---|---|---
 --conc 8 --spread | 3/3 | 80.5→241.5 | 94.6→29.9 | 178.7→66.2 | 178.7→66.2 | 7.4→4.1 | 2.5→2.0 | 56.7→0.6 | 18.1→1.9 | 76.3→76.4 | 17.6→17.6 | 0.0→0.0 
 --conc 64 --spread | 3/3 | 232.7→258.7 | 268.5→249.2 | 454.8→285.6 | 454.8→285.6 | 6.1→4.1 | 2.0→2.0 | 254.6→0.6 | 8.3→1.8 | 76.4→76.6 | 17.7→17.6 | 0.0→0.0 
 --conc 256 --spread | 3/3 | 229.6→252.3 | 1108.6→1005.2 | 2931.4→1326.1 | 2931.4→1326.1 | 6.0→4.2 | 2.0→2.1 | 1006.5→0.7 | 20.0→2.1 | 76.2→76.5 | 17.8→17.6 | 0.0→0.0 
 --conc 1024 --spread | 3/3 | 243.4→209.5 | 4708.9→4451.6 | 6871.3→10450.2 | 6871.3→10450.2 | 10.2→5.2 | 3.8→2.5 | 3257.1→0.6 | 254.9→30.3 | 93.7→92.0 | 17.6→17.6 | 3036.0→1734.0 
 --conc 256 --spread --noise | 3/3 | 243.4→245.4 | 1023.8→1061.7 | 3045.4→1342.9 | 3045.4→1342.9 | 6.1→4.2 | 2.0→2.1 | 956.2→0.7 | 21.3→2.2 | 76.5→76.6 | 17.6→24.5 | 0.0→0.0 
 --conc 64 --stream --spread | 3/3 | 109.4→107.3 | 552.1→617.9 | 885.3→714.6 | 411.3→312.8 | 13.0→10.0 | 5.0→5.0 | 356.3→1.3 | 15.7→2.3 | 76.4→76.6 | 17.7→17.6 | 0.0→0.0 

### Production-envelope profile (3 CPU / 4 GiB, ~1 GiB synthetic DB with linked dumps, noise)

 cell | n | rps base→opt | p50ms base→opt | p99ms base→opt | ttft99 base→opt | sql/req base→opt | commit/req base→opt | qwait/req base→opt | lag99 base→opt | rssMB base→opt | walMB base→opt | err+to base→opt 
---|---|---|---|---|---|---|---|---|---|---|---|---
 --conc 8 --spread --noise | 3/3 | 82.4→243.8 | 61.0→28.4 | 1038.7→82.2 | 1038.7→82.2 | 6.2→4.1 | 2.0→2.0 | 76.0→0.7 | 10.6→2.0 | 62.7→63.8 | 103.5→113.5 | 0.0→0.0 
 --conc 64 --noise | 3/3 | 141.3→247.5 | 263.0→247.6 | 1724.1→377.3 | 1724.1→377.3 | 6.0→4.1 | 2.0→2.0 | 423.9→0.7 | 25.6→2.0 | 63.3→64.0 | 103.6→115.6 | 0.0→0.0 
 --conc 64 --spread --noise | 3/3 | 140.0→238.0 | 281.2→251.1 | 1751.9→433.3 | 1751.9→433.3 | 6.1→4.1 | 2.0→2.0 | 493.7→0.7 | 28.3→2.3 | 63.8→64.2 | 103.3→113.5 | 0.0→0.0 
 --conc 256 --spread --noise | 3/3 | 119.2→206.5 | 2517.0→1053.6 | 3539.7→3815.1 | 3539.7→3815.1 | 5.9→4.1 | 1.9→2.0 | 2048.0→0.8 | 50.0→2.9 | 70.7→69.6 | 103.3→120.3 | 0.0→0.0 
 --conc 64 --stream --spread --noise | 3/3 | 70.1→100.0 | 634.8→651.2 | 4545.3→816.6 | 975.5→386.6 | 12.9→10.1 | 4.9→5.0 | 881.3→1.4 | 21.0→2.6 | 65.8→66.7 | 103.7→113.5 | 0.0→0.0 

### Cold start (same envelope, 40k unlinked error dumps so the startup link backfill runs; 1 repetition)

 cell | n | rps base→opt | p50ms base→opt | p99ms base→opt | ttft99 base→opt | sql/req base→opt | commit/req base→opt | qwait/req base→opt | lag99 base→opt | rssMB base→opt | walMB base→opt | err+to base→opt 
---|---|---|---|---|---|---|---|---|---|---|---|---
 --conc 8 --spread --noise | 1/1 | 78.1→235.3 | 62.5→30.8 | 943.0→79.8 | 943.0→79.8 | 7.1→4.7 | 2.0→2.0 | 113.5→2.2 | 12.0→1.9 | 68.8→71.3 | 103.3→145.4 | 0.0→0.0 
 --conc 64 --noise | 1/1 | 93.1→237.5 | 363.6→262.0 | 5078.2→363.7 | 5078.2→363.7 | 6.2→4.8 | 2.0→2.0 | 766.5→1.7 | 39.1→2.0 | 70.9→72.4 | 103.3→113.5 | 0.0→0.0 
 --conc 64 --spread --noise | 1/1 | 127.2→238.0 | 293.4→263.9 | 3188.4→384.4 | 3188.4→384.4 | 6.1→4.7 | 2.0→2.0 | 470.5→1.8 | 33.7→2.0 | 69.8→72.2 | 103.7→113.5 | 0.0→0.0 
 --conc 256 --spread --noise | 1/1 | 124.9→235.6 | 2387.1→1054.6 | 2990.3→2013.6 | 2990.3→2013.6 | 6.1→4.7 | 2.0→2.0 | 1865.0→2.0 | 50.9→2.5 | 76.4→78.5 | 103.3→113.5 | 0.0→0.0 
 --conc 64 --stream --spread --noise | 1/1 | 62.2→95.9 | 635.4→678.6 | 5756.1→828.9 | 4133.1→361.7 | 13.4→11.4 | 5.0→5.0 | 1075.5→5.2 | 18.5→3.0 | 74.1→76.7 | 103.3→113.5 | 0.0→0.0 

## Merged-head durable group-commit re-validation (2026-12-26)

The merged durable group commit (#2176) was re-validated on the merged head `84ae4ed8` against a matched pre-GC base
on lambda10 in an isolated verified 3 CPU / 4 GiB scope (FD 65536, taskset 30-32, semantic check), including an
x1-x5 onset sweep. Full method, tables and limitations are in `EVIDENCE.md` and
`results/phase3-durable-gc-merged-lambda10-README.md`; the reconstructed acceptance criteria are in `ACCEPTANCE.md`.

## Phase-4 remaining-gap experiments (2026-12-27)

A clean attribution arms (characterization; A remains rejected), B missing x1–x4/x5 valid load/semantic cells, D
failure-recovery prototype tests and E prodmix feasibility were completed on lambda10 in a new isolated 3 CPU /
4 GiB scope. Verdicts are unchanged: A rejected, B negative, D rejected/abandoned (prototype race/WAL/backup defects),
E abandoned (x1 feasible, x10 infeasible). Combined candidates were explicitly skipped. See `EVIDENCE.md`,
`results/phase4-lambda10-gaps-README.md`, `results/phase4-*` and `phase4_scripts/gaps/`.

## Reading the results
- Low and mid concurrency: ~3x throughput and a p99 that is 2-12x lower; per-request SQL calls fall from 6-7 to ~4.1 and queue wait per request from tens or hundreds of ms to under 1 ms.
- The gateway appears CPU-bound at roughly 250 rps in this setup (inference from per-request CPU and the control run, not a profile of the loop) (a control with the request-log write disabled reached ~370 rps in `final-open-lambda10.jsonl`), so at 256 connections the gain is mostly tail latency.
- Known trade-offs: at 1024 connections (overload for both builds) throughput is ~14% lower and p99 higher while failures drop by ~40%; streaming at 64 connections is within noise in throughput with better TTFT and p99; in the constrained profile at 256 connections p99 is ~8% higher while p50 is 2.4x lower.
- RSS is unchanged (within 1-2 MB). The WAL file at the end of a run is 103 MB for the baseline and 113-145 MB for the candidate in the constrained profile; both exceed the 64 MB `DEFAULT_WAL_MAX_BYTES` soft limit because the periodic checkpoint is interval-driven. Why the candidate ends somewhat larger was not isolated (a candidate checkpoint now reports busy instead of waiting while a dashboard read is active; that is a hypothesis, not a measurement).
- The ~370 rps ceiling quoted above is from the earlier `final-open` run with the request-log write disabled (`--no-log`), not from the c6 files.
- Durability settings are unchanged (WAL, `synchronous=NORMAL`, one commit per unit of work).
