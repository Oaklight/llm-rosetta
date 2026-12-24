# Candidate D: dump_bodies split into dumps.db — NEGATIVE RESULT (abandoned)

Question: does moving `dump_bodies` (61% of gateway.db bytes in production) into a sibling `dumps.db` with its own connection/WAL reduce writer stalls, WAL size, or dashboard-read latency?

## Method
- `bench.py prefill|run`: one event loop like the gateway; open-loop request_log inserts (44 rps), error dumps (log-normal bodies, p50 112 KB, p99 2 MB, max 5.4 MB; 0.66/s = production peak share, 5/s stress), a dashboard reader every 250 ms, a 5 s WAL checkpoint. Fixture: 181k request_log rows, 2.6k bodies. Synthetic data only. `--split` ran the (now removed) prototype; `--events` writes an interval trace.
- `prune_bench.py`: at-cap `_prune_error_dumps` scan microbenchmark. Written, NEVER RUN.
- Host lambda10, CPUs 36-41, 3 CPU/4 GiB cgroup, `disk.lock`, `sync` after each fixture copy, 5 interleaved reps per variant.

## Result (results/phase2-d-lambda10-real-ab.jsonl)
Medians base vs split: log p50 0.9/1.0 ms, p99 25.6/22.0 ms, dump p99 44/33 ms, reader p99 6.7/8.1 ms, WAL max 4.0/4.0 MB, checkpoint max 21.5/31.6 ms. 1-2 s writer stalls hit 1/5 base and 2/5 split reps: no difference between variants. Verdict: NOT merge-worthy.

## Stall diagnosis (incomplete)
Baseline-only traced cells (phase2-d-stall-traces/ev_*.json, phase2-d-lambda10-stall-noio.jsonl): 1 of 7 cells had a ~6 s slow window (88 log inserts of ~0.4 s, from 34.3 s). The bench's own checkpoint started 0.75 s AFTER the window began, and checkpoint, dump and log inserts were all slow together, which points to host I/O contention rather than a checkpoint-behind-reader artifact. This is inference: iowait/PSI was not captured in those cells (sampler wiring bug, fixed afterwards); one PSI cell completed (stall-psi-partial, psi_ev_1.json) and showed no stall. Cause NOT confirmed.

## Limitations
Persistence-layer microbenchmark, not the prodmix harness; single host; cgroup+taskset affinity mismatch (39-41 vs 36-38) applied equally to both variants; backup size/time, 5-10x scale and the at-cap prune scan were not measured; earlier lambda10 cells (`DIAGNOSTIC`) had no sync after fixture copy; the 309-test persistence subset passed locally on x1 before the remote-only pytest rule, no remote full-suite run.

The prototype patch is archived as `../prototypes/D-dumps-split.patch` (inert, rejected; original commit bfbaac5c).
