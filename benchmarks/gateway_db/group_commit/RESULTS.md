> **Superseded in part.** This note records the write-behind prototype (candidate A, not durable) and the verdict
> reached at the time. The durable acknowledged group commit it called for was built afterwards and merged as
> #2176; its matched results are in `../EVIDENCE.md` and `../results/phase3-durable-gc-build02-matrix1-VALID.jsonl`,
> and the merged head was re-validated on lambda10 (with the x1-x5 onset) on 2026-12-26 in
> `../results/phase3-durable-gc-merged-lambda10-README.md`.
> Paths to the prototype's tests (`tests/gateway/test_request_log_group_commit.py`) refer to the unmerged branch
> `perf/gdb-a-group-commit`; the prototype source is archived as `../prototypes/A-write-behind-log-queue.patch`.

# Request-log group commit (candidate A): archived result

Status: **verdict reached (06:10): no durable batching for the next release; see the final section.** Earlier status: research continuing by user decision. Target: a single PR for the next release; nothing merged into current-release master without approval. Branch `perf/gdb-a-group-commit` keeps the prototype, tests, harness and raw results. Steps: 503 attribution on merged master at x5, then (only if DB wait is causal) a durable acknowledged batch commit, matched incremental x1/x5 validation, independent review.

## What was built (opt-in, default off)
Write-behind queue for request-log rows (`REQUEST_LOG_FLUSH_MS`, `REQUEST_LOG_BATCH_ROWS` / `request_log.flush_ms`, `batch_rows`). Acknowledgement is at enqueue, so a SIGKILL loses at most the rows queued in the last window (measured 0-2 rows at 440 rps, 5 ms). Semantics and the consumers of pending rows: `AUDIT.md`.

## Evidence (raw files: `../results/phase2-a-*`; VALID/DIAG in the name)
- Correctness gate (lambda10, x1, 3 cells, tree 7cf8a05c): error dumps == error rows (32/32), 0 rows missing, 0 null tokens/TTFT. The gate found a real bug first: a dump whose request row was still queued violated the `error_dumps.request_log_id` foreign key and was dropped (25-27 of 32 dumps). Fixed by flushing before a dump insert.
- x1 prod profile (lambda10, locked base vs candidate): commits/request 4.36 -> 1.27; non-stream p50 -8%; client p99 unchanged. A small gain at production peak.
- x5 matched pair + merged master `7a50398e` (build02 S1, 3 reps each, 180 s; pooled 15,480 scheduled):
  | | base | candidate | master (#2171) |
  |---|---|---|---|
  | HTTP 200 | 9,014 (58.2%) | 11,192 (72.3%) | 9,393 (60.7%) |
  | timeouts | 4,661 (30.1%) | 3,452 (22.3%) | 3,616 (23.4%) |
  | 503 | 1,010 | 118 | 1,396 |
  | commits/req (median) | 4.2 | 0.8 | 2.9 |
  | max commit (median) | 964 ms | 412 ms | 990 ms |
  Master closes about 17% of the candidate's HTTP 200 gain and 86% of its timeout gain; the timeouts turned into 503/502 responses. Overload only (in-flight peak 1,019); ranges: see the jsonl.
- Latency percentiles are conditional on a response (23-30% timed out), so they are not compared.

## Confounds (the gain is not an isolated group-commit effect)
Commit grouping, write-behind acknowledgement (the request path no longer waits behind large dump writes), the profile write-back path (candidate: Python SELECT+UPDATE; base/master: SQL `json_set`), and the dump flush barrier. A stream outlives the 5 ms window, so stream write-backs are not merged into the insert; the commit saving is cross-request grouping.

## Open question: where the gateway's own 503s come from
Base and master return hundreds of 503s per rep at x5 (the mock injects about 2%, roughly 100). The circuit breaker is not the source: it defaults to `enabled=False` and the benchmark config does not enable it. The path is not identified. The single diagnostic cell that would have attributed it (master, x5, kept DB and gateway log) **failed to start**: my launch left `PYTHONPATH` unset for the gateway (`ModuleNotFoundError: llm_rosetta_gateway`), so it produced no data (`phase2-a-b02-x5-master-diag-FAILED-contention.log` records the start state). It was not rerun, by decision.

## Plan (continuing)
1. Before any batching work, attribute the 503s on merged master at x5: one cell with `--keep`, then group `request_log` rows by `error_detail` and match each message to its code path; correlate bursts with commit stalls. If DB wait is not the cause, drop A.
2. If DB wait is the cause, build a **durable acknowledged** batch commit on master (leader/follower, flush when the writer is idle, no timer, `finalize_entry` and the SQL `json_set` path inside the flush, no write-behind). It keeps today's acknowledgement under process crash (`synchronous=NORMAL` unchanged) and will likely recover less than the write-behind prototype.
3. Measure master against that build at x1 and x5 on one host, interleaved, at least 3 reps, with the accounting gate (dumps == error rows at x1, 0 rows missing) and the contention record per cell.
4. Reuse: `group_commit/bench.py` (kill -9 loss test), the tests in `tests/gateway/test_request_log_group_commit.py` (fault, equality, FK barrier), and `AUDIT.md`.


## Final verdict (after the 503 attribution and the raised-limit pair)
The x5 gap between base/master and the prototype was an artifact: the gateway and the load generator both run with a 1024-descriptor limit, about 500 concurrent requests exhaust it, the resulting 502s are counted as capacity refusals, and three of them disable a model's lane for 60 s (the 503s). With the limit raised, master and the prototype succeed identically (98.4% HTTP 200, 0 timeouts, errors equal to the injected ones). The prototype lowers commits per request (2.8 to 0.4) and the worst commit stall (3.1 s to 0.47 s), and in extreme overload (about 3,000 in flight, 40-50 s latencies) it lowers the median and first-token time, but its non-stream p95 is worse. No success or throughput gain; production peak is about 96 in flight. Group commit is not justified for the next release.

Separate issues found (not part of A): (1) a local `EMFILE` on connect is counted as an upstream capacity refusal and can disable a lane for a minute; (2) the deployment's descriptor limit should be checked against about two descriptors per in-flight request; (3) at x5 the gateway is bound by its single event loop (loop lag p99 over 130 ms), not by the database. One open, unmeasured point at the time: where between x1 and x5 the latency effect of the DB write-lock stalls begins;
it was not run then. Measured on lambda10 2026-12-26 (merged-head durable-GC re-validation): base all p50 1.79 s
(x1) -> 2.53 s (x2) -> 13.95 s (x3) -> 36.15 s (x4) -> 54.03 s (x5); the effect is visible by x3 and severe at x4.
See `../EVIDENCE.md` and `../results/phase3-durable-gc-merged-lambda10-README.md`.
