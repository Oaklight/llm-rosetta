# Where the gateway's 503s and 502s come from at x5 (merged master 7a50398e)

One synthetic diagnostic cell, build02 S1, same harness/template/schedule as the other x5 cells, with the gateway log and database kept (`--keep`). Raw cell: `phase2-a-b02-x5-master-diag-VALID.jsonl`. Cell: HTTP 200 3,097, 503 636, 502 295, timeouts 1,125, injected errors 107, 0 rows missing, `sched_lag` p99 35 ms.

## Attribution (from the kept `request_log`, 4,511 new rows, and `gw.log`)
| Response | Rows | Exact message | Code path |
|---|---|---|---|
| 502 | 290 (+ rows in the cell total of 295) | `Upstream request failed: Connection to 127.0.0.1:<port> failed: [Errno 24] Too many open files` | `proxy/errors.py` (the "Upstream request failed" 502). The gateway process hit its descriptor limit: `RLIMIT_NOFILE` soft limit **1024** on the host shell (`/proc/<pid>/limits`). |
| 503 | 614 | `All providers for model 'mN' are rate limited until <t>; please retry after that`, duration 0-2 ms | `transport/provider_readiness.py:105`, raised when `quota.signals.note_lane_refusal` has disabled the lane: `RateLimitPolicy` default `after=3` refusals in 300 s, `cooldown_s=60` doubling to 900 |
| 503 | 24 | `synthetic upstream failure` | the mock's injected error (about 40% of the 107 injected errors are 503) |

Chain, read in the log: first `Too many open files` 502 at 11:34:06.8; first lane disabled at 11:34:07.16 (`mock/m7 disabled until ... after repeated capacity refusals (last status 502)`); the first rejection `All providers ... rate limited` at 11:34:10.2. Every `disabled until` line shows `last status 502`: the lane disables are triggered by the descriptor-exhaustion 502s, not by the injected 429/503/500. A disabled lane answers every request for that model with an instant 503 for 60 s. The 503 bursts in the 5-second series (e.g. 206 503s in one bucket) are those windows.

## DB wait
The rejected 503s never reach the DB except for their own log row. Queue wait p99 about 1 ms in every x5 cell (base 0.87 ms, candidate 0.95 ms). DB wait is therefore not the direct cause of either failure. It can still matter indirectly: a long commit stall holds new requests, raising concurrent requests, and each request uses two descriptors (client socket and upstream socket), so about 500 concurrent requests exhaust 1024. The loadgen's own `inflight_peak` of 1,019 in every cell is the same 1024 cap on the harness side. Test of the indirect link: see the raised-limit pair (`phase2-a-b02-x5-nofile*.jsonl`).

## Consequences
- The x5 regime of the existing cells is bounded by `ulimit -n 1024` on both the gateway and the load generator. Differences in 200/503/502 counts between base, candidate and master there include a descriptor-exhaustion cascade.
- Independent robustness finding, not caused by this work: a local `EMFILE` on connect is counted as an upstream capacity refusal, so three of them disable a model's lane for 60 s and double on repeat. One resource error turns into a minute-long outage per model.
- Production relevance depends on the deployment's `LimitNOFILE` (not examined; no production access). Production peak is about 96 in-flight, i.e. about 200 descriptors.

## Result of the raised-limit pair (`phase2-a-b02-x5-nofile-VALID.jsonl`, build02 S1, 3 reps interleaved, `ulimit -n 65536` for gateway and load generator)
Master 7a50398e against the group-commit prototype (write-behind, flush 5 ms). All six cells valid: raised limit in every start record, no pytest or heavy process at any start, `sched_lag` p99 37-46 ms (close to the 50 ms limit), 0 rows missing, error dumps equal error rows (112/112).

| Per-rep median [min, max] | master | prototype |
|---|---|---|
| HTTP 200 / scheduled (5,160 per rep) | 98.4% [98.2, 98.4] | 98.4% [98.4, 98.4] |
| timeouts | 0 [0, 12] | 0 [0, 4] |
| 503 / 502 / 429 / 500 | 42 / 10 / 22 / 29 | 42 / 10 / 22 / 29 |
| commits per request | 2.8 | 0.4 |
| max commit | 3,103 ms [3,035, 3,160] | 465 ms [414, 488] |
| commits over 200 ms | 24 | 2 |
| in-flight peak | 3,062 | 2,701 |
| gateway CPU | 148.7 s | 145.4 s |
| event-loop lag p99 | 136 ms | 158 ms |
| time to first token p50 (conditional on a response) | 45.1 s | 10.8 s |
| non-stream p50 / p95 (conditional) | 48.2 s / 57.3 s | 12.6 s / 62.3 s |
| all-request p50 / p95 / p99 (conditional) | 51.0 / 67.9 / 73.0 s | 39.6 / 57.6 / 67.4 s |

With the descriptor artifact removed, every failure class collapses to the injected errors (503 = 42, 502 = 10): the whole earlier x5 gap in 200s, timeouts, 503s and 502s was the descriptor-exhaustion and lane-disable cascade. Success counts are identical (15,226 vs 15,233 pooled). The two variants differ only in latency, and only in an extreme-overload regime: about 3,000 requests in flight, median latencies of 40-50 s, event-loop lag p99 over 130 ms. There the prototype gives a lower median and first-token time but a worse non-stream p95; the tail is mixed, and none of it is a throughput or success gain.
