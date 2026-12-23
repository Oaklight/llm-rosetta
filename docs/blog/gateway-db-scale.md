---
title: "Gateway database performance: Phase 1 and Phase 2"
---

# Gateway database performance: Phase 1 merged, Phase 2 wrapped up for this release

**Status as of 2026-12-23.**

- Phase 1 merged in [#2168](https://github.com/Oaklight/llm-rosetta/pull/2168) (`0f7437b1`).
- Phase 2 request-log improvements [#2171](https://github.com/Oaklight/llm-rosetta/pull/2171), [#2172](https://github.com/Oaklight/llm-rosetta/pull/2172), [#2173](https://github.com/Oaklight/llm-rosetta/pull/2173) and [#2174](https://github.com/Oaklight/llm-rosetta/pull/2174) are merged into master. The final stream write path now needs two commits, down from five in Phase 1; non-stream requests retain their two commits and original timing semantics. [#2170](https://github.com/Oaklight/llm-rosetta/pull/2170) also landed bounded local lane admission and accounting.
- The five experimental candidates A–E are not shipping: B–E had negative results, and the follow-up group-commit experiment (A) removed a file-descriptor confounder and found no throughput or success-rate gain. SQLite stays. These code changes are not yet in a tagged release as of this date.

## Summary

- The gateway wrote every request to one SQLite connection with one worker thread. That connection also served the dashboard, retention, backfills and the job store. Under concurrency, requests queued behind each other inside the database layer.
- Phase 1 removed per-request work that scaled with table size, serialised writes correctly, and moved reads to a second read-only connection. Against the pre-change baseline, on the same host, interleaved, medians of 3:
    - At 8 connections, throughput went from 80 to 242 requests/s and p99 from 179 ms to 66 ms.
    - In a 3 CPU / 4 GiB envelope with a ~1 GiB database and dashboard noise, p99 at 8 connections went from 1.04 s to 82 ms.
    - At 256 connections, throughput barely moved (230 to 252 requests/s) but p99 halved (2.93 s to 1.33 s).
- Three costs came with it: a small, deliberate retention change; worse behaviour once the gateway is overloaded far past its capacity; and a slightly larger WAL file in one profile. They are described in full below.
- SQLite stays. A real deployment writes well under one request per second on average and about 40 per second at its burst peak. The merged code sustains roughly 250 requests/s in our benchmark. The contention was the problem, not the engine.

## Why we looked at this

The gateway is a single-process HTTP proxy. Every proxied request writes one row to a request log in SQLite. Streaming requests update that row several more times: stream profile, time to first token, usage. The same database also serves:

- the admin dashboard's aggregate queries,
- retention and cleanup jobs,
- startup backfills,
- the background job store.

Nothing in that list is slow on its own. The problem showed up when they ran at the same time. A dashboard aggregate or a cleanup batch made every request's insert wait.

## Where the time went

We profiled with a mock-upstream benchmark. The gateway code was not modified. The harness only counted statements, commits, worker-queue wait, event-loop lag, RSS and WAL size. Each request on the baseline paid about 7 SQL statements and 2 to 2.5 commits. Three access patterns dominated.

| Access pattern | Why it hurts | Cost grows with |
|---|---|---|
| A full `COUNT(*)` over the request log on every insert, to decide whether the retention cap was reached | Each insert scans the table | Table size |
| `SELECT`, then `UPDATE`, then commit, to merge the stream profile into a JSON column | Three round trips on the shared thread per streamed request | Number of streams |
| A prune on every insert once the store sits at its cap: a `DELETE`, an ops-log row and two commits | A store at its cap pays this on every request | Time spent at the cap |

Underneath all three, one worker thread served every caller. A dashboard aggregate or a startup backfill occupied that thread, and every request statement waited for it. At 8 concurrent connections the baseline spent 57 ms per request waiting in that queue. At 256 connections it spent about 1 s.

## Method

We want a number that survives a skeptical reader, so the method matters as much as the result.

- **Matched A/B.** Baseline and candidate source trees come from `git archive`. The harness is identical for both. Every cell runs on both, interleaved, with the order alternating per repetition and shuffled with a fixed seed.
- **Same host, same Python, same SQLite.** The primary host was a shared 48-core Linux machine (Python 3.10, SQLite 3.37.2). The gateway, the mock upstream and the load generator were separate processes.
- **Repetitions.** 3 per cell, medians reported. The cold-start profile ran once. The published tables report medians only; we did not publish spread.
- **Synthetic everything.** No real provider, credential or production data. Keys are generated, the upstream is a deterministic mock with fixed latency, and the databases are generated.
- **Two profiles.**
    - *Open:* no limits, 50,000 prefilled log rows, 5 ms mock upstream.
    - *Production envelope:* the gateway inside a cgroup of 3 CPUs and 4 GiB, with a 1.08 GB synthetic database (50k log rows, 40k error dumps of about 48 KiB each) and a dashboard-noise task. The task runs the in-process dashboard queries every 250 ms. We chose this envelope to mirror a real deployment's size, which was measured read-only. The real host was not touched.
- **Closed-loop load.** Connections wait for a response before sending the next request. This is the right tool for finding the ceiling. It understates what a bursty real client does, which is why Phase 2 builds an open-loop harness.

Method, commands and raw results are in `benchmarks/gateway_db/` in the repository. Raw per-run JSONL lives in `benchmarks/gateway_db/results/`.

## What Phase 1 changed

1. **Cached success count.** The in-memory count only decides whether a prune is due. The prune always recounts, so a stale cache cannot delete rows that are within the cap.
2. **One-statement profile merge.** A single `UPDATE ... json_set(...)` replaces the read-modify-write. It has the same shallow-replace semantics as `dict.update`, with a Python fallback when SQLite lacks the JSON functions.
3. **A write lock.** The lock is task-reentrant and held from a write's first statement to its commit. Before this change, `transaction()` only excluded other `transaction()` users. Another writer's `commit()` could commit a half-finished unit, and a rollback could discard another writer's rows.
4. **Batched count-cap prune.** See the retention trade-off below.
5. **A second, read-only connection** with its own thread, in WAL mode, for dashboard and history queries and for the dump-link matching reads. A task that is inside a unit of work, or holds the write lock, keeps reading on the writer so it sees its own uncommitted statements.

Commits are separated by concern in the PR.

## What did not work, and what review caught

A negative result is a result. These are the approaches that failed or were wrong the first time.

- **A method-wide write lock starved the request path.** Our first lock covered each maintenance method end to end. With about 40,000 unlinked error dumps, the startup backfill held the lock for about 25 s, and the request log stalled. The first production-envelope run recorded this: the candidate at that commit completed almost no requests in the measured window and reported errors or timeouts, while the baseline served 66 to 118 requests/s across the same cells. The fix locks per batch. The backfill matches dumps without the lock and applies links in locked batches of 1,000. Cleanup, trim and prune loops lock one delete batch at a time. A regression test covers it, and the run is kept in `benchmarks/gateway_db/results/` as a record of the regression.
- **Dump-link matching on the writer thread.** The backfill issues one full-scan `SELECT` per unlinked dump. On the writer thread, each 6 ms scan made every request statement wait a turn. The reads now use the read-only connection. Only the link `UPDATE`s use the writer.
- **A stale cached count could delete rows within the cap.** Another process, such as the database cleanup CLI, can delete rows. A stale-high cache would then trigger a prune that removes rows that are within the cap. The prune now recounts before every count-cap prune. Because pruning is batched, that is once per prune, not once per insert.
- **Review findings.** An independent read-only reviewer was given the diff and the areas to audit, not our conclusions. It found no deadlock, committed-data-loss or stale-read bug. It did find four things, all fixed with tests: failed or cancelled write units are rolled back by the outermost lock holder; a checkpoint no longer waits behind the reader; JSON edge cases (backslash keys, `NaN`) use the Python merge; and the prune's count plus first batch is one locked unit.

## Correctness and behaviour trade-offs

### Retention slack

Unchanged by Phase 1:

- the successful-row count never exceeds `success_max`;
- error rows are not pruned by count;
- hidden rows count toward the cap;
- oldest rows go first;
- duplicate ids are ignored.

Changed: for `success_max >= 500`, a prune now removes down to `cap - min(100, cap // 500)`. At the default cap of 50,000 that leaves at most 100 rows (0.2%) fewer than before. The ops log gets one prune event per batch instead of one per row. Caps under 500 stay exact.

Why we accepted it. Without the slack, a store at its cap ran a `DELETE`, an ops-log row and two commits on every request. The PR measured 8.2 SQL calls per request and about 190 requests/s at saturation without it, against 4.1 and about 260 with it. If exact-to-cap retention matters more to you, reverting is a one-line change.

### `synchronous=NORMAL` stays

Durability settings are unchanged: WAL mode, `synchronous=NORMAL`, one commit per unit of work. With these settings, a process crash does not lose committed data. A power loss or operating-system crash can lose the most recent commits, but cannot corrupt the database. This is standard SQLite behaviour. For a request log, we judged that acceptable, and we did not change it. Phase 2 candidate A would add an opt-in mode that widens the loss window on purpose; see below. It is default off in the prototype.

### Overload got worse

At 1,024 connections, which is overload for both builds, the candidate's results were:

| | Baseline | Phase 1 |
|---|---|---|
| Throughput | 243 requests/s | 210 requests/s (−14%) |
| p99 | 6.9 s | 10.5 s |
| Failures (errors + timeouts) | 3,036 | 1,734 (−43%) |

Phase 1 completes fewer requests per second but fails fewer. We have not isolated why. A plausible reading is that the baseline sheds load through failures that the candidate now queues instead, but that is a hypothesis, not a measurement. If you run this gateway far beyond ~250 requests/s on one process, you should read this row. It is also an argument for admission control (a bounded queue that rejects early), which is not part of this work.

In the constrained profile at 256 connections, p99 was about 8% higher (3.54 s to 3.82 s) while p50 was 2.4x lower (2.52 s to 1.05 s).

### Queue wait moved; it did not disappear

Per-request wait in the database worker queue fell from hundreds of milliseconds (1,006 ms at 256 connections) to under 1 ms. Yet at 256 connections p50 latency barely changed (1,109 ms to 1,005 ms). The reason is arithmetic. In a closed loop, mean latency is connections divided by throughput (Little's law): 256 / 252 requests/s is 1.02 s, which matches the measured p50. The wait did not vanish; it moved out of the database queue to wherever the process is limited. In this benchmark, the gateway appears CPU-bound at about 250 requests/s. That is an inference from per-request CPU and a control run with request-log writes disabled (about 370 requests/s), not a profile of the event loop. Where exactly the remaining time goes is an open question, and candidate E tests part of it.

The practical consequence: at high connection counts, Phase 1 mostly improves the tail, not the median or the throughput.

### WAL file size

In the constrained profile, the WAL file at the end of a run was 103 MB for the baseline and 113 to 145 MB for the candidate. Both exceed the 64 MB soft limit, because the periodic checkpoint is interval-driven. We have not isolated why the candidate ends larger. One hypothesis is that a checkpoint now reports "busy" instead of waiting while a dashboard read is active. That is a hypothesis, not a measurement.

## Results

Medians of 3 repetitions, baseline `9bbfdf29` to candidate `bb572194` (the PR head when measured). Same host, interleaved. Reported as baseline → candidate.

### Open profile

| Cell | Throughput (req/s) | p99 | SQL calls per request | Queue wait per request |
|---|---|---|---|---|
| 8 connections | 80.5 → 241.5 | 179 ms → 66 ms | 7.4 → 4.1 | 56.7 → 0.6 ms |
| 64 connections | 232.7 → 258.7 | 455 ms → 286 ms | 6.1 → 4.1 | 254.6 → 0.6 ms |
| 256 connections | 229.6 → 252.3 | 2.93 s → 1.33 s | 6.0 → 4.2 | 1,006.5 → 0.7 ms |
| 256 connections + dashboard noise | 243.4 → 245.4 | 3.05 s → 1.34 s | 6.1 → 4.2 | 956.2 → 0.7 ms |
| 1,024 connections (overload) | 243.4 → 209.5 | 6.87 s → 10.45 s | 10.2 → 5.2 | 3,257.1 → 0.6 ms |
| Streaming, 64 connections | 109.4 → 107.3 | 885 ms → 715 ms (TTFT p99 411 → 313 ms) | 13.0 → 10.0 | 356.3 → 1.3 ms |

### Production envelope (3 CPU / 4 GiB, ~1 GiB database, dashboard noise)

| Cell | Throughput (req/s) | p99 |
|---|---|---|
| 8 connections | 82.4 → 243.8 | 1.04 s → 82 ms |
| 64 connections | 140.0 → 238.0 | 1.75 s → 433 ms |
| 256 connections | 119.2 → 206.5 | 3.54 s → 3.82 s |
| Streaming, 64 connections | 70.1 → 100.0 | 4.55 s → 817 ms (TTFT p99 976 → 387 ms) |

### Cold start (40,000 unlinked error dumps, so the startup backfill runs; 1 repetition)

| Cell | Throughput (req/s) | p99 |
|---|---|---|
| 8 connections | 78.1 → 235.3 | 943 ms → 80 ms |
| 64 connections | 93.1 → 237.5 | 5.08 s → 364 ms |

### What did not change

- Commits per request stayed at about 2 for non-streaming requests. The win is not fewer commits. It is fewer statements, no table scan per insert, correct serialisation, and no queueing behind reads. We did not itemise why a request needs a second commit.
- RSS is unchanged, within 1 to 2 MB.
- Streaming at 64 connections is within noise on throughput. TTFT and tail latency improved.

Rows quoted from the final run are copied from `benchmarks/gateway_db/README.md`. Treat spread as unknown: with 3 repetitions we report the median only, and differences of a few percent (such as the 256-connection open cells) are inside what we would expect from run-to-run variation.

## A production-shaped workload (sanitized)

The benchmark above is closed-loop and saturating. A real deployment looks nothing like that, so before Phase 2 we measured one deployment read-only and reduced it to aggregates. We keep only the shape here: no hostnames, paths, credentials, provider or model identifiers, or raw traffic.

| Property | Shape |
|---|---|
| Process | One gateway process, 3 vCPU and under 4 GiB, shared with other services |
| Database | About 0.8 GB. Stored error-dump bodies are about 60% of the bytes. The request log is a small fraction in bytes, plus its indexes |
| Dump bodies | A few thousand; median about 100 KB, tail to several MB |
| Request volume | Tens of thousands of requests per day, rising. Average well under 1 request/s |
| Bursts | Per-second peaks around 40 requests/s. About 100 requests in flight at the worst moment (derived from end time and duration, so inferred) |
| Mix | About three quarters streaming; streams run a median of about 2 s with a p99 around 25 s; prompts are hundreds of KB; about 2–3% errors, so a small share of requests write a large error dump |
| Background load | Cleanup and trim jobs produce bursts of ops-log rows |
| WAL | Observed at a few MB, with auto-checkpoint working |

Limits of this measurement: one 18-day window, the numbers come from request end times (no start timestamp, and retries are not recorded), and commit rates were not measured. We inferred roughly one request-log insert per request. The trend is rising, so any capacity plan needs headroom.

What it tells us:

1. The deployment is nowhere near the ~250 requests/s ceiling. Peak load is roughly a sixth of it. Raw throughput is not the metric that matters for Phase 2.
2. The real risks are different: bursts on a small CPU budget, large error-dump blobs sharing the WAL and checkpoint with the request log, and cleanup bursts. Phase 2 candidates are judged on tail latency, write stalls and WAL behaviour under those conditions, not on requests per second.

## Why SQLite is still the right engine here

- The write rate is tiny relative to what SQLite does well. At ~4 statements per request and ~250 requests/s, the database handles about 1,000 statements/s. A burst peak of ~40 requests/s is about 160.
- WAL mode gives concurrent readers beside the single writer. Phase 1 used exactly that property by adding the second connection. The slowdown came from our own use of one thread and one lock, not from SQLite's single-writer model.
- Zero required dependencies and one file are product features. This is a self-hosted gateway whose users often run it in a single container. A client-server database would add an operational dependency for a workload that does not need one.
- The evidence points elsewhere. When we disabled request-log writes in a control run, throughput rose from ~250 to ~370 requests/s: the database accounts for part of the ceiling, not all of it. The rest is in the process itself.

What would change our mind: sustained write rates in the high hundreds of requests/s per instance, multiple gateway instances that must share one log, or retention volumes where one file stops being practical. None applies to the measured deployment.

## Phase 2: five candidates (status at the release wrap-up)

Phase 2 asks what to do next given the production shape. The rules for each candidate: separate branch, compared independently (not bundled), interleaved repeated A/B against the Phase 1 head, and a verdict that may be "not worth merging". A candidate with an effect inside run-to-run noise gets no claim.

The shared harness for Phase 2 is an open-loop, production-mix load generator. Arrivals follow a seeded piecewise-constant rate profile (a 120 s cycle that rises from about 2 requests/s to a 44 requests/s peak for 5 s), do not wait for responses, and are drawn from one RNG before the run, so every variant sees the identical trace. Body sizes, stream/non-stream mix and injected errors follow the sanitized shape above. It has landed on the Phase 2 integration branch (`perf/gateway-db-scale`, `benchmarks/gateway_db/prodmix/`), not on `master`. Its smoke cells only validate the harness and are not results. The completed comparisons are reported below; the production-rate gate establishes correctness, not a matched performance result.

**Status labels.** "Evidence" below is what exists today. "Prototype" means code exists on a branch. "Merged" means in `master`. None of the five experimental candidates is merged; the separately reviewed write-path improvements are described below.

| | Candidate | Hypothesis | Evidence so far | Status |
|---|---|---|---|---|
| A | **Group commit** (opt-in write-behind for request-log rows) | Batching can reduce commit and lock traffic | Initial 5× overload test was confounded by descriptor exhaustion. Raised-limit, interleaved follow-up: HTTP 200 share 98.4% in both arms, commits/request 2.8 → 0.4, mixed latency tails | **Not shipping; no PR.** Evidence retained; durable batching not justified for the next release |
| B | **Pre-aggregated usage tables** (rollups kept by triggers) | Dashboard aggregates scan the request log every time | A matched end-to-end run (16 cells) and a read-side micro A/B. No end-to-end effect; see below | **Closed as a measured negative result.** Not worth shipping on its own |
| C | **Checkpoint policy** | Control when the WAL is checkpointed so large writes do not stall requests | A 6-policy micro-benchmark and a 3-variant gateway-level run. No latency gain, a much larger WAL; see below | **Closed as a measured negative result.** Not worth shipping |
| D | **Split dump bodies into their own database file** | Dump bodies are ~60% of the production file bytes and arrive in blobs up to several MB. Moving them out would take them off the request log's WAL and checkpoint path | A dependency audit and a matched micro-benchmark (5 interleaved repetitions). No gain; see below | **Abandoned; not merge-worthy.** The decision rule was to stop without a win, so the migration was never built. Prototype code is dropped |
| E | **Multiple worker processes** (`serve --workers N`) | If the process is CPU-bound near 250 requests/s, more processes raise the ceiling | A matched closed-loop run (5 interleaved repetitions, 25 cells, 0 errors) and a shared-state audit. More workers made non-stream worse; see below | **Abandoned with negative evidence.** Prototype code is dropped |

**Decision update (2026-12-23).** B and C were closed as measured negative results; D and E were abandoned after negative results. A was initially deferred, then investigated further. Its raised-descriptor-limit comparison removes the earlier apparent success advantage; no durable batching implementation or PR is planned on this evidence.

### Negative results: D and E

Both were abandoned by decision **after** they produced valid, matched, measured results. Both measurements are narrow (D: a persistence micro-benchmark; E: closed-loop, non-stream). Neither is evidence from the production-mix harness.

**D, separate dump database.** Persistence micro-benchmark in the Phase 1 style, same host, 3 CPU / 4 GiB cgroup, 44 requests/s plus about 0.66 error dumps/s, 5 interleaved repetitions per variant, same seed, fixtures synced after copying. Medians, baseline versus split:

| Metric | Baseline | Split |
|---|---|---|
| Log insert p99 | 25.6 ms | 22.0 ms |
| Log insert max | 54.7 ms | 72.5 ms |
| Dump insert p99 | 44 ms | 33 ms |
| Reader p99 | 6.7 ms | 8.1 ms |
| WAL peak | 4.0 MB | 4.0 MB |
| Checkpoint max | 21.5 ms | 31.6 ms |

There is no consistent gain: some tails improve, others worsen, and the log-insert maximum and the reader p99 are worse. SQLite's auto-checkpoint already caps the WAL at 4 MB. Writer stalls of 1–2 s hit 3 of 10 repetitions, 1 of 5 on the baseline and 2 of 5 on the split. So the split does not remove them, and large-blob commits do not cause them. Baseline-only traces of the stalls did not capture I/O pressure, so their cause is unexplained. Not measured: backup size and time, the prune scan at the cap, 5–10× scale, and confirmation with the production-mix harness.

Earlier D cells were invalid (diagnostic only): the fixture was not synced after copying, so page-cache writeback confounded writer latency. Check this in your own SQLite benchmarks.

What the dependency audit (code reading) found:

- `dump_bodies` is content-addressed by hash and referenced from `error_dumps` by a soft hash reference, with no foreign key.
- `error_dumps.request_log_id` has a hard foreign key to the request log.
- Hidden-range visibility covers the request log, error dumps and the ops log, not `dump_bodies`.
- Even today the body insert and the error-dump insert are separate commits, so a "body without a row" window already exists. Orphan bodies are reclaimed by sweeps. The sweep that scans `error_dumps` only runs above the dump cap (default 10,000), and the measured deployment holds about 2,600.
- A split would have needed a second connection and WAL, cross-file orphan collection, and backup, integrity-check, CLI and size-accounting changes for the second file.

The production aggregates behind the original expectation: dump bodies were 61% of file bytes in about 2,600 rows, arriving at about 0.3 per minute. That is many bytes but a very low commit rate, which fits a split buying nothing in the micro-benchmark.

**E, multiple workers.** Closed-loop, 64 connections, non-stream, 3 CPU / 4 GiB cgroup, 5 interleaved repetitions, 25 cells, 0 errors, median:

| Workers | Throughput (req/s) | p99 |
|---|---|---|
| Baseline | 205 | 398 ms |
| 1 | 229 | 392 ms (same as baseline within noise) |
| 2 | 173 | 831 ms |
| 3 | 180 | 1,137 ms |
| 4 | 184 | 1,257 ms |

More workers lowered throughput and raised p99 by two to three times. The cause is inferred, not instrumented: per-statement timings show all workers serialising on the one SQLite write lock, and the first write of each unit rose from 0.4 to 8 ms per request.

A single-process profile at the ceiling (180–225 requests/s): the event-loop thread uses about 90% of one core, the database worker about 16%, and the database costs about 3 ms per request. The profile is flat: JSON encoding, the fidelity checker, validation, logging and asyncio.

The shared-state audit found state that is broken or degraded under N workers:

- startup migration and backup (races);
- persisted counters and dashboard totals (per-process memory, last writer wins);
- admin sessions, log-out-all and config reload;
- the key-store cache (a revoked key keeps working on other workers);
- per-process rate limits (the limit becomes limit × N);
- quota probes and 429 demotions;
- the agent-session ledger and tool bridge (must be pinned to one worker);
- rotating OAuth token refresh and the tunnel owner (audit only).

Safe: job claiming (exactly-once, tested), the hop limit and hash-based affinity. Nine strict-xfail tests record the breakages that were tested.

The `accept()` finding: `SO_REUSEPORT` balances connections when they are accepted, so keep-alive clients that connect before the last worker is listening stay on the early workers (measured calls per worker 7,329 and 0). The same happens to real long-lived clients after a restart.

Limits of the E evidence: one host, 3 CPUs, about 2 commits per request. The single-process ceiling cells are single repetitions from an earlier harness version. Two single-repetition probes of one process under production-shaped load (3 CPU / 4 GiB): at the production-shaped rate the gateway used about 0.37 of one core; at 10 times that rate it overloaded, with about 63% of requests timing out client-side and the event loop saturated at about one core. The multi-worker run on the production-mix harness was never run (cancelled), so whether extra workers help in a heavy-overload case is untested. In the startup-migration test, 3 of 4 simultaneous starters crashed with an integrity error.

The lesson for SQLite deployments: with one database file, extra processes buy no write capacity. They add contention on the write lock, and they break in-process state.

### Negative result: B, pre-aggregated usage tables

Closed as a measured negative result. The cells are valid. Setup: production-shaped open-loop load, mock upstream, 3 CPU / 4 GiB limit, baseline and candidate interleaved, 4 repetitions per variant in each of 2 conditions (quiet, and with concurrent dashboard-style read noise), 16 cells. Every cell passed the accounting gate: 0 rows missing, 0 empty stream token or TTFT fields.

- **End-to-end latency: no effect.** All-request p99 was 26,105 ms against 26,109 ms (quiet) and 26,104 against 26,101 ms (noise). The tail of the upstream stub dominates, and the spread between repetitions is wider than any gap.
- **Write cost: not free.** Commit p99 went from 24.9 to 27.1 ms (quiet), and database execution time rose 5% (quiet). Under read noise, database execution time fell 9% and gateway CPU fell 6%, with no latency change.
- **Read side** (a separate same-host micro A/B, 181k synthetic rows): the queries the rollup covers dropped from 529 to 72 ms (by key group), 445 to 54 ms (by model) and 226 to 34 ms (30 days, by day). Those queries only run when someone opens the Keys tab or the token modal, or runs the CLI. The 3 s dashboard poll depends on queries the rollup does not cover. One of them, daily activity from the log, stayed at about 400 ms, so the poll gains nothing.
- **Cost:** a schema migration and 3 triggers on the hottest table.

Verdict: not worth shipping on its own. A 4–8× speedup on a query that runs rarely is not an end-to-end win. A rollup only pays when the polled queries are covered as well.

Caveats. The 16 end-to-end cells used the load generator before its stale-connection fix, so both variants carry about 20 client timeouts per cell, equally. The backfill cost was never measured. We do not fill that gap here.

### Negative result: C, WAL checkpoint scheduling

Closed as a measured negative result. Setup: production-shaped open-loop load, mock upstream, 3 CPU / 4 GiB limit, interleaved. Three variants: the baseline (SQLite's default auto-checkpoint), auto-checkpoint off, and a policy-driven checkpoint with a 16 MB threshold.

- **Micro-benchmark (valid), 6 policies × 5 repetitions.** Inline-blob insert p99 ranged from 29 to 107 ms across policies, and the ranges overlap. Raising the auto-checkpoint alone shows no clean win. With auto-checkpoint off, the WAL reaches about 42 MB.
- **Gateway level (valid), 2 matched repetitions per variant, 6 cells, 0 rows missing.** Request, non-stream and TTFT p99 are identical to the millisecond across the three variants (about 25.3 s, 22.3–22.7 s and 26.3 s, set by the mock's stream tail). Commit p99 overlaps (about 22–33 ms). Commits over 200 ms: baseline 2 of 2, auto-checkpoint off 0 of 1, policy 0 of 2. That is within noise at n = 2. WAL peak: 5 MB for the baseline, 135 MB for "off", 22–31 MB for the policy, so the footprint is 4–27 times larger. The policy trades disk space for no measured latency gain.
- **Diagnostic only, not for any claim.** A third repetition without the host lock (baseline and "off" only; load average up to 12.6, I/O pressure not recorded). And a single-host trajectory run on an unpinned laptop-class filesystem, where writer stalls of 0.8–1.0 s coincided with `TRUNCATE` checkpoints and a pinned reader held the WAL near 59 MB. That is indicative, not shown on the benchmark host.
- **A caveat to record.** An earlier single baseline cell on a different host showed a 77 MB WAL and a 600 ms commit maximum. It did not reproduce on the benchmark host (WAL 5 MB). We give no cause and draw no cross-host conclusion.

Verdict: not worth shipping. With commits of about 4 KB and a periodic `TRUNCATE`, the checkpoint behaviour that already ships was adequate at this workload.

Gaps: repetitions 3 to 5, 5× and 10× load, dashboard noise, and a gateway test with a held reader were not run.

### Candidate A, group commit: initial result and corrected comparison

The prototype is opt-in write-behind (default off), not a durable group commit: `add()` returns when the row is in memory. Evidence (valid cells, same host, 3 repetitions per arm, 5× the production-shaped rate, 180 s each, 3 CPU / 4 GiB; baseline and candidate with a 5 ms flush window were interleaved, and a third arm, merged `master`, was run afterwards; evidence commit `6f43affd`):

| 3 repetitions, summed | Baseline | Candidate A | Merged `master` (#2171) |
|---|---|---|---|
| HTTP 200 responses (measured window only) | 9,014 | 11,192 | 9,393 |
| Client timeouts (whole run, warm-up included) | 4,661 | 3,452 | 3,616 |
| HTTP 503 (measured window only) | 1,010 | 118 | 1,396 |
| HTTP 502 (measured window only) | 777 | 673 | 1,045 |
| Commits per request (median of 3) | 4.16 | 0.755 | 2.94 |

The third arm is the merged stream write-back change: `master` at the #2171 merge commit (`7a50398e`), run in the same harness, template database and flags. **It was run afterwards, as three cells in sequence, not interleaved with the other two arms.** The `master` tree also contains other changes merged since the baseline commit, so the difference between the baseline and `master` is not attributable to #2171 alone. #2172 (`01039d64`) merged after that tree and is not in it.

**Two cohorts are mixed in this harness, and we do not hide it.** Each repetition schedules 5,160 requests in the measured window and 5,372 in the whole run (212 more during warm-up). The status counts (HTTP 200, 503, 502 and the other codes) cover only requests from the measured window that got a response. The timeout count is `scheduled − responded` over the whole run, warm-up included. So a numerator from one cohort and a denominator from another cannot give an exact per-request success probability, and we do not present either percentage below as one.

For orientation only, the HTTP 200 counts expressed both ways:

| HTTP 200 share | Baseline | Candidate A | Merged `master` |
|---|---|---|---|
| Over scheduled requests in the window (15,480) | 58.2% | 72.3% | 60.7% |
| Over scheduled requests including warm-up (16,116) | 55.9% | 69.4% | 58.3% |
| Per repetition, window denominator (5,160): range, median | 57.0–60.1%, 57.5% | 69.4–75.9%, 71.6% | 56.3–65.3%, 60.4% |

Raw 200 counts per repetition: 2,942 / 2,969 / 3,103 (baseline), 3,917 / 3,579 / 3,696 (A), 2,907 / 3,368 / 3,118 (`master`). The sums are totals over three repetitions, not medians; medians appear only where marked. Timeouts as a share of the whole run (denominator 16,116): 28.9%, 21.4% and 22.4%; we have no window-only timeout count. With 3 repetitions per arm we make no significance claim. In counts: `master` has 379 more HTTP 200 responses than the baseline, against 2,178 more for A, and 1,045 fewer timeouts than the baseline, against 1,209 fewer for A.

**Commit and non-stream metrics** (per-repetition values, range or median of 3):

| | Baseline | Candidate A | Merged `master` |
|---|---|---|---|
| Commit time p50 | 0.25 ms | 0.51 ms | 0.37 ms |
| Commit time p99 | 36.7–37.8 ms | 59–77 ms | 52–58 ms |
| Commit time max | 962–994 ms | 214–789 ms | 972–1,127 ms |
| Commits over 200 ms | 17–18 | 2–10 | 23–30 |
| Non-stream responses in window | 842–879 | 935–975 | 928–954 |
| Non-stream p50 (responded only) | 961–1,087 ms | 822–912 ms | 1,291–1,588 ms |
| Non-stream p99 (responded only) | 24.9–28.2 s | 36.6–45.9 s | 36.6–40.8 s |
| WAL peak | 5–113 MB | 6–146 MB | 6–128 MB |

The non-stream latency rows are conditional on a response, and a fifth or more of requests time out in every arm, so these percentiles are censored (survivorship bias). We report them as observations, and we do not compare latency between arms. The WAL peak varies widely within each arm (a single cell can sit at 5 MB while another reaches over 100 MB), and we have no explanation. The gateway's accounting check passed in all nine cells: 0 rows missing, 0 empty stream token or TTFT fields.

**Initial 503 anomaly (subsequently explained).** HTTP 503 per repetition was 437 / 331 / 242 (baseline), 38 / 40 / 40 (A) and 683 / 232 / 481 (master). The diagnostic and raised-limit comparison below supersede the initial interpretation of these counts.

**Contention note.** Light processes outside the benchmark slot (a layout-check script using about 30–50% of one CPU, and a wheel-check script) appeared at cell boundaries of the `master` cells. No heavy process or test run was seen at cell starts. The cells were kept and flagged.

What this is not:

- **It is an overload result.** At 5× the production-shaped rate the single process is past its capacity: peak in-flight about 1,000 and a quarter of requests time out in both variants. It does not describe the production rate. At the production-shaped rate we only have a one-repetition gate run, which checks correctness (below), not a performance claim.
- **The candidate is not an isolated group-commit change.** The audit found four things that differ at once, and no arm separates them:
    1. commit grouping (the intended effect, 15,051 to 2,750 commits in one repetition);
    2. write-behind acknowledgement, so the request path stops waiting for the write lock behind large dump writes (a durability trade, not a batching effect);
    3. a different profile write-back path: the baseline runs one SQLite `json_set` update per write-back, and the candidate's flush runs a Python read-merge-write per row, with higher in-thread time per statement; this is the JSON1 difference, and it needs its own arm;
    4. a forced flush before each error dump, which costs about 3% of the commit saving at the production-shaped rate.
- **It has a durability cost.** Process crash loses the rows queued in the last window (up to the flush window and the queue limit). A `kill -9` test lost 0 to 2 acknowledged rows per repetition, 0/0/0 at 44 requests/s with a 5 ms window, 0/1/2 at 440 requests/s, 0/0/1 with a 20 ms window. The baseline loses none under a process crash. A durable alternative (each `add()` waits for the batch it joined) is a design only, not built, and its benefit would shrink to what concurrency alone groups.
- **Correctness found by testing.** Rows still in the queue broke the foreign key from error dumps to the request log: before the fix, 5 to 7 of 32 dumps in a gate cell were lost. The fix is a flush before each dump insert, with a regression test that fails without it. After the fix, three gate cells at the production-shaped rate showed 32 of 32 dumps, 0 missing rows and 0 empty token or TTFT fields.
- **It overlaps with a change that has already merged** (see below).

#### Follow-up: diagnose the resource limit before attributing success to SQLite

A diagnostic cell on master at `7a50398e` traced 290 HTTP 502 rows to local `EMFILE` (too many open files); 614 HTTP 503 rows came from the resulting lane cooldown, and 24 were injected upstream errors. Both the gateway and load generator had a soft descriptor limit of 1,024. Repeated local socket errors were treated as provider capacity refusals, triggering a 60-second cooldown. Database queue wait p99 was about 1 ms; the initial response-count gap was not evidence of direct database saturation.

The corrected comparison raised both limits to 65,536 and interleaved three repetitions per arm on one host. Master is the earlier #2171 tree, not the final #2174 tree. Each repetition scheduled 5,160 measured-window requests; all six cells passed row and error-dump accounting (112/112). Medians:

| Metric | Master | Write-behind prototype |
|---|---:|---:|
| HTTP 200 / measured-window scheduled | 98.4% | 98.4% |
| Timeouts (whole run) | 0 | 0 |
| Commits/request | 2.8 | 0.4 |
| Maximum commit stall | 3,103 ms | 465 ms |
| Peak in-flight | 3,062 | 2,701 |
| Event-loop lag p99 | 136 ms | 158 ms |
| First upstream chunk p50 (responded) | 45.1 s | 10.8 s |
| Non-stream p50 / p95 (responded) | 48.2 / 57.3 s | 12.6 / 62.3 s |
| All-request p50 / p95 / p99 (responded) | 51.0 / 67.9 / 73.0 s | 39.6 / 57.6 / 67.4 s |

The corrected experiment shows lower commit traffic and some median-latency gains, but no success or throughput gain, worse non-stream p95, and a durability trade. It is an extreme overload test (roughly 3,000 in flight versus about 96 at the production peak). It does not establish an incremental gain over the final stream write path. Evidence commits: `9a2131ba` (diagnosis), `0e31763c` (raised-limit pair). The production descriptor limit was not verified by this experiment; local socket resource errors should not disable upstream lanes.

**Decision:** no group-commit PR for the next release on this evidence. Keep the prototype and measurements for future investigation; do not introduce write-behind acknowledgement or a database migration.

### What merged in Phase 2 so far: stream write-back in one statement

[PR #2171](https://github.com/Oaklight/llm-rosetta/pull/2171) (merged to `master`, merge commit `7a50398e`) writes a stream's final state, which used to be three separate update-and-commit units (stream profile, first-chunk time, token usage), in one statement and one commit. The three final-state commits become one (five to three total, including the existing header-timing hook), and a hard kill can no longer leave a row with only some of the three. Failure changes on purpose: the three parts now succeed or fail together; a failing log still ends the stream normally. The write is otherwise unchanged (same `json_set` path, same Python fallback). The review also corrected a case where output-only usage used to leave empty token columns. **It has no matched A/B of its own.** The PR's tests (22 new ones) pin row-level facts. The `master` arm in candidate A's table is the only measurement of a tree that contains it: it ran afterwards, not interleaved, and includes other merged changes, so we make no performance claim for #2171 itself.

Two more PRs merged after it: [PR #2172](https://github.com/Oaklight/llm-rosetta/pull/2172) (merged, merge commit `01039d64`, "spell the request-log columns once") and [PR #2173](https://github.com/Oaklight/llm-rosetta/pull/2173) (merged, merge commit `a2ae819c`, "the weekly cleanup no longer vacuums the request-log writer"). Neither has been benchmarked here, and we draw no performance conclusion from them.

[#2174](https://github.com/Oaklight/llm-rosetta/pull/2174) (merged `b244498b`) folds `profile.ttfb_ms` into the stream final write. The response-started hook captures time from the original request start to response headers; the completion hook retries persistence if the stream final write failed. Non-stream retains its separate UPDATE, because the row is inserted before headers and moving the timing into the INSERT would omit logging overhead. Real-socket regression tests verified two commits for each path (stream: INSERT + final UPDATE; non-stream: INSERT + timing UPDATE), consistent `ttfb_ms`, `stream_ttfb_ms`, `ttft_ms` and `stream_duration_ms`, and retry behavior. The latter two first-chunk fields are not a measurement of the first client-visible token; the dashboard tok/s formula was not changed. No matched throughput benchmark of #2174 has been run; this is a verified reduction in write operations.

The adjacent [#2170](https://github.com/Oaklight/llm-rosetta/pull/2170) (`412cfed9`) adds bounded local lane admission, typed abandonment and separate request/upstream-attempt accounting; local capacity metrics are in memory rather than extra SQLite writes. Read-side EOF is opt-in, not proof of disconnect by default. #2174 was rebased on #2170 and remote regression checks showed only known baseline failures; its final CI had 20 successful checks and 3 skipped. These changes do not establish that the descriptor-limit cascade is fixed. A nullable outcome column, index redundancy measurements and backup rotation remain separate follow-ups.

Two things from the harness work are worth sharing because they will catch other people too:

- The default `success_max` is 50,000, so a benchmark that does not set the retention config like production silently measures a different prune regime: with a large template database, the default prunes on every insert.
- The gateway reorders JSON keys in request bodies. A custom marker used to match requests to responses has to be searched for at the tail.

One open question: in an early smoke run, many streamed rows had empty total-token and TTFT fields. In that run the mock upstream was not receiving the per-request spec, because the gateway drops the top-level `user` field, so it used its default reply. After the spec moved into message content, three validation cells showed no empty tokens or TTFT, and an accounting gate (rows against responses, usage write-backs, dumps against injected errors) now checks this on every cell. We have not shown why the broken-spec run left the write-backs empty, so we state no cause. Status: mechanism unconfirmed.

Host policy note: all numbers are compared only within one host. We ran on hosts with different Python and SQLite versions (3.10 / 3.37 and 3.12 / 3.45) and never mix their numbers.

## Limitations of this work

- Medians of 3, spread unpublished. Cold-start: 1 run.
- One primary host, shared with other users' jobs, though CPU sets were pinned.
- Mock upstream with fixed latency. Real providers add variance and slow tails.
- Closed-loop load for Phase 1. Phase 2's open-loop harness addresses this.
- The CPU-bound explanation for the ~250 requests/s ceiling is an inference.
- The Phase 1 numbers describe a single gateway process. They are not a statement about multi-instance deployments.

Limitations specific to Phase 2:

- No matched end-to-end comparison of the final merged write path at the production-shaped rate was run. Candidate A comparisons ran at 5×; the initial run was descriptor-limited and the corrected run remained extreme overload.
- That comparison has 3 repetitions per arm. The `master` arm ran afterwards, not interleaved, and its tree contains other merged changes. We make no significance claim and no isolated performance claim for #2171–#2174.
- The harness mixes two cohorts (status counts from the measured window, timeouts from the whole run including warm-up). No percentage in this post is an exact per-request success probability. Latency percentiles over responded requests are censored and are not compared.
- The candidate A result is confounded (write-behind acknowledgement, a different profile write-back path, commit grouping and a flush barrier are not separated) and has a durability cost.
- The initial 503/502 anomaly was diagnosed; the WAL peaks that vary widely within an arm and the 1–2 s writer stalls in D's micro-benchmark remain unexplained.
- D and E results come from a micro-benchmark and a closed-loop non-stream run, and are not production-mix evidence.
- Hosts differ in Python and SQLite versions; numbers are compared only within one host.

## Reproducing

```bash
# trees: ROOT/base (git archive of the baseline), ROOT/opt (candidate), ROOT/benchmarks/gateway_db
python make_synthetic_db.py ROOT/synth2 --gib 1.0 --link-dumps
VARIANTS=base,opt OUT_NAME=open.jsonl python suite.py ROOT open3 3
VARIANTS=base,opt OUT_NAME=prod.jsonl python suite.py ROOT prod 3 --template-db ROOT/synth2
python analyze.py results/<file>.jsonl
```

Everything is synthetic. See `benchmarks/gateway_db/README.md` for the method and the full tables.

## Update log

| Date | Change |
|---|---|
| 2026-12-23 | Final update: #2170 and #2174 merged; stream final write now includes header timing; raised-limit pair resolves earlier 503/502 anomaly, no group-commit PR recommended; documentation published |
| 2026-12-23 | Release wrap-up: #2173 merged (`a2ae819c`); candidate A (group commit) deferred to the next release; limitations finalised; drafts committed locally, unpublished |
| 2026-12-23 | #2171 merged (stream write-back in one statement; not yet benchmarked). A measured at 5× rate in 3 matched repetitions, confounded, no PR. Merged #2171 `master` measured as a third arm (3 repetitions at 5× rate, not interleaved, evidence commit `6f43affd`); 503 counts unexplained, diagnostic pending; #2172 merged, #2173 open; HTTP 200 and timeout cohorts stated explicitly |
| 2026-12-23 | C closed as a measured negative result (no latency gain, WAL 4–27× larger); only A still has no matched result |
| 2026-12-23 | B closed as a measured negative result (no end-to-end effect; rollup helps only rarely-run queries); A and C still have no matched results |
| 2026-12-23 | D and E results recorded as measured negative results (micro-benchmark and closed-loop, not production-mix); A, B and C still have no matched results |
| 2026-12-23 | D and E abandoned by decision after negative results; A, B and C proceed to independent PRs once verified; D and E evidence handed off |
| 2026-12-23 | Harness landed on the integration branch (smoke only; baseline run pending); empty-token question recorded as unconfirmed; no Phase 2 verdicts yet |
| 2026-12-23 | First draft. Phase 1 merged; Phase 2 candidates A to E have prototypes but no merged work and no completed matched A/B |
