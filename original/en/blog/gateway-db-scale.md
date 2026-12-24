---
title: "Reducing SQLite contention in LLM-Rosetta Gateway"
---

# Reducing SQLite contention in LLM-Rosetta Gateway

LLM-Rosetta started as a tool for my own research. I wanted to use models from different providers in the same experiments without having to adapt my code to each API. The gateway grew out of that need: it made the conversion library available over HTTP and gave me a convenient place to manage model access.

At that stage, I was more concerned with API interoperability than with serving large numbers of concurrent requests. A local SQLite database was a natural fit for storing request logs and usage statistics. Sending reads and writes through one database worker kept the persistence code straightforward: one connection, one queue, and a single place to manage transactions.

Over time, the gateway became part of my everyday research infrastructure and eventually a production service. Large-scale experiments brought a different workload: many concurrent inference requests, streaming responses, usage accounting, and dashboard queries running alongside one another. A design that had worked well for interactive use was now serializing operations that did not need to wait for each other.

This was particularly interesting because a model gateway spends much of its time waiting for upstream inference. The database was not doing the expensive inference work, yet its local queue could still delay otherwise independent requests. We began by examining that queue, then explored several alternatives to the existing persistence architecture.

The resulting changes improved throughput from 80.5 to 241.5 requests/s at eight concurrent connections in a synthetic benchmark. In a resource-constrained deployment simulation at the same concurrency, p99 latency fell from 1.04 seconds to 82 milliseconds. The experiments also revealed where the optimizations stopped helping, and why several seemingly promising architectural changes were not worth adopting.

## The cost of a shared database worker

The original design sent both reads and writes through one connection and its worker thread. Three operations were particularly expensive: counting the request log on every insert, reading and rewriting JSON stream statistics, and pruning the oldest row whenever the retention limit was reached.

At 256 concurrent connections, requests spent about one second waiting for the database worker alone. Dashboard aggregates and maintenance queries competed with request logging for the same queue.

## Separating reads from writes

SQLite's WAL mode permits readers to run alongside a writer. We introduced a dedicated read-only connection for dashboard and history queries, while keeping writes serialized. A task inside a write transaction continues reading through the writer to preserve read-your-writes semantics.

We also replaced per-insert counts with a cached count, verified against the database before pruning. Retention now removes a small batch rather than one row at a time. At the default cap of 50,000 successful requests, the batch leaves at most 100 fewer rows than the cap.

Stream statistics are merged with a single SQL update using `json_set`, with a Python fallback for unsupported JSON operations. Maintenance locks cover individual batches rather than entire jobs, so a large backfill cannot monopolize the writer.

![paths](../images/perf-paths.svg)

## Measuring the improvement

The benchmark uses a deterministic mock upstream and synthetic databases. Baseline and optimized builds ran on the same Linux host with Python 3.10 and SQLite 3.37.2, interleaved across three repetitions. The table reports medians.

| Concurrent connections | Requests/s, before | Requests/s, after | p99, before | p99, after |
|---:|---:|---:|---:|---:|
| 8 | 80.5 | 241.5 | 179 ms | 66 ms |
| 64 | 232.7 | 258.7 | 455 ms | 286 ms |
| 256 | 229.6 | 252.3 | 2.93 s | 1.33 s |
| 1,024 | 243.4 | 209.5 | 6.87 s | 10.45 s |

At 256 connections, database queue wait fell from 1,006.5 ms to 0.7 ms. Throughput improved much less: the process was approaching another bottleneck.

A second profile constrained the gateway to three CPUs and 4 GiB of memory, with a roughly 1 GiB database and periodic dashboard queries.

| Workload | Requests/s, before | Requests/s, after | p99, before | p99, after |
|---|---:|---:|---:|---:|
| 8 connections | 82.4 | 243.8 | 1.04 s | 82 ms |
| 64 connections | 140.0 | 238.0 | 1.75 s | 433 ms |
| 256 connections | 119.2 | 206.5 | 3.54 s | 3.82 s |
| Streaming, 64 connections | 70.1 | 100.0 | 4.55 s | 817 ms |

These measurements show a substantial improvement at moderate concurrency, but not a universal reduction in latency. At extreme overload, tail latency increased. Removing database contention does not remove the need for bounded admission.

![throughput](../images/perf-throughput.svg)

![latency](../images/perf-latency.svg)

## Consolidating streaming writes

A streaming request accumulates timing, usage and profile information over its lifetime. Persisting these independently creates extra transactions and can leave partially updated records.

Subsequent changes consolidated the final stream state into one update. Both streaming and non-streaming requests now use two commits in the verified request-log path. The timing of response headers remains distinct from the arrival of upstream content. This reduction in database operations is covered by regression tests; it has not been measured in a separate matched throughput benchmark.

## From saturation benchmarks to a real deployment

The first benchmark was designed to keep the gateway busy. That made contention easy to reproduce, but it was not how our gateway was normally used. In an observed deployment, the average arrival rate was below one request per second, with bursts around 40 requests/s. Roughly three quarters of requests were streaming, and error bodies occasionally reached several megabytes.

This changed the question. Instead of trying to raise the maximum throughput of a single process, we wanted to understand what happens when a burst of requests arrives while the gateway is recording errors, serving dashboard queries and maintaining its database.

We built an open-loop workload with a seeded arrival trace, a peak of approximately 44 requests/s and a representative mixture of streaming requests and injected errors. Unlike a closed-loop client, it continues issuing requests when the gateway slows down. This makes it useful for examining the queues that form during a burst.

## Can we make dashboard queries cheaper?

Usage statistics seemed like an obvious candidate for pre-aggregation. A query that groups historical requests by model or API key has to revisit old records, even though most of those records have not changed. Maintaining hourly rollups would replace much of that repeated work with incremental updates.

The read-side experiment confirmed the idea: grouping by key took 72 ms instead of 529 ms, and grouping by model took 54 ms instead of 445 ms. But the end-to-end experiment told a different story. Request p99 remained around 26.1 seconds with or without the rollups.

The important distinction was which queries actually ran frequently. The optimized queries were mostly associated with opening particular admin views or invoking the CLI. The dashboard's three-second polling cycle still included a daily activity query taking roughly 400 ms. Meanwhile, the new triggers ran on the request-log write path, regardless of whether anyone was looking at usage statistics.

We therefore kept the existing schema. Pre-aggregation could become worthwhile if the frequently polled queries are redesigned together; accelerating occasional queries alone did not justify putting additional work on every write.

## Moving checkpoints away from requests

WAL mode lets readers and a writer coexist, but eventually the changes in the WAL have to be transferred back to the database. Large writes and long-lived readers make checkpoint scheduling an attractive place to look for tail-latency improvements.

We compared the existing automatic checkpoint behaviour with disabled auto-checkpointing and a policy that initiated checkpoints at a 16 MB threshold. Under the production-shaped workload, the three variants had essentially the same request latency. Commit latency distributions overlapped as well.

The clearest difference was disk usage: the baseline WAL peaked at 5 MB, the policy-driven variant at 22–31 MB, and the variant without automatic checkpoints at 135 MB. Delaying checkpoints accumulated more work without demonstrating that the request path benefited from the delay.

A separate diagnostic run did observe stalls coinciding with truncating checkpoints and a reader holding the WAL open. That observation is worth investigating if it recurs in production, but it did not reproduce as a consistent advantage for the new policy in the matched benchmark. We retained the existing checkpoint behaviour.

## Would a second database isolate large error bodies?

Error bodies accounted for about 61% of the observed database's bytes. Separating them from the request log seemed promising: a large diagnostic payload would no longer share the same WAL and checkpoint path as small, frequent log entries.

The experiment exposed a difference between storage volume and write frequency. Error bodies were large but arrived at only about 0.3 per minute in the observed deployment. In a matched persistence microbenchmark, splitting the files reduced log-insert p99 from 25.6 to 22.0 ms, but increased the maximum from 54.7 to 72.5 ms. Reader p99 also increased. Both variants kept their WAL near 4 MB, and occasional one-to-two-second stalls occurred in both.

A second database would also require coordinated backups and cross-file orphan collection for content-addressed bodies. Given the inconsistent latency results, there was little reason to take on those changes. The large share of stored bytes had made this look like a more important write-path problem than it turned out to be.

## Scaling out the gateway process

After removing most database queueing, the gateway still appeared to approach a single-process CPU ceiling. Running several workers was a natural experiment, particularly on a machine with three available CPUs.

With 64 non-streaming connections, the baseline handled 205 requests/s at a p99 of 398 ms. Two workers handled 173 requests/s at 831 ms; four handled 184 requests/s at 1,257 ms. More processes did not create more SQLite write capacity. Statement timings suggested increased contention on the shared writer lock, although the experiment did not isolate the full cause.

There was a second architectural cost. Rate limits, session state, credential caches and quota decisions had been designed around a single gateway process. Simply replicating the process would change their semantics. Connection-level load balancing also left persistent clients concentrated on early-starting workers in one test.

This does not mean a multi-process gateway cannot work. It means that scaling this particular architecture requires explicit ownership of shared state and a different approach to persistence, rather than just adding a worker flag. The experiment used closed-loop non-streaming traffic; we did not establish the outcome for a production-shaped multi-worker workload.

![workers](../images/perf-workers.svg)

## Batching writes: the acknowledgement problem

The remaining idea was to reduce the frequency of commits. An initial write-behind prototype put request-log records into a memory queue and flushed them together. Its first overload experiment appeared to improve the success rate, but the baseline was exhausting its file descriptors. After raising the descriptor limit and repeating the comparison, both variants achieved a 98.4% HTTP 200 share.

More importantly, returning from a logging operation before its record reaches SQLite changes the meaning of success. A process crash can lose acknowledged records. That was an undesirable trade for a gateway whose logs are used for accounting and diagnostics.

The useful part of the experiment was the reduction in commit traffic. We wanted to preserve that property without introducing an asynchronous acknowledgement window.

## Grouping commits without weakening acknowledgement

The write-behind experiment motivated a different design: concurrent writers share a commit, but each caller waits until its write is committed. Individual failed units roll back through savepoints. A lone writer commits immediately, without waiting for a batching timer.

This durable group-commit implementation shipped in v0.14.3. In a matched open-loop benchmark with three repetitions per load level, commits per request changed as follows:

| Load multiplier | Before | Grouped |
|---|---:|---:|
| 1× | 2.1 | 1.6 |
| 2× | 2.1 | 1.1 |
| 3× | 2.1 | 0.7 |
| 5× | 2.1 | 0.3 |

At 5× load, the maximum commit stall fell from 2,989 to 411 ms, while throughput remained 36.1 requests/s in both arms. There was no established end-to-end latency gain. At low load, commit frequency was unchanged. Process-kill tests verified acknowledgement durability; power-loss durability remains governed by SQLite's existing settings.

![commits](../images/perf-commits.svg)

## Database choice

SQLite remains a good fit for a single-process, self-hosted gateway. WAL mode and `synchronous=NORMAL` remain unchanged.

## Reproducing the results

The [benchmark suite](https://github.com/Oaklight/llm-rosetta/tree/master/benchmarks/gateway_db) contains the workload generator, synthetic database builder, raw results and detailed methodology. The primary comparison used revisions `9bbfdf29` and `bb572194`.

The reported results are medians of three runs, without published dispersion. The workload is closed-loop and uses a mock upstream; it does not establish real-provider latency or multi-instance capacity. The stream-write consolidation has no isolated matched benchmark; durable group commit has the separate comparison above, measured before final merge.

The main lesson is that the database engine was not the first thing to replace. The larger gains came from removing unnecessary work and allowing independent operations to proceed independently.
