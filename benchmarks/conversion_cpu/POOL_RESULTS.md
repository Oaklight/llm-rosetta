# Conversion worker pool prototype: results and recommendation

**Recommendation: reject for now (defer).  Do not ship a request-conversion process pool.**
Re-open only if the thresholds in section 5 are met.  The pure-Python `json` in the 0.14.3 binary
(fixed by #2188) cost far more than this pool could recover, and once it is fixed the loop's remaining
work is not request conversion.

All numbers are from **lambda10**, a **synthetic** workload (`workload.py`, not a capture), one
repetition per configuration, so differences under about 10% are noise.  Python 3.12.14 (conda),
gateway plus workers pinned to 3 cores (`taskset -c 4-6`), fake upstream on 1 core (fixed 1.16 s
service time, 41 SSE chunks), load generator on 4 other cores.  Request bodies are about 0.7-0.9 MB
(Messages with ~93 tools, k = 201..399 messages, six interleaved sessions with a declared
`x-claude-code-session-id`), Messages to Chat Completions, streamed.  Prototype: branch
`proto/conversion-process-pool`; audit in `POOL_AUDIT.md`; raw output in `raw_pool/`.
The metadata store is empty in these runs, so the metadata snapshot gate never trips.

## 1. What one request costs to hand over (`pool_ipc.py`, single core, k = 300, median of 30)

| | C `json` | pure-Python `json` |
| --- | --- | --- |
| inline `read_request` + `write_request` (incl. a 5 ms body deepcopy in the harness) | 19.5 ms | 34.0 ms |
| worker job, same work, no deepcopy | 13.5 ms | 26.5 ms |
| gateway IPC CPU, body as pickle (dumps body + loads target + loads state with IR) | 3.2 ms | 3.3 ms |
| gateway IPC CPU, body as JSON bytes (dumps body + loads target + loads state) | 7.3 ms | 41.8 ms |
| sizes: body JSON / body pickle / target pickle / state pickle (includes the IR) | 877 / 808 / 796 / 814 KB | same |

The return trip carries the target body **and** the IR, about 1.6 MB of pickle per request, because
routing facts and `log_original_request` read the IR.  Pickle is cheaper than JSON in both
configurations and independent of the `json` accelerator.

Sequence test (`pool_seq.py`, 120 requests, six interleaved sessions): the same job costs 13.3 ms
CPU inline and 18.4-18.8 ms in a spawned worker (that figure includes the worker's pickling
threads); the pool round trip is 35 ms wall, so a request waits about 20 ms longer for its
conversion even when nothing is queued.

## 2. End to end at 5 req/s, 60 s, 300 requests each (all 0 errors)

"main" is the gateway process's own CPU per request (all its threads).  "total" adds the workers.
In `thread` mode the worker is a thread of the gateway, so main = total.  "lag" is a 10 ms timer's
lateness inside the gateway's loop; "health" is the latency of an unrelated 404 request pinged every 50 ms.

| run | main ms/req | total ms/req | cores | RSS MB | TTFB p50 / p95 / p99 ms | SSE gap p95 / p99 ms | health p95 / p99 ms | loop lag p95 / p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **C json** inline | 82.7 | 82.7 | 0.44 | 107 | 380 / 465 / 512 | 63.5 / 81.1 | 74 / 115 | 33.5 / 63.7 |
| C thread:1 | 112.6 | 112.6 | 0.59 | 118 | 456 / 705 / 819 | 65.0 / 95.8 | 130 / 236 | 34.8 / 57.4 |
| C process:1, affinity | 80.5 | 122.6 | 0.65 | 206 | 413 / 474 / 1056 | 37.2 / 48.4 | 29.7 / 50.6 | 16.4 / 25.3 |
| C process:2, affinity | 79.7 | 127.4 | 0.67 | 262 | 414 / 503 / 1098 | 36.9 / 48.4 | 31.0 / 54.2 | 15.6 / 25.2 |
| C process:2, no affinity | 81.2 | 131.6 | 0.69 | 254 | 417 / 481 / 889 | 37.1 / 49.3 | 33.9 / 50.0 | 15.3 / 25.7 |
| C process:2, body as JSON bytes | 86.7 | 136.6 | 0.72 | 267 | 426 / 523 / 1050 | 40.0 / 49.1 | 37.0 / 72.3 | 20.1 / 27.4 |
| **pure-Python json** inline (0.14.3 binary today) | 131.4 | 131.4 | 0.69 | 116 | 558 / 1070 / 1279 | 114 / 174 | 294 / 510 | 109 / 170 |
| pure process:1, affinity | 125.4 | 182.4 | 0.96 | 215 | 554 / 937 / 1264 | 65.8 / 102 | 130 / 207 | 52.1 / 82.1 |
| pure process:2, affinity | 128.0 | 189.6 | 1.00 | 264 | 565 / 1016 / 1554 | 66.7 / 105 | 130 / 292 | 54.0 / 88.4 |
| pure process:2, no affinity | 128.1 | 193.7 | 1.02 | 262 | 567 / 949 / 1137 | 70.6 / 106 | 144 / 238 | 57.2 / 86.1 |

Without the #1274 declared session (no `x-claude-code-session-id`, so no per-session cursor and no affinity):
C inline 85.9 ms/req (against 82.7 with it); C process:2 82.2 main / 135.5 total (against 79.7 / 127.4).
The declared-session cursor is worth about 3 ms in the gateway and about 8 ms of total CPU with the pool;
affinity (127.4) against none (131.6) is a 3% difference, inside the noise.

Output is **byte-identical**: the sha1 of every request body the fake upstream received matches the
inline run for `thread:1`, `process:1/2`, no-affinity, JSON-bytes wire and the no-session runs, and the
C and pure-Python inline runs match each other (300 of 300 each).

Where the main-process CPU goes (`th_*` runs, per-thread CPU, a separate pair of runs on other cores): inline
main thread 85.0 of 88.2 ms/req; process:1 main thread 70.6 and 3.2 + 0.9 + 0.6 ms on the pool's pickling threads
(86.4 in all).  The offload removes **about 14 ms from the event-loop thread** and puts 11-12 ms of it back on the
gateway's other threads (they share the GIL with the loop).

## 3. Saturation (C json, 3 cores, 40 s per run, offered rate in req/s)

| offered | inline: rps out / TTFB p95 / main ms/req | process:1 | process:2 |
| --- | --- | --- | --- |
| 10 | 10.8 / 729 ms / 63.7 | 10.8 / 558 / 63.5 | 10.8 / 624 / 63.3 |
| 15 | 15.2 / 801 / 52.6 | 15.2 / 741 / 54.6 | 15.2 / 803 / 54.1 |
| 20 | 19.0 / **19.6 s** / 49.5, RSS 1.6 GB | 18.6 / 20.3 s / 52.2, RSS 1.9 GB | 20.0 / 2.2 s / 46.1, RSS 0.7 GB |
| 25 | 17.5 / 22.4 s | 15.2 / 27.2 s | 17.3 / 28.9 s |

Both saturate around 19-20 req/s: the event-loop thread is at about 95% of one core, with about 50 ms of
it per request that is not request conversion.  `process:2` stretches the knee by about one request per
second at 20 req/s and gives nothing at 25.  `process:1` gives nothing.  The first column also shows
per-request main CPU falling from 83 to 50 ms as the rate rises: about 0.2 core of the 5 req/s cost is fixed
(health pings, timers, periodic work), which is why the 5 req/s rows overstate per-request CPU.

## 4. Cancellation, backpressure, crash (`pool_cancel.py`, `raw_pool/cancel.json`)

* **Cancellation.** 20 requests cancelled 1 ms and 12 ms after submission: all slots were free again after
  10 ms, and no CPU above the 10 ms `/proc` tick was spent on them, because a cancelled job that a worker has not
  started is dropped from the executor queue.  A job a worker is already running cannot be interrupted: the
  next job after the cancellation took 82 ms, against 29 ms on an idle worker.  Wasted work is bounded by one job per worker.
* **Backpressure**, 16 jobs at once against 2 workers with `queue` = 2.  `overflow=inline`: 2 were offloaded and 14
  were handed back to be converted on the loop (the test does not run them, so its loop lag says nothing about the cost
  of that fallback; each is about 13 ms of loop time).  `overflow=wait`: all 16 offloaded, the 14 that waited took
  up to 409 ms, loop lag p99 5.3 ms.  With the default bound of 8 per worker, `overflow_inline` was 0-2 per run at 5 req/s and 0-5 at 10-15 req/s; at 20 req/s the single
  worker overflowed 238 times (the pool was saturated, so the work went back to the loop and `process:1` gained nothing).
* **Worker crash.** `SIGKILL` of the worker with a job in flight: that job returned `None` (the gateway converts it
  inline), the executor was restarted, and the next two jobs ran in the new worker.

## 5. Findings

1. **With the C `json` accelerator the offload does not pay in CPU, and pays only a little in tail latency.**  The
   event-loop thread saves about 14 ms of about 85 per request (16%); total CPU per request rises 45-55%
   (82.7 to 122-137 ms); RSS doubles; a request waits about 20 ms longer for its conversion.  What it buys at
   5 req/s: SSE inter-chunk p99 81 to 48 ms, `/health` p95 74 to 30 ms, loop-lag p95 34 to 16 ms.  Those are real, but small in
   absolute terms, and TTFB p99 got worse (1056 against 512 ms; three slow requests in 300 that were not diagnosed;
   a cold worker is the likely cause and is **unconfirmed**).
2. **The large effect was the `json` accelerator, not the pool.**  C inline against pure-Python inline: 83 against 131 ms/req,
   `/health` p95 74 against 294 ms, TTFB p95 465 against 1070 ms.  The pool on top of pure-Python `json` roughly halves the lag
   and gaps, but the pool on top of C `json` does the same as C `json` alone for CPU and capacity, and the pure-Python case is gone once #2188 ships.
3. **Thread offload is worse than inline** (main 112.6 against 82.7 ms/req, TTFB p95 705 against 465 ms): the GIL turns it into contention.
4. **Request conversion is not what limits the gateway.**  Saturation is at about 19-20 req/s with about 50 ms of
   loop-thread CPU per request, of which conversion is about 14 ms.  The rest (response and SSE handling,
   the upstream body `dumps`, logging, the request log) stays in the gateway under this design, so a pool
   for request conversion cannot lift the ceiling by more than the conversion share (about 25% of loop time at most, and about 5% in the measured knee).
5. **Affinity and the #1274 cursor are almost irrelevant to the pool decision** (3% and 3 ms, inside the noise), consistent with
   the 1.6% cross-session sharing.  The cursor does keep the inline path cheap.
6. **Correctness is achievable** (byte-identical, error and crash paths covered, 10 unit tests), but it needs a continuation
   (`export_request_state` / `adopt_request_state`), a metadata-store sync, shim-source replay in workers, and inline fallback for
   MCP and tool-search requests (`POOL_AUDIT.md` section 6).  That is a new class of state invariants for the gateway,
   which is the objection that ended Candidate E, in a smaller form.

## 6. When it would pay off (thresholds, not measured)

Re-open only if **all** hold: (a) the loop thread's conversion share is above about 40% of its per-request CPU (today 16%; it
would take bodies several times larger or histories of thousands of turns); (b) the loop is above about 70% busy at the
operating point (today about 45% at 5 req/s on production-like shape, 95% only at 19 req/s); (c) the prototype's open items
are closed (metadata sync, extension shims, MCP).  Untested ideas that would cost less first: have the worker return the
upstream body already serialised (saves the later 5 ms `dumps` for 0.9 ms of unpickle, an estimate from `pool_ipc.py`), or stop returning the IR
and return only the routing facts (saves about 1.3 ms per request and a 0.8 MB unpickle).  Neither changes the saturation point by much.

## 7. Limits of this evidence

Synthetic bodies; one repetition; a fake upstream with fixed timing; no Claude CLI children modelled (they take
about 0.33 core on production beside the gateway's 0.73); 3 pinned cores on a 48-core host, so frequency and cache
effects differ from cloud.usa2; Python 3.12 conda (production runs a Nuitka binary; the Makefile records a Nuitka plugin conflict with `multiprocessing`, so
spawning workers from the single-file binary is untested).  The prototype is not wired as a public setting and
is not for merge.
