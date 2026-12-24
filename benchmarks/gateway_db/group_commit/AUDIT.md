# Group commit (candidate A): semantics audit

Status words: 已验证 = a test or measurement ran and passed; 未验证 = read from code only.

## 1. What the prototype is: write-behind, not durable group commit

| | Today (baseline) | This prototype (opt-in, off) | Durable group commit (not built) |
|---|---|---|---|
| `add()` returns | after its own COMMIT | after the row is in memory | after the shared batch COMMIT |
| SIGKILL / process crash | no acknowledged row lost | rows queued in the last window are lost (<= `flush_ms`, <= `queue_max` rows) | no acknowledged row lost |
| OS crash / power loss | last commits may be lost (`synchronous=NORMAL` in WAL) | same, plus the queued window | same as today |
| Latency added to the request | 0 (but pays its own commit and write-lock wait) | 0 | up to the batch wait + one commit |
| Insert + stream write-backs | 4-5 commits | write-backs merge into the pending INSERT only while the row is still queued (non-streams, streams shorter than the window); a real stream outlives the 5 ms window, so its insert is flushed first and its write-backs become queued updates. The commit saving at the prod mix is cross-request grouping | >= 2 commits per stream: the insert must be acknowledged before the stream starts, so only cross-request grouping remains |

Measured loss, kill -9 on lambda10 (post-fix flusher, 3 reps each): 5 ms @ 44 rps 0/0/0, 5 ms @ 440 rps 0/1/2, 20 ms @ 44 rps 0/0/1 acknowledged rows missing (已验证, `phase2-a-killtest-run1.jsonl`). The counter-vs-rows drift check on the next start rebuilds the counters from the log (未验证 for this prototype; read from `app/admin_services.py` and `watermarks.py`).

Durable alternative, feasibility (未验证, design only): a leader/follower queue where each `add()` awaits the batch it joined, flushing as soon as the writer is free (no timer, so no added idle latency). Keeps today's acknowledgement under process crash, `synchronous=NORMAL` unchanged. Cost: the benefit shrinks to what concurrency alone groups, and stream write-backs cannot merge into the insert. Worth building only if the x5 evidence shows a clear gain.

## 2. Do other parts depend on pending rows?

| Consumer | Depends on pending rows? | Handling | State |
|---|---|---|---|
| `error_dumps.request_log_id` FK (`foreign_keys=ON`) | yes: the dump insert fails and the dump is lost | flush before `insert_error_dump` (7cf8a05c) | 已验证: the gate cells lost 5-7 of 32 dumps before the fix; regression test fails without the flush |
| Dump link backfill (timestamp match) | yes | flush first | 已验证 by decorator tests only |
| Success-count cache, retention prune, `trim_to_cap`, cleanup_* | the cap check reads counts | cache advances per flush by rows really inserted; deletes flush first | 已验证 (cap test, equality test) |
| `hidden_ranges` / visibility | no: ranges are in timestamp space, a late row inside a hidden range is hidden on arrival, as an in-flight request is today | none needed | 未验证 beyond code reading |
| Counter watermark (`log_counted_through`) | counts physical rows, flushes first (`count_log_entries`) | same ordering as today | 未验证 |
| Dashboards, usage aggregates, monitor series (read connection) | stale by at most the window | accepted | by design |
| `keystore` last-used backfill | startup only | n/a | 未验证 |
| Quota / routing | no read of `request_log` found by grep | none | 未验证 (grep only) |
| Cancellation | a cancelled producer leaves its row queued (baseline can roll a cancelled commit back); a cancelled flush re-queues its batch | tests: cancel mid-flush, close with pending | 已验证 |
| Shutdown | `close()` drains; enqueue after close writes through | `app/tasks.py` calls `persistence.close()` | 已验证 for close; 未验证 for the full app shutdown order |

Does the forced dump flush erode the benefit? Error dumps are about 1.5% of requests, so at 44 rps a forced flush happens about every 1.5 s against about 55 commits/s saved. The fixed-tree cells will give the measured commits per request with the barrier in place; see the results file.

## 3. Cell exclusion criteria (disk contention)

A disk-busy figure alone does not discard a cell. Each cell records `/proc/diskstats` deltas (md126 io_ticks, writes, write ms), IO PSI, loadavg and the other `run.py` processes. A cell is excluded only when contention is measured on its own results and not matched in its pair: its commit_ms p50/p99 or write-lock queue wait is an outlier against the same-variant cells, or IO PSI `some avg10` is high during the window. Otherwise it stays, with a sensitivity table (with and without the flagged cells). Both variants of a pair must run in the same lock regime and host.

## 4. Confounds: the candidate is not an isolated group-commit change (已验证 from build02 x5 rep 1 statement census)

Candidate vs baseline differ in four things at once, so a gain cannot be attributed to commit grouping alone:

1. **Commit grouping** (intended): 15051 -> 2750 commits.
2. **Write-behind acknowledgement**: `add()`/write-backs return at enqueue, so the request path no longer waits for the write lock behind large dump writes. This is a durability trade, not a batching effect.
3. **Profile write-back SQL path**: the baseline runs one SQLite `json_set` UPDATE per write-back (5907 calls, 8.0 s wall). The candidate's flushed-row path is the Python read-merge-write (`_update_profile_nocommit`: 4590 SELECT + 4590 UPDATE, 38 s wall in the worker thread). The queue also does not merge two queued profile updates of one row. In-thread time per statement is higher in the candidate.
4. **Dump flush barrier**: a forced flush before each error dump (about 3% of the commit saving at x1).

A clean attribution would need extra arms (write-behind with batch size 1; the SQL `json_set` path inside the flush). Those arms were not run.
