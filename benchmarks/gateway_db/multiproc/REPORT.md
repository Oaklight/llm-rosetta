# Candidate E (multi-process gateway, `serve --workers N`): ABANDONED, negative verdict

Evidence only. The production prototype is NOT in the tree; it is kept as `../prototypes/E-multiprocess-workers.patch`
(apply from the repo root onto base 0f7437b1: `git apply benchmarks/gateway_db/prototypes/E-multiprocess-workers.patch`).
Decision (user, final): do not pursue multi-process serving; non-stream performance matters.

## Verdict
NOT merge-worthy, and not needed at the measured production peak. One process is event-loop CPU bound at about
180-225 rps (3-CPU cgroup); production peak is ~44 rps. Adding workers (N=2..4) made the measured case worse
(throughput -10..16%, p99 about 2-3x) because every worker serialises on the one SQLite write lock. Nine invariants of
the current design also break with N processes (below).

## Results manifest (all lambda10, CPUs 42-47: gateway 42-44 in a 3-CPU/4 GiB systemd scope, mock+loadgen 45-47; Python 3.10.12, SQLite 3.37.2)
| file (benchmarks/gateway_db/results/) | content | status |
|---|---|---|
| phase2-e-lambda10-n1-ceiling.jsonl | base code, c64 and c256 closed loop, 1 rep each (177 / 225 rps) | VALID (single rep, pre-fix harness; N=1 only) |
| phase2-e-lambda10-profile-c64.jsonl (the binary .pstats is not archived) | cProfile of the loop thread at c64 (150 rps under profiling), per-thread CPU | VALID for hotspot analysis only (profiling lowers rps) |
| phase2-e-lambda10-c64-closedloop.jsonl | base, w1..w4 x 5 interleaved reps (alternating order), c64 non-stream, 12 s after 3 s warm-up, 0 errors | VALID, the A/B |
| phase2-e-lambda10-prodmix-base-x1-x10.jsonl | prodmix prod profile, base N=1, x1 and x10, 1 rep each, 120 s + 20 s warm-up | VALID probes (x10 is overload: 63% timeouts, gateway ~1 core) |
| build02 smoke | no data (harness readiness bug), nothing kept | FAILED, discarded |
| aborted lambda10 N=2 smoke | unbalanced [7329, 0], discarded | DISCARDED |
Not run (cancelled by the user): prodmix x10 base,w2,w3,w4 x5 matrix and anything after it.

## c64 closed-loop A/B (median [min-max] of 5)
| variant | rps | p50 ms | p99 ms | gw CPU s/12 s | INSERT ms/req | UPDATE ms/req | RSS MB |
|---|---|---|---|---|---|---|---|
| base | 205.5 [195-240] | 272 | 398 [335-1443] | 12.7 | 0.40 | 0.64 | 77 |
| w1 | 229.3 [185-234] | 276 | 392 [330-1441] | 12.8 | 0.40 | 0.63 | 77 |
| w2 | 172.5 [145-189] | 345 | 831 [710-3040] | 16.7 | 2.94 | 2.89 | 106 |
| w3 | 180.4 [160-184] | 321 | 1137 [1078-1417] | 19.3 | 5.44 | 5.71 | 153 |
| w4 | 183.6 [167-191] | 284 | 1257 [999-1832] | 21.1 | 8.19 | 7.84 | 200 |
w1 equals base within noise. Commit time per request stays ~1.2-1.4 ms; the first write of each unit grows with N.
Loadgen used 1.2-1.4 s CPU per 12 s window (not the limit). All workers took traffic (calls per worker e.g. [1903,1733,2039,2835]).

## Single-process finding
At c64 the event-loop thread used 10.75 s of 12 s (~90% of one core); the SQLite worker thread 1.9 s (16%); the rest of the
3 CPUs idle. DB execution is ~3 ms/req, queue wait <2 ms p99. The loop profile is flat (epoll idle 17%, json encode,
fidelity checker, vendored validate, logging); no single cheap hotspot. Production peak 44 rps is ~25% of the ceiling.

## Lock-wait inference, and its limit
"SQL lock wait" is inferred from per-statement timings (`exec_by_kind_s` in the jsonl): INSERT/UPDATE (the first write of a
unit, which takes the WAL write lock; busy_timeout=5000, SQLite sleep-poll handler) grow 20x at N=4 while COMMIT stays flat.
The busy handler itself was not instrumented. The result applies to 3 CPUs, this storage (lambda10 md raid /tmp) and the
base commit count (~2 commits/req); group commit (candidate A) could shift the cost but not the broken invariants.

## SO_REUSEPORT accept-time skew
Balance happens at accept(). A keep-alive client that connects before the last worker listens stays on the early workers:
in an unbalanced N=2 smoke, calls per worker were [7329, 0]. After restarting N workers, long-lived client connections can
skew to the first worker up. The harness therefore waits for N LISTEN sockets before starting load.

## Invariants that break with N processes
`evidence/invariants_xfail.py` (9 xfail(strict) + 2 positive controls; last run remote on build02, 2 passed 9 xfailed, exit 0, x3):
- test_unserialised_concurrent_start_migrates_cleanly (3 of 4 starters die with IntegrityError on schema_version)
- test_persisted_counters_total_every_worker
- test_dashboard_snapshot_totals_every_worker
- test_a_session_created_on_one_worker_is_valid_on_another
- test_logout_all_reaches_every_worker
- test_a_config_reload_reaches_every_worker
- test_a_key_created_on_one_worker_authenticates_on_another
- test_a_key_deleted_on_one_worker_is_refused_on_another (revoked key still valid elsewhere)
- test_an_acp_conversation_is_known_to_every_worker
Controls that hold: startup flock serialises migration; two workers never claim the same job (20 jobs, exactly once).
Audit only (no test): rotating OAuth token refresh per worker (#14), cloudflared tunnel owner (#17); also per-process rate
limits (limit x N), quota probe multiplication, periodic maintenance in every worker.

## Reproduction
Apply the patch, then `multiproc/matrix.sh <root> 5 out.jsonl --conc 64 --spread --duration 12 --warmup 3` (GW_CPUS/AUX_CPUS
env, defaults 42-44 / 45-47; base tree at /tmp/gwbench-phase2/base). Prodmix: `multiproc/gen_prodmix_mp.py <prodmix dir>`
writes run_mp.py/server_mp.py beside the coordinator's harness (adds --workers). Single-host only; never compare across hosts.
