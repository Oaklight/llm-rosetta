# Conversion CPU: Messages -> Chat Completions (#1274 slice audit)

**All workloads are SYNTHETIC** (`workload.py`, seeded; no capture data was found on lambda10 and
nothing private was read).  Shape: 93 tools (132 KB), two-block `system` (15 KB), a
`<system-reminder>` first message, thinking + text + `tool_use` assistant turns, `tool_result` user
turns, mean message 2.4 KB, `cache_control` moving to the newest user messages each turn, history
re-sent whole.  Bodies: 0.67 MB mean in-process; 6 sessions growing 201 -> ~300 messages end to end.

Hardware: lambda10, 2x Xeon Silver 4214 (48 CPUs), Linux 5.15, Python 3.12.14 (conda venv).
Gateway pinned to 3 cores (`taskset -c 4-6`), fake upstream core 7, load generator cores 8-11,
in-process runs one core each.  Branch = `perf/cpu-conversion-session` (conversion, pipeline and proxy
code identical to v0.14.3: `git diff v0.14.3..b338cd14` touches none of them), so "0.14.3 vs branch" is
a noise check, not a comparison of two designs.

"py json" = `sys.modules["_json"] = None` before import: the standard library's pure-Python scanner
and encoder, which is what the 0.14.3 Nuitka binary runs (no `_json.so` in the onefile dir on
cloud.usa2; fixed in 4ffed465).

## Commands

```bash
# in-process (one core each; `--json py` for pure-Python json; `--tail 2` is the ORACLE below)
taskset -c 20 python benchmarks/conversion_cpu/bench_inprocess.py --sessions 4 --turns 20 --start-k 201 \
    [--interleave] [--no-session] [--json py] [--target messages] [--tail 2] --out out.json
# end to end: real gateway + fake upstream (0.30 s TTFT, 40 SSE chunks 20 ms apart) + open-loop 5 req/s
[SPY=1] [CFG=config_caps.jsonc] benchmarks/conversion_cpu/run_e2e.sh <label> <venv> <c|py> \
    --rate 5 --duration 60 --sessions 6 --start-k 201 [--no-session]
```
`config_caps.jsonc` is the base config with `"capabilities": ["text","tools","vision","reasoning"]`
on the model, which is what turns on the routing-facts read (as a shim's `default_capabilities` does).
Raw summaries: `raw/*.json`; aggregated py-spy (`--nonblocking --gil`, 100 Hz) stacks: `raw/profile_*.txt`.
The gateway runs with `open_on_no_keys` (no key lookup) and no request-log pressure beyond the default.

## 1. In-process (loads + read + write + dumps, CPU ms/request, 670 KB bodies, warm)

| variant | cpu mean | p50 | p95 | loads | read | write | dumps | RSS MB | output sha |
|---|---|---|---|---|---|---|---|---|---|
| branch, C json, sequential, session | 20.5 | 20.2 | 21.9 | 2.9 | 4.3 | 9.3 | 3.9 | 101 | 70eecfc5 |
| v0.14.3, C json, sequential, session | 20.4 | 20.2 | 21.9 | 2.9 | 4.2 | 9.3 | 4.0 | 101 | 70eecfc5 |
| branch, C json, sequential, no session | 20.5 | 20.2 | 21.9 | 3.0 | 4.4 | 9.1 | 3.9 | 101 | 70eecfc5 |
| branch, C json, interleaved, session | 20.5 | 20.1 | 22.1 | 3.0 | 4.4 | 9.3 | 3.9 | 101 | 46241660 |
| branch, C json, interleaved, no session | 21.9 | 21.8 | 23.3 | 3.1 | 5.8 | 9.1 | 3.9 | 101 | 46241660 |
| branch, py json, sequential, session | 88.9 | 87.3 | 100.9 | 33.2 | 4.3 | 21.6 | 29.8 | 116 | 70eecfc5 |
| branch, py json, interleaved, session | 89.1 | 88.8 | 101.0 | 33.3 | 4.4 | 21.5 | 29.9 | 105 | 46241660 |
| control Messages->Messages, C json | 20.3 | 20.0 | 21.5 | 3.2 | 4.2 | 8.7 | 4.2 | 103 | 773d7c9a |
| control Messages->Messages, py json | 86.3 | 84.9 | 97.0 | 32.8 | 4.7 | 17.3 | 31.5 | 118 | 773d7c9a |

* Correctness: output digests are identical across 0.14.3 / branch / C json / py json, session or
  not (same sequence -> same sha).
* Pure-Python json is **4.3x** the CPU of the C json on the same bodies; `loads` and `dumps` are 70%
  of it.  The Messages->Messages control is a full IR round trip, not the gateway's same-format
  pass-through, so it is not a "fast path" comparison.
* S2 (per-session cursor): interleaved with a declared session costs the same as sequential
  (20.5 vs 20.5); interleaved with no session costs +6.6% (`read` 4.4 -> 5.8 ms).

## 2. End to end (5 req/s open loop, 300 requests, 6 sessions, 3 gateway cores)

Upstream service time is fixed by construction (1.157 s mean, p95 1.165 s, from the fake upstream's
own log): TTFB beyond 0.30 s and total beyond 1.16 s is the gateway.  `ping` is a 404 path polled
every 50 ms by an unrelated short request.

| variant | CPU ms/req | cores | RSS MB | TTFB p50/p95/p99 ms | chunk gap p95/p99 ms | ping p50/p95/p99/max ms |
|---|---|---|---|---|---|---|
| branch, C json | 82.8 | 0.44 | 110 | 377 / 465 / 518 | 65 / 83 | 3.2 / 74 / 103 / 134 |
| v0.14.3, C json | 84.4 | 0.45 | 111 | 377 / 475 / 516 | 64 / 84 | 3.1 / 79 / 105 / 144 |
| branch, **py json** | 132.8 | 0.70 | 109 | 562 / 1194 / 1436 | 112 / 170 | 3.2 / 300 / 504 / 1053 |
| v0.14.3, **py json** | 132.5 | 0.70 | 111 | 558 / 1100 / 1390 | 112 / 168 | 3.1 / 295 / 504 / 792 |
| branch, C json, no session id | 85.2 | 0.45 | 107 | 380 / 491 / 522 | 67 / 85 | 3.1 / 78 / 113 / 144 |
| capabilities declared, C json (before fix) | 91.1 | 0.48 | 109 | 405 / 580 / 623 | 69 / 114 | 2.8 / 116 / 200 / 334 |
| capabilities declared, py json (before fix) | 159.9 | 0.84 | 225 | 931 / 10094 / 13059 | 122 / 345 | 3.1 / 534 / 1471 / 7702 |
| capabilities declared, C json, **with 6979ad9d** | 87.5 | 0.46 | 103 | 386 / 521 / 557 | 71 / 90 | 3.0 / 86 / 137 / 264 |
| capabilities declared, py json, **with 6979ad9d** | 135.5 | 0.71 | 117 | 595 / 1040 / 1230 | 115 / 176 | 3.1 / 328 / 556 / 799 |

* Throughput held at 5.24-5.28 req/s in every row (300/300 requests returned 200); the 0.70-core py-json row
  matches the production reading (main thread 0.70 core at ~5 req/s on cloud.usa2), which is the
  calibration for the synthetic shape.
* Gateway-attributable TTFB p95 is about 165 ms with C json and about 900 ms with py json.
* S2 end to end: session vs no session = 82.8 vs 85.2 ms/req (-2.8%); not visible in latency.
* A model with declared capabilities reads the request twice (`_rule_facts` -> source->IR, then the
  pipeline's own read) and serialized the whole IR for a token estimate no rule read.  That dumps was
  +8.3 ms (C) and +27 ms (py json, which tips the gateway into queueing) per request; 6979ad9d removes it.
  The second read (about 4-5 ms) remains.

## 3. Profiles (py-spy `--nonblocking --gil`, GIL-holding samples, `raw/profile_*.txt`)

C json: `loads` of the request 11.9%, `dumps` for the upstream body 16.3% (`httpclient._prepare_body`),
tool-key canonical JSON 4.1%, `read_request` 13.4%, `write_request` 22.8% (inclusive).  py json: `Request.json`
alone is 34.6%.  `records_on_leg.wrapper` (31%) is inclusive time of the conversion it wraps, not
bookkeeping: its own frame is below the noise floor.  `MetricsCollector.snapshot` /
`_RollingWindow.get_series` was 28% of the GIL in a first profile taken with a 20 Hz `/health` poll:
a harness artifact (the loadgen now polls a 404), but note that `/health` costs several ms per call.

## 4. S3 ceiling (oracle, in-process, same core, sequential)

`--tail 2` converts system + tools + the last 2 messages only, i.e. a message cache that hits the whole
prefix at **zero** lookup cost (the real thing must hash or compare the prefix).

| | full | tail 2 | saved |
|---|---|---|---|
| C json: read + write | 13.2 ms | 3.7 ms | 9.5 ms |
| py json: read + write | 24.7 ms | 11.4 ms | 13.3 ms |
| C json: whole request CPU | 19.9 | 5.7 | (loads/dumps shrink only because the oracle body is shorter; a cache cannot do that) |

Applied to the end-to-end cost: at most ~10 ms of 83 ms (12%) with C json, ~10-13 ms of 133 ms (<10%)
with py json, before the cost of verifying the prefix (raw `==` against a stored copy, with
`cache_control` normalised) and of the shared-reference mutation risk.  A content hash per message is
not an option: canonical JSON for one 2.4 KB message costs more than converting it (the existing tool
key already costs 37 us per tool, #1420).

## 5. Verdict per slice

* S1 `declared_session`: wired end to end (header -> `Identity` -> `prepare_request` -> pipeline
  `session_key`); pinned by `tests/gateway/test_session_epoch_wiring.py` (396bb6d8).
* S2 (10d5df83): reached on the Messages->Chat path; interleaved cost 0 with a declared id, +6.6%
  of in-process CPU without one, -2.8% end to end.  Per-session state is ~25 KB (399 messages + 93
  tools), 2048 chain keys -> ~25 MB realistic.
* S3 not implemented: ceiling <= 12% of CPU, and the byte-identical/mutation contract is heavy.  The
  issue's own gate ("if the cursor already recovers the measurable cost, a message cache may not pay for
  its risk") applies; the cursor recovered what it could.
* S4 not implemented: nothing measured needs it; memory is bounded by key count (worst case only
  with 2048 conversations of >= 4096 messages, ~300 MB).  It becomes necessary only if S3 lands.

## Caveats

Synthetic bodies; fake upstream; no auth/key store, no admin or request-log load; 6 sessions rather
than 14; one machine, one run per cell (the C/py json gap and the caps gap are far above the 1-3%
run-to-run spread seen between the identical 0.14.3 and branch rows); the first in-process matrix ran 9 variants in parallel on separate cores (the oracle rows were
re-run serially because 4 parallel runs had doubled the numbers).  Claude CLI child CPU is not modelled (the upstream is a plain HTTP stub).
