# S3 re-evaluation: a verified-prefix conversion cache on long and mixed histories (#1274)

**All workloads are SYNTHETIC** (`workload.py`, seeded, no private data; no capture was available on the
benchmark host).  This replaces the single-workload "12% ceiling" in `RESULTS.md`, which assumed a free
prefix hit on a 400-message history and did not build the cache.  Here the cache is built
(`packages/llm-rosetta/src/llm_rosetta/pipeline/prefix_cache.py`), so hit cost, miss cost, memory and
correctness are measured, not assumed.

Host: lambda10 (2x Xeon Silver 4214), Python 3.12.14, C `json`.  In-process runs: one core each, 4 runs in
parallel on cores 24-27 (different workload classes, never the two modes of one class at once).
End to end: gateway on 3 cores (16-18), fake upstream (19), load generator (20-23); the other cores
were used by other jobs, so absolute numbers carry some neighbour noise; the A/B pairs run back to back.
Every in-process cell is the median [min-max] of **5 fresh-process repetitions, order alternating**
(off,prefix / prefix,off / ...).  The e2e cells are 2 to 3 repetitions.

## What was built

* **Key**: `blake2b-128(pickle.dumps(message, 5))` per message.  4.4x cheaper than `json.dumps` per
  message (2.7 ms against 11.9 ms for 802 messages / 1.87 MB, `keybench`); equal pickles decode to equal
  values, so a hit is never a false hit (a different dict order or a moved `cache_control` is only a miss
  of that message, which for a 1000-message history costs the last ~4 messages).
* **Cursor** per *declared* session id (no derived identity keys state): the key chain, the converted
  Chat messages of the verified prefix, the closed boundaries and, per tool call, the signature of its
  provider-metadata entry.  Longest matching key prefix, snapped to a stored boundary; any mismatch ends it
  (a compaction or an edit of an old message is a full miss for that turn).
* **Closed boundary** = after a user message, before an assistant message, no tool call unanswered, no
  result whose call is outside the segment.  Segments converted separately therefore concatenate to the
  uncached output.  Message 0 carries the system message; later segments run without `system`.
* **Context fingerprint** = digest of everything that is not `messages` (tools, system, model, options) plus
  the caller's pipeline options.  A change drops the cursor (tool rename, tool-set change, config, model).
* **Metadata**: Chat output carries `extra_content.google.thought_signature` from the gateway's
  `ProviderMetadataStore`, so the converted prefix depends on a store the request does not carry.  A
  resolver records each call's entry (its creation time) and a prefix is reused only up to the first call
  whose entry changed, appeared or expired (tests: late arrival, expiry, unchanged).
* **Two-phase seeding** (added after the first measurement showed +29% to +42% when every turn misses): the
  first request is converted whole and leaves a key chain; the next request with the same context and a
  matching chain converts in two segments and stores the converted prefix.  A session that never repeats
  pays only the key chain.
* **S4 (minimal)**: byte budget (default 64 MB of estimated message data, LRU eviction) and an idle TTL
  (30 min).  Eviction falls back to plain conversion.
* Enabled only for histories of at least 128 messages (break-even below).  Chat Completions target only.

Correctness: every cell below was computed on **byte-identical** output (`digest equal` = the sha256 of all
dumped bodies of all repetitions is the same for `off` and `prefix`).  26 unit tests
(`tests/test_prefix_cache.py`) compare against an uncached run for: hit; no session; short history; tool
rename; changed tool_choice / model / system / metadata / temperature; changed pipeline options; moved
`cache_control`; edited old message; compaction; two sessions; one id reused by another conversation; open
tool call is never a boundary; result outside its segment; server-tool blocks; byte budget; idle TTL; late
and expired provider metadata; the returned system message edited by a caller.

## 1. Where the CPU goes (C json, per request, history 1000 messages / 2.1 MB, ms)

`loads` 7.8 (13%), `read_request` 11.9 (22%), `write_request` 23.7 (44%), `dumps` 11.3 (21%).
The conversion that a cache can skip is `read_request` + `write_request` = 66% on a long history (35.8 of
54.2 ms); `loads` and `dumps` stay.  A `cProfile` of the same run shows no single hotspot in conversion:
per-message conversion, `normalize_tool_pairing`, the validation signal chain, `strip_internal_metadata`
and `assign_tool_batch_ids` each take a few percent, all linear in history.

## 2. In-process, final code (two-phase), median [min-max] of 5 alternating repetitions

`conv` = `read_request` + `write_request` (+ keys and splitting in `prefix` mode).  `hit/nohit/cold` are mean
CPU ms of requests that hit, that did not hit (the seed request and any miss), and the first request of a
session.  Rows with `cache = prefix` and `hit < 1` include the seed request, so short runs understate steady
state.

| class | body KB | cache | cpu ms | loads | conv | dumps | hit/nohit/cold cpu | hit | reused | cache MB | RSS MB | digest equal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h160 | 609 | off | 17.9 [17.8-18.0] | 2.5 [2.5-2.5] | 11.9 [11.8-11.9] | 3.5 [3.5-3.6] | - / 17.9 [17.8-18.0] / 48.5 [47.7-49.3] | 0.00 | 0.000 | 0.0 | 92.0 [92.0-92.0] |  |
| h160 | 609 | prefix | 16.4 [16.3-16.8] | 2.7 [2.7-2.8] | 10.1 [10.0-10.4] | 3.6 [3.6-3.7] | 16.3 [16.2-16.6] / 20.4 [20.4-23.7] / 49.9 [49.1-51.3] | 0.97 | 0.945 | 1.0 | 93.0 [93.0-94.0] | yes |
| h160 | | **net** | **-8.3%** | | | | | | | | | |
| h160_allmiss | 608 | off | 18.4 [18.1-18.6] | 2.6 [2.5-2.6] | 12.2 [12.0-12.4] | 3.6 [3.6-3.7] | - / 18.4 [18.1-18.6] / 48.4 [47.7-48.7] | 0.00 | 0.000 | 0.0 | 80.0 [80.0-81.0] |  |
| h160_allmiss | 608 | prefix | 20.3 [20.2-20.4] | 2.6 [2.6-2.6] | 14.1 [14.0-14.2] | 3.6 [3.6-3.6] | - / 20.3 [20.2-20.4] / 49.7 [49.1-50.4] | 0.00 | 0.000 | 0.0 | 81.0 [80.0-81.0] | yes |
| h160_allmiss | | **net** | **+10.6%** | | | | | | | | | |
| long1000_allmiss | 2088 | off | 59.2 [58.6-61.4] | 7.9 [7.8-8.2] | 39.5 [38.9-41.2] | 11.9 [11.8-12.0] | - / 59.2 [58.6-61.4] / 193.2 [191.4-194.6] | 0.00 | 0.000 | 0.0 | 120.0 [120.0-121.0] |  |
| long1000_allmiss | 2088 | prefix | 64.7 [64.0-66.1] | 7.8 [7.8-7.9] | 45.2 [44.4-46.4] | 11.8 [11.7-12.0] | - / 64.7 [64.0-66.1] / 197.0 [194.8-201.8] | 0.00 | 0.000 | 0.0 | 120.0 [120.0-120.0] | yes |
| long1000_allmiss | | **net** | **+9.2%** | | | | | | | | | |
| long1000 | 2078 | off | 58.3 [57.8-59.1] | 7.8 [7.8-7.9] | 38.9 [38.3-39.6] | 11.7 [11.6-11.7] | - / 58.3 [57.8-59.1] / 191.5 [190.8-193.3] | 0.00 | 0.000 | 0.0 | 120.0 [120.0-120.0] |  |
| long1000 | 2078 | prefix | 38.9 [38.2-39.9] | 8.3 [8.3-8.6] | 18.8 [18.3-19.4] | 11.7 [11.7-11.9] | 36.6 [36.0-37.7] / 66.1 [64.3-66.4] / 197.3 [196.1-198.1] | 0.92 | 0.916 | 3.7 | 123.0 [123.0-123.0] | yes |
| long1000 | | **net** | **-33.3%** | | | | | | | | | |
| long1000_real_events | 1646 | off | 46.0 [44.8-46.4] | 6.1 [6.0-6.2] | 30.7 [29.7-31.1] | 9.2 [9.1-9.2] | - / 46.0 [44.8-46.4] / 191.9 [191.6-194.3] | 0.00 | 0.000 | 0.0 | 256.0 [256.0-256.0] |  |
| long1000_real_events | 1646 | prefix | 30.5 [29.9-30.6] | 6.7 [6.6-6.8] | 14.5 [14.1-14.7] | 9.1 [9.1-9.2] | 37.8 [37.1-37.9] / 13.8 [13.5-14.0] / 199.2 [196.9-199.8] | 0.69 | 0.941 | 3.9 | 256.0 [256.0-256.0] | yes |
| long1000_real_events | | **net** | **-33.7%** | | | | | | | | | |
| mixed600_allmiss | 2291 | off | 45.2 [44.8-46.3] | 7.3 [7.2-7.4] | 25.4 [25.1-26.3] | 12.5 [12.3-12.7] | - / 45.2 [44.8-46.3] / 132.3 [128.7-133.2] | 0.00 | 0.000 | 0.0 | 125.0 [124.0-126.0] |  |
| mixed600_allmiss | 2291 | prefix | 50.4 [47.9-50.9] | 7.2 [7.1-7.4] | 30.8 [28.9-31.6] | 12.0 [11.9-12.3] | - / 50.4 [47.9-50.9] / 137.1 [133.9-139.6] | 0.00 | 0.000 | 0.0 | 125.0 [123.0-126.0] | yes |
| mixed600_allmiss | | **net** | **+11.4%** | | | | | | | | | |
| mixed600 | 2281 | off | 44.6 [44.5-44.9] | 7.0 [7.0-7.0] | 25.3 [25.2-25.6] | 12.3 [12.3-12.4] | - / 44.6 [44.5-44.9] / 132.2 [130.5-133.9] | 0.00 | 0.000 | 0.0 | 124.0 [124.0-125.0] |  |
| mixed600 | 2281 | prefix | 36.0 [35.4-36.2] | 7.4 [7.3-7.5] | 16.2 [15.8-16.3] | 12.3 [12.3-12.4] | 34.6 [34.0-34.8] / 52.1 [51.6-53.3] / 137.7 [137.1-142.4] | 0.92 | 0.910 | 3.3 | 128.0 [128.0-128.0] | yes |
| mixed600 | | **net** | **-19.5%** | | | | | | | | | |
| mixed600_real_events | 1752 | off | 36.7 [35.6-37.1] | 5.7 [5.5-5.8] | 21.8 [21.0-22.1] | 9.2 [9.1-9.3] | - / 36.7 [35.6-37.1] / 130.9 [128.0-141.5] | 0.00 | 0.000 | 0.0 | 268.0 [268.0-271.0] |  |
| mixed600_real_events | 1752 | prefix | 28.4 [27.9-28.5] | 6.0 [5.9-6.0] | 13.3 [13.1-13.4] | 9.0 [8.9-9.2] | 34.9 [34.3-35.2] / 13.4 [13.2-13.6] / 135.8 [132.4-136.3] | 0.69 | 0.912 | 3.8 | 272.0 [272.0-274.0] | yes |
| mixed600_real_events | | **net** | **-22.7%** | | | | | | | | | |
| base400_real_events | 522 | off | 15.1 [14.9-15.4] | 2.1 [2.1-2.2] | 9.9 [9.8-10.1] | 3.1 [3.0-3.1] | - / 15.1 [14.9-15.4] / 34.4 [33.8-35.5] | 0.00 | 0.000 | 0.0 | 181.0 [181.0-182.0] |  |
| base400_real_events | 522 | prefix | 14.2 [14.0-14.6] | 2.2 [2.2-2.3] | 8.9 [8.8-9.2] | 3.0 [3.0-3.1] | 16.7 [16.4-17.2] / 12.0 [11.8-12.3] / 34.5 [32.7-34.9] | 0.47 | 0.657 | 1.1 | 181.0 [181.0-181.0] | yes |
| base400_real_events | | **net** | **-5.7%** | | | | | | | | | |
| long3000 | 5905 | off | 172.1 [171.8-174.5] | 21.3 [21.1-22.1] | 119.4 [118.1-121.5] | 31.5 [31.4-31.9] | - / 172.1 [171.8-174.5] / 549.3 [540.5-555.4] | 0.00 | 0.000 | 0.0 | 201.0 [196.0-201.0] |  |
| long3000 | 5905 | prefix | 99.1 [98.5-99.9] | 22.9 [22.7-23.2] | 45.6 [45.1-45.8] | 30.7 [30.5-31.0] | 85.6 [84.7-86.1] / 181.5 [179.8-182.4] / 568.8 [566.7-571.6] | 0.86 | 0.855 | 10.8 | 215.0 [215.0-216.0] | yes |
| long3000 | | **net** | **-42.4%** | | | | | | | | | |
| mixed1200 | 4664 | off | 86.8 [86.0-89.7] | 13.7 [13.6-14.0] | 48.1 [47.4-49.8] | 25.1 [25.1-26.0] | - / 86.8 [86.0-89.7] / 249.4 [249.1-251.5] | 0.00 | 0.000 | 0.0 | 169.0 [169.0-169.0] |  |
| mixed1200 | 4664 | prefix | 65.5 [64.9-66.9] | 14.2 [14.2-14.6] | 26.7 [26.3-27.2] | 24.5 [24.3-25.1] | 60.2 [59.6-61.1] / 97.0 [96.2-101.8] / 256.8 [256.2-257.9] | 0.86 | 0.851 | 7.0 | 169.0 [168.0-169.0] | yes |
| mixed1200 | | **net** | **-24.5%** | | | | | | | | | |
| long2000 | 4002 | off | 113.8 [112.8-116.9] | 14.6 [14.5-14.9] | 77.2 [76.4-79.6] | 22.0 [21.8-22.4] | - / 113.8 [112.8-116.9] / 371.6 [366.3-377.0] | 0.00 | 0.000 | 0.0 | 157.0 [156.0-165.0] |  |
| long2000 | 4002 | prefix | 69.0 [67.8-70.1] | 15.6 [15.3-15.8] | 31.1 [30.3-31.7] | 22.3 [21.6-22.8] | 62.8 [61.0-63.7] / 122.5 [119.3-122.8] / 378.6 [377.3-380.3] | 0.89 | 0.886 | 7.3 | 183.0 [167.0-183.0] | yes |
| long2000 | | **net** | **-39.3%** | | | | | | | | | |

## 3. Break-even history length (first single-phase code; threshold off in `m2`, on in `m3`)

| messages | net CPU, cache on (threshold off) |
| --- | --- |
| 40 | +16.7% |
| 80 | +5.1% |
| 160 | -9.1% |
| 240 | -17.7% |
| 400 | -12.6% |

(`m1`/`m2`.)  Below ~100 messages the key chain and the second pipeline run cost more than the reuse
saves; the shipped threshold is 128 messages and below it the path is a length check (`m3`: h40 -0.8%, h80
-0.4%, within noise; `base400_nosession` -1.6%, noise).

## 4. Worst case and one-off costs (final code, from section 2)

| case | cost |
| --- | --- |
| every turn misses (tool set changes every turn), long history | +9.2% (1000 msg), +11.4% (mixed 600), +10.6% (160 msg) |
| first request of a session (key chain only) | +1.9% to +4.2% |
| seed request (second request, two segments) | +5% (3000 msg) to +17% (mixed 600), once per session and once per compaction |
| the same worst case before two-phase seeding | +29% to +42% (`m4`) |
| provider-metadata resolver on, 1000 messages | -39.4% against -33.3% to -37.3% without: the lookup is below the noise (`m4`) |

The key chain is paid on every request of a session at or above the threshold (about 4.5% of a 2 MB
request: 2.7 ms of 58); that is the whole price of a session that never hits.

## 5. Memory

Cursor size is about one converted history per session (estimated message data: 3.7 MB at 1000 messages,
10.8 MB at 3000; process RSS +3 MB and +14 MB over `off`).  The 64 MB budget holds about six 3000-message
sessions or ~17 sessions of 1000; eviction is LRU and a miss is correct.  The 2.3% compaction rate and the
tool-set change rate in `*_real_events` classes cost nothing measurable beyond the seed request.

## 6. End to end (gateway wiring is EXPERIMENTAL, `LLM_ROSETTA_S3_PREFIX=1`, branch only)

Gateway on 3 cores, fake upstream (0.30 s TTFT, 40 SSE chunks 20 ms apart), 4 sessions of 801 to ~1000
messages (2 to 3 MB), 24 s open loop per cell.  The gateway is one event-loop thread, so "loop cores" near
1.00 means saturated.  `off` saturates at about 9 req/s (served 9.2 while offered 12 to 14, RSS
growing to 2.5 GB from queueing, TTFB p95 over 25 s); `prefix` serves 12.8 to 13.7 req/s at 0.9 loop cores.

**Sweep A — earlier code** (single-phase seeding, no resolver; offered 4–14 req/s, 2–3 reps):

| offered rps | mode | n | served rps | CPU ms/req | loop cores | TTFB p50 ms | TTFB p95 ms | /health p95 ms | SSE gap p99 ms | RSS MB | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | off | 3 | 3.78 [3.78-3.78] | 148 [145-149] | 0.56 [0.55-0.56] | 487 [486-489] | 665 [653-675] | 145 [143-152] | 155 [142-156] | 147 [144-148] | 0 |
| 4 | prefix | 3 | 3.78 [3.78-3.78] | 118 [117-121] | 0.45 [0.44-0.46] | 407 [406-411] | 531 [511-564] | 88 [79-90] | 106 [105-108] | 167 [164-178] | 0 |
| 6 | off | 2 | 5.31 [5.31-5.31] | 128 [128-128] | 0.68 [0.68-0.68] | 557 [552-562] | 966 [885-1047] | 196 [195-198] | 177 [177-178] | 222 [218-225] | 0 |
| 6 | prefix | 3 | 5.35 [5.35-5.36] | 106 [105-106] | 0.57 [0.56-0.57] | 428 [424-428] | 629 [591-670] | 108 [100-110] | 109 [108-113] | 216 [214-225] | 0 |
| 8 | off | 3 | 7.88 [7.83-7.89] | 108 [108-117] | 0.86 [0.85-0.92] | 897 [818-1335] | 3724 [3572-5997] | 407 [360-824] | 217 [205-291] | 397 [346-452] | 0 |
| 8 | prefix | 3 | 7.96 [7.96-7.97] | 90 [90-90] | 0.72 [0.71-0.72] | 485 [477-489] | 2000 [1696-2171] | 151 [136-161] | 110 [109-114] | 274 [260-289] | 0 |
| 10 | off | 3 | 8.65 [8.59-8.88] | 113 [107-115] | 0.97 [0.95-0.99] | 5763 [3213-8513] | 13246 [11119-18155] | 1509 [1364-6633] | 349 [311-414] | 1104 [983-1439] | 0 |
| 10 | prefix | 3 | 9.91 [9.90-9.92] | 80 [78-80] | 0.79 [0.77-0.80] | 517 [486-522] | 1003 [956-1071] | 225 [197-230] | 121 [118-134] | 373 [366-429] | 0 |
| 12 | off | 3 | 9.22 [8.72-9.40] | 108 [106-114] | 1.00 [1.00-1.00] | 17800 [16407-19309] | 25891 [25719-28949] | 21281 [18520-28348] | 789 [464-1128] | 2135 [2089-2159] | 0 |
| 12 | prefix | 3 | 12.76 [12.76-12.80] | 70 [69-72] | 0.90 [0.89-0.92] | 846 [633-894] | 2308 [1638-2482] | 541 [450-566] | 166 [148-173] | 575 [505-604] | 0 |
| 14 | off | 3 | 9.19 [9.00-9.27] | 109 [108-111] | 1.00 [1.00-1.00] | 23073 [22493-23613] | 33006 [32652-33782] | 27662 [26667-28464] | 481 [326-497] | 2527 [2496-2571] | 0 |
| 14 | prefix | 3 | 13.69 [13.64-13.70] | 67 [67-68] | 0.92 [0.92-0.93] | 1053 [1007-1209] | 4416 [4295-4571] | 672 [573-776] | 164 [154-173] | 848 [835-848] | 0 |

**Sweep B — final algorithm** (two-phase seeding + resolver; offered 8/12/16 req/s, 1–2 reps; raw files `raw_s3/e2e_*`):

| offered rps | mode | n | served rps | CPU ms/req | loop cores | TTFB p50 ms | TTFB p95 ms | /health p95 ms | SSE gap p99 ms | RSS MB | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | off | 2 | 7.87 [7.85-7.89] | 108 [107-109] | 0.85 [0.85-0.86] | 816 [760-871] | 3508 [3352-3664] | 376 [323-429] | 207 [201-214] | 354 [341-368] | 0 |
| 8 | prefix | 2 | 7.96 [7.96-7.97] | 90 [90-90] | 0.72 [0.71-0.72] | 473 [470-476] | 1689 [1685-1693] | 143 [139-147] | 109 [107-110] | 298 [284-311] | 0 |
| 12 | off | 2 | 8.77 [7.85-9.69] | 115 [103-127] | 1.00 [1.00-1.00] | 19366 [15315-23417] | 28492 [24200-32784] | 27872 [23814-31929] | 712 [474-950] | 2170 [2126-2213] | 0 |
| 12 | prefix | 2 | 12.84 [12.78-12.90] | 70 [68-72] | 0.90 [0.88-0.92] | 886 [643-1130] | 2090 [1514-2666] | 681 [521-840] | 156 [142-170] | 616 [540-692] | 0 |
| 16 | off | 2 | 8.48 [7.82-9.13] | 118 [109-128] | 1.00 [1.00-1.00] | 33842 [30582-37102] | 41898 [38731-45066] | 40700 [36783-44616] | 32 [32-32] | 3116 [3015-3216] | 0 |
| 16 | prefix | 2 | 13.68 [12.02-15.33] | 74 [65-83] | 1.00 [1.00-1.00] | 15977 [11645-20309] | 23797 [20002-27592] | 22130 [19651-24609] | 759 [731-788] | 2476 [2419-2534] | 0 |

Reading: with the cache off the gateway saturates at about 9 req/s (loop 1.00 core, TTFB p95 above 24 s, RSS 2–3 GB).  With the cache on it serves 12.8 req/s at offered 12 (0.90 loop cores) and 13.7 at offered 16 (saturated, 12.0–15.3 across two reps).  CPU per request drops 103–127 -> 65–83 ms.  Capacity gain is about +45–55%.  The n=1–2 cells at 16 req/s are wide; treat them as direction, not a point estimate.

**Post-refactor check (m7, `raw_s3/m7_final_committed_code.jsonl`)**: after the final complexity-only split of `convert_messages_request`/`closed_ends`/`_approx_size` (behaviour-preserving, the 27 unit tests pass), 3 reps: long1000 -32.3%, mixed600_real_events -20.8%, h160_allmiss +4.3%; digests equal in all cells.

## 7. Decision

| workload class | net CPU/request | at saturation |
| --- | --- | --- |
| history < 128 messages | none (skipped) | none |
| 160-240 messages | -8% to -18% | - |
| 400 messages | -6% to -13% | - |
| 1000 messages, C json | -33% to -37% | capacity +48% to +55% (9 to ~14 req/s) |
| 2000-3000 messages | -39% to -51% | - |
| mixed payloads (images, 50-500 KB tool results, tiny turns, parallel calls) | -20% to -32% | - |
| real event rates (2.3% compaction, 2.3% tool change) | -6% (400), -34% (1000), -23% (mixed) | - |
| a session that never repeats / always misses | +9% to +11% | worse than `off` |
| first request / seed request | +2% to +4% / +5% to +17%, once | - |

The gain is clear above ~160 messages and the loss is bounded (about +10% only for a session whose
context changes on every single turn).  **It should not land wired into the gateway yet.**  Open items,
each with the reason it blocks:

1. **Routing facts read the IR.**  `routing/prefix.py` and `routing/rules.py` read `pipeline.ir_request`,
   which in this wiring holds only the converted tail.  Affinity prefix hashes and `tokens_gte` would be
   wrong.  The routing facts have to come from the source body first (P1 work: remove the routing IR read).
2. **Warnings and fidelity**: the prefix's conversion warnings are not replayed (the prototype runs with
   `log_warnings=False`); a production cursor must store and replay them.  The fidelity check runs on the
   full source and spliced target body and is unaffected, but `log_original_request` sees the tail IR.
3. **Layering**: the gateway may import core only through `llm_rosetta.api`; the experimental wiring imports
   `llm_rosetta.pipeline.prefix_cache` directly, so it fails `test_core_surface_boundary` by design.
4. **Scope of the proof**: Chat Completions target only (a target with a top-level system field is not
   supported); Messages source only; no server-tool blocks, no MCP groups, no tool-search bridge.  The
   cache shares converted message objects: the gateway edits only the first (system) message, which the
   cache copies; a later stage that edited other messages would corrupt the cursor.
5. The resolver reads `ProviderMetadataStore._store` and `_ttl` (private); a production version needs a
   public lookup on the store.
6. Production traffic is not synthetic: real tool results and the real `cache_control` pattern should be
   replayed (the capture sample named in #1274) before any default-on decision.

Recommended order: P1 (routing facts from the source body) -> a gateway PR that wires this module through
`llm_rosetta.api` behind a default-off setting with the warning replay -> measure on production-shaped
traffic -> default on for long histories.

## Reproduce

```bash
# in-process, one repetition pair
taskset -c 24 python benchmarks/conversion_cpu/bench_s3.py --profile long1000 --turns 14 --cache off|prefix
# the matched-repetition matrix (5 reps, alternating) and its summary
python benchmarks/conversion_cpu/run_s3_matrix.py --classes long1000 mixed600 --core 24 --out out.jsonl
python benchmarks/conversion_cpu/summarize_s3.py out.jsonl
# end to end (needs the experimental wiring commit)
benchmarks/conversion_cpu/run_e2e_s3.sh <label> <venv> off|prefix --rate 12 --duration 24 --sessions 4 --start-k 801 --n-messages 1100
python benchmarks/conversion_cpu/summarize_e2e_s3.py 'out/e2e_*_r*_*.e2e.json'
```

Raw data (`raw_s3/`): `m1` first matrix (threshold off, single phase), `m2` break-even sweep and event rates
(threshold off), `m3` threshold 128 (single phase), `m4` worst case and resolver (single phase), `m5`
final two-phase code, `e2e_*` end-to-end summaries.  `m1` to `m4` ran earlier code versions of the same
module and are kept as the history of the measurements quoted in sections 3 and 4; section 2 is `m5`.
Caveat: the in-process matrices `m2` to `m4` and the first e2e sweep were running while the module was
edited on the host (each repetition is a fresh process, and the edits did not change the code path the
class exercised), so only `m5` and the final e2e are guaranteed to be one code version.


## 9. Real workload (aggregates only)

Source: 266 recorded request bodies from the gateway's failed-request dumps (46 sessions, 166.6 MB decoded; the bodies are never stored in the repository, printed or logged; only the aggregates below are).  `replay_dumps.py` replays them in recorded `ts` order through the same in-process path as `bench_inprocess.py`; `loadgen.py --replay` replays the messages -> chat_completions subset through the gateway and the fake upstream.  Not replayed: 24 records whose target is unknown (the request failed before routing) and 69 same-format pairs (the gateway forwards them without conversion).  The 173 replayed bodies include 119 messages -> chat_completions; 1 of them fails in `read_request` (a `ConversionError`) in every variant.

**Shape of the sample (messages -> chat_completions, n=119, 19 sessions, at most 33 bodies per session):** body bytes p25/p50/p75/p95/max = 192 KB / 678 KB / 2.3 MB / 3.6 MB / 5.2 MB; messages p25/p50/p75/p95/max = 19 / 122 / 780 / 1141 / 1631; tools p50 20, p95 155, max 333; blocks: 30 630 tool_use and 30 630 tool_result (result bytes p50 846, p95 9.9 KB, max 463 KB), 6 031 text, 3 728 thinking, 147 images, 1 document.  57 of the 119 have 128 or more messages.

**A shape that the synthetic workload did not have.**  53 of the 58 bodies with 128 or more messages (one of the 58 is the body that fails conversion) carry system-role messages inside `messages` (median 10 per body, up to 45; none leads the list; 13 have one in the last four messages).  The first version of `closed_ends` refused any system role, so S3 declined 43 of the 44 sessioned ones (0 hits in the first real replay).  `closed_ends` now converts a non-leading system message in place (the pipeline rewrites it as a user message, per message, never moves it); a leading system message is still refused because it joins the system instruction.  Two unit tests cover it; every replayed output is byte-identical (below).

### Micro replay (lambda10 core 24, 5 reps, variant order alternating per rep, fresh process each; median [min-max])

`master` = C `_json`; `pyjson` = `_json` hidden (the 0.14.3 production binary); `s3` = prefix cache, sessions in recorded order.  CPU = `loads + read + write + dumps`, `process_time`.

size quartile edges (bytes): [31215, 191666, 1618981]; reps: {'master': 5, 'pyjson': 5, 's3': 5}

| group | n | variant | CPU ms/req mean | p50 | p95 | net vs master (mean) | RSS end MB |
|---|---|---|---|---|---|---|---|
| all | 173 | master | 39.90 [38.71-41.97] | 7.99 [7.68-8.29] | 162.77 [158.80-184.85] |  | 245 [243-245] |
| all | 173 | pyjson | 139.71 [137.37-140.89] | 27.65 [27.51-29.21] | 493.92 [463.83-498.78] | +250.1% | 266 [242-266] |
| all | 173 | s3 | 38.52 [37.66-39.71] | 8.15 [7.73-8.27] | 164.54 [158.62-177.54] | -3.5% | 247 [243-266] |
| size Q1 | 43 | master | 0.86 [0.85-0.93] | 0.63 [0.57-0.67] | 1.65 [1.63-1.87] |  |  |
| size Q1 | 43 | pyjson | 1.50 [1.43-1.55] | 0.81 [0.79-0.85] | 5.38 [4.96-5.56] | +74.5% |  |
| size Q1 | 43 | s3 | 0.84 [0.78-0.86] | 0.63 [0.59-0.69] | 1.67 [1.58-1.98] | -1.7% |  |
| size Q2 | 33 | master | 4.03 [3.88-4.06] | 3.23 [3.11-3.60] | 7.99 [7.68-8.29] |  |  |
| size Q2 | 33 | pyjson | 15.51 [14.93-15.61] | 12.85 [12.10-13.65] | 25.87 [25.12-27.54] | +285.1% |  |
| size Q2 | 33 | s3 | 4.09 [4.00-4.12] | 3.14 [3.06-3.52] | 8.15 [7.73-8.27] | +1.5% |  |
| size Q3 | 53 | master | 35.72 [34.57-39.26] | 19.61 [19.14-20.71] | 122.49 [115.18-124.05] |  |  |
| size Q3 | 53 | pyjson | 110.46 [107.88-114.33] | 62.04 [59.97-66.63] | 318.18 [294.73-333.14] | +209.3% |  |
| size Q3 | 53 | s3 | 36.68 [36.32-37.61] | 21.05 [19.86-21.89] | 123.62 [119.04-127.15] | +2.7% |  |
| size Q4 | 44 | master | 109.13 [106.41-113.78] | 79.18 [76.31-83.76] | 223.34 [214.64-230.22] |  |  |
| size Q4 | 44 | pyjson | 401.23 [397.18-407.82] | 389.91 [366.95-402.46] | 610.37 [604.32-641.59] | +267.7% |  |
| size Q4 | 44 | s3 | 103.69 [100.11-106.97] | 73.24 [68.98-73.76] | 215.65 [210.55-223.24] | -5.0% |  |
| pair chat_completions->google_generate | 2 | master | 0.67 [0.62-0.97] | 0.48 [0.46-0.73] | 0.86 [0.77-1.20] |  |  |
| pair chat_completions->google_generate | 2 | pyjson | 0.68 [0.65-1.08] | 0.53 [0.50-0.84] | 0.84 [0.79-1.33] | +1.9% |  |
| pair chat_completions->google_generate | 2 | s3 | 0.69 [0.61-0.80] | 0.51 [0.45-0.57] | 0.81 [0.77-1.08] | +2.9% |  |
| pair chat_completions->messages | 12 | master | 0.54 [0.52-0.59] | 0.51 [0.46-0.52] | 0.74 [0.68-0.96] |  |  |
| pair chat_completions->messages | 12 | pyjson | 0.67 [0.64-0.69] | 0.61 [0.56-0.63] | 0.92 [0.87-0.94] | +23.5% |  |
| pair chat_completions->messages | 12 | s3 | 0.56 [0.54-0.74] | 0.55 [0.52-0.55] | 0.71 [0.66-0.76] | +3.8% |  |
| pair chat_completions->open_responses | 3 | master | 0.51 [0.46-0.52] | 0.44 [0.41-0.48] | 0.67 [0.63-0.72] |  |  |
| pair chat_completions->open_responses | 3 | pyjson | 0.58 [0.54-0.61] | 0.48 [0.46-0.52] | 0.81 [0.74-0.83] | +13.7% |  |
| pair chat_completions->open_responses | 3 | s3 | 0.51 [0.49-0.56] | 0.46 [0.41-0.53] | 0.69 [0.63-0.76] | +0.6% |  |
| pair google_generate->chat_completions | 12 | master | 1.54 [1.45-1.71] | 1.56 [1.51-1.72] | 2.62 [2.57-3.03] |  |  |
| pair google_generate->chat_completions | 12 | pyjson | 4.58 [4.18-4.78] | 5.70 [5.18-5.84] | 7.61 [7.00-8.00] | +197.4% |  |
| pair google_generate->chat_completions | 12 | s3 | 1.52 [1.48-1.84] | 1.65 [1.56-1.98] | 2.61 [2.52-3.54] | -1.4% |  |
| pair google_generate->messages | 3 | master | 2.19 [2.09-2.33] | 1.58 [1.47-1.67] | 4.31 [4.07-4.60] |  |  |
| pair google_generate->messages | 3 | pyjson | 5.28 [4.98-5.63] | 1.69 [1.60-1.85] | 13.48 [12.58-14.18] | +141.3% |  |
| pair google_generate->messages | 3 | s3 | 2.28 [2.15-2.35] | 1.67 [1.55-1.77] | 4.42 [4.23-4.64] | +4.5% |  |
| pair google_interactions->chat_completions | 1 | master | 0.68 [0.62-1.04] | 0.68 [0.62-1.04] | 0.68 [0.62-1.04] |  |  |
| pair google_interactions->chat_completions | 1 | pyjson | 0.74 [0.70-0.78] | 0.74 [0.70-0.78] | 0.74 [0.70-0.78] | +8.8% |  |
| pair google_interactions->chat_completions | 1 | s3 | 0.67 [0.63-0.72] | 0.67 [0.63-0.72] | 0.67 [0.63-0.72] | -0.7% |  |
| pair messages->chat_completions | 119 | master | 55.64 [54.01-58.68] | 32.13 [31.24-33.24] | 180.11 [174.83-189.23] |  |  |
| pair messages->chat_completions | 119 | pyjson | 195.44 [192.74-197.56] | 133.16 [127.53-137.28] | 526.22 [523.10-534.24] | +251.3% |  |
| pair messages->chat_completions | 119 | s3 | 53.67 [52.34-55.33] | 31.43 [30.98-33.33] | 184.65 [173.43-190.75] | -3.5% |  |
| pair messages->open_responses | 12 | master | 5.13 [4.92-5.13] | 4.71 [4.57-5.02] | 7.99 [7.68-8.29] |  |  |
| pair messages->open_responses | 12 | pyjson | 21.05 [19.71-22.92] | 17.87 [17.07-19.55] | 34.30 [32.19-36.84] | +310.3% |  |
| pair messages->open_responses | 12 | s3 | 5.14 [4.95-5.39] | 4.59 [4.47-5.05] | 8.15 [7.73-9.43] | +0.3% |  |
| pair open_responses->chat_completions | 9 | master | 19.82 [19.65-20.56] | 9.63 [8.99-10.16] | 117.93 [115.18-123.52] |  |  |
| pair open_responses->chat_completions | 9 | pyjson | 61.08 [56.52-62.48] | 44.91 [40.06-45.09] | 318.18 [294.73-333.14] | +208.1% |  |
| pair open_responses->chat_completions | 9 | s3 | 20.72 [19.96-20.82] | 9.65 [9.36-10.53] | 122.65 [119.04-126.27] | +4.5% |  |
| messages->chat_completions, msgs <128 | 62 | master | 13.50 [12.96-14.27] | 4.99 [4.93-5.19] | 50.34 [48.92-52.40] |  |  |
| messages->chat_completions, msgs <128 | 62 | pyjson | 46.16 [44.94-46.54] | 25.48 [23.57-27.23] | 139.02 [132.78-145.59] | +241.9% |  |
| messages->chat_completions, msgs <128 | 62 | s3 | 13.43 [13.11-13.55] | 5.10 [5.03-5.22] | 51.20 [47.02-53.20] | -0.5% |  |
| messages->chat_completions, msgs 128-399 | 15 | master | 63.93 [62.59-72.15] | 59.50 [57.57-61.10] | 109.66 [107.06-122.49] |  |  |
| messages->chat_completions, msgs 128-399 | 15 | pyjson | 212.79 [204.19-217.31] | 177.10 [167.88-181.03] | 354.26 [332.67-367.49] | +232.8% |  |
| messages->chat_completions, msgs 128-399 | 15 | s3 | 68.02 [67.35-69.43] | 64.13 [60.52-66.36] | 117.55 [112.04-118.76] | +6.4% |  |
| messages->chat_completions, msgs >=400 | 42 | master | 114.28 [111.05-119.42] | 79.47 [76.32-85.45] | 223.34 [214.64-230.22] |  |  |
| messages->chat_completions, msgs >=400 | 42 | pyjson | 409.99 [406.13-415.61] | 386.49 [365.74-401.22] | 610.37 [604.32-641.59] | +258.8% |  |
| messages->chat_completions, msgs >=400 | 42 | s3 | 108.12 [104.66-112.15] | 74.95 [72.92-79.33] | 215.65 [210.55-223.24] | -5.4% |  |

Output equivalence (per request digest vs master rep0):
  master: differing cells 0 of 865; by pair {}
  pyjson: differing cells 0 of 865; by pair {}
  s3: differing cells 0 of 865; by pair {}
  conversion errors under master: {'ConversionError': 1} (n=1)

S3 stats (rep0):
  eligible messages->chat 119; with >=128 msgs 57; hits 18
  reused fraction on hits: 0.99 [0.23-1.00]
  cache bytes 8399946 sessions 11 stats {'hit': 18, 'miss': 26, 'skip': 75, 'evict': 0, 'msgs_reused': 15414}
  RSS base/end MB 199/266
  hits: 18 requests, CPU -21.2% vs master
  >=128 msgs without reuse: 39 requests, CPU +0.0% vs master

**Production sanity check.**  `read_request + write_request` for messages -> chat_completions, `master`: p50 18.8 ms, p95 139.9 ms, mean 33.8 ms (median of 5 reps).  The live gateway's `request_conversion_ms` for the same pair: p50 17.2, p95 118, mean 35.  They agree within 10% at p50 and mean and 19% at p95, so the lambda10 numbers are the right size.  `pyjson` gives 32.8 / 183 / 52.7, which does not match, so the production figure belongs to a gateway that runs the C `_json` (the 0.14.3 pure-Python state would show about +75% at p50).  Not comparable: (1) the sample is failed-request dumps, a selection that favours large and long bodies; (2) production's number is wall time of the conversion step on a loaded host, here it is CPU time of one pinned process; (3) `request_conversion_ms` excludes `json.loads`/`dumps` and the HTTP path, which add 30% (loads 16%, dumps 14%) of the in-process total; (4) no shim capabilities, MCP, tool-search or metadata store (`upstream_model="m"`); (5) sessions in the sample are non-consecutive turns, so reuse is lower than live traffic's (unknown, see below).

**Where the CPU goes on real messages -> chat_completions bodies (master, share of total):** loads 16%, `read_request` 42%, `write_request` 19%, dumps 14%.  `read_request` is a larger share than in the synthetic workload (22%), so the routing read that #2198 (P1) removes is worth more here: at most about 42% of the CPU of a request whose routing rules read the IR.  P1 was not run: the in-process path has no routing read, and `perf/routing-ir-reuse` is unmerged (#2198, commit `308e5029`).

### Correctness

Per-request SHA-256 of the encoded target body, 173 requests x 5 reps x 3 variants: 0 differing cells between `master`, `pyjson` and `s3` (865 of 865 equal in each).  The one conversion error is the same class in all variants.

### Gateway replay (messages -> chat_completions, 3 gateway cores, fake upstream, 119 bodies once each in ts order, open loop at the offered rate, 3 reps, order alternating; `off` = master, `prefix` = S3 wiring on `exp/s3-message-cache` plus the system-role fix; the replay forces `stream: true` because the fake upstream always streams)

| offered rps | mode | n | served rps | CPU ms/req | loop cores | TTFB p50 ms | TTFB p95 ms | /health p95 ms | SSE gap p99 ms | RSS MB | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | off | 3 | 2.64 [2.63-2.64] | 129 [113-129] | 0.34 [0.30-0.34] | 413 [388-422] | 912 [765-1102] | 92 [67-102] | - | 192 [179-209] | 3 |
| 3 | prefix | 3 | 2.64 [2.64-2.64] | 129 [121-132] | 0.34 [0.32-0.35] | 412 [389-416] | 926 [855-1606] | 86 [78-89] | - | 192 [181-194] | 3 |
| 6 | off | 3 | 5.11 [5.11-5.12] | 108 [104-110] | 0.56 [0.53-0.56] | 458 [449-463] | 1311 [1267-1337] | 198 [195-198] | - | 220 [215-222] | 3 |
| 6 | prefix | 3 | 5.13 [5.12-5.14] | 106 [100-107] | 0.55 [0.52-0.55] | 441 [441-446] | 1153 [1126-1158] | 190 [170-191] | - | 209 [208-225] | 3 |
| 9 | off | 3 | 7.47 [7.45-7.47] | 95 [91-96] | 0.71 [0.68-0.72] | 646 [638-647] | 1638 [1516-1792] | 294 [216-313] | - | 299 [243-310] | 3 |
| 9 | prefix | 3 | 7.46 [7.46-7.47] | 92 [90-94] | 0.69 [0.68-0.71] | 641 [577-678] | 1518 [1371-1873] | 216 [201-276] | - | 252 [228-297] | 3 |
| 12 | off | 3 | 9.56 [9.55-9.58] | 86 [84-87] | 0.83 [0.81-0.84] | 1085 [1075-1399] | 3131 [2121-3600] | 794 [449-1138] | - | 397 [351-416] | 3 |
| 12 | prefix | 3 | 9.68 [9.51-9.70] | 80 [77-84] | 0.78 [0.76-0.81] | 1116 [1006-1172] | 2162 [2040-2943] | 659 [609-736] | - | 356 [349-369] | 3 |
| 16 | off | 3 | 11.98 [11.92-12.11] | 76 [74-77] | 0.92 [0.91-0.92] | 3610 [2933-3781] | 5788 [5420-6583] | 2010 [1341-2446] | - | 598 [588-606] | 3 |
| 16 | prefix | 3 | 12.16 [12.05-12.27] | 73 [72-73] | 0.89 [0.89-0.90] | 2705 [2305-2722] | 5383 [5129-5628] | 1121 [810-1253] | - | 574 [523-580] | 3 |
| 20 | off | 3 | 12.24 [12.01-12.48] | 76 [75-77] | 0.94 [0.94-0.95] | 4952 [4721-5011] | 7342 [7303-7542] | 1383 [1074-1606] | - | 609 [573-626] | 3 |
| 20 | prefix | 3 | 12.57 [12.56-12.95] | 73 [71-74] | 0.93 [0.93-0.93] | 4324 [4256-4757] | 6927 [6902-7256] | 1117 [742-1724] | - | 622 [608-624] | 3 |
status totals {'200': 4248, '400': 36} runs 36

The 3 "errors" per cell are the one body per pass that fails conversion (HTTP 400), identical in both modes.

### What the real data says

| Claim from the synthetic runs | Real data |
|---|---|
| Net CPU -33% at 1000 messages, -8% at 160 | Requests that hit: -21% (conversion half: 34.3 -> 18.7 ms; loads and dumps are 45% of a real request and S3 does not touch them).  Bodies with 400 or more messages: -5.4% over all of them, because only 18 of the 57 long bodies hit in this sample |
| 128-399 messages: gain from -8% | **+6.4%** (15 bodies: almost all are seeds or have no reuse) |
| Worst case +9% to +11% when nothing is reusable | 39 bodies with 128 or more messages and no reuse: +0.0% in total; the cost of the 9 two-segment seed requests is offset by the rest.  Worst stratum +6.4% |
| Overall | -3.5% on all messages -> chat_completions, -3.5% on all 173 bodies; per size stratum Q1 -1.7%, Q2 +1.5%, Q3 +2.7%, Q4 -5.0% (Q2 and Q3 lie inside the rep ranges of master) |
| Saturation +45-55% | Not reproduced: 12.2 -> 12.6 req/s at offered 20 (+3%), CPU per request 0% to -7%, `/health` p95 -17% to -44% at offered 9-20.  The real mix is bound by the event loop at about 0.93 cores, and 52% of its bodies are under 128 messages |

Reuse is the limit, not the algorithm: only 57 of 119 bodies are long enough, 18 hit (reused fraction of a hit: median 0.99, min 0.23), 30 are cold or have a new context and 9 are seeds.  The sample holds the failed turn of each session, so consecutive turns are rare (sessions with at least 2 bodies: 9 of 19).  The sample cannot say how often live traffic would hit.  The number to measure on live traffic is the share of requests with 128 or more messages whose predecessor in the same session shares at least 128 identical leading messages (count only, no content); 28 of the 35 same-session pairs in this sample do.  When reuse is as high as in the synthetic runs the per-hit gain is real (-21% here), but the capacity gain depends on that share and on the share of long requests.

**Decision update.**  The per-hit gain holds up on real bodies (smaller than synthetic because loads and dumps are a larger share), output is byte-identical, and the cost without reuse is bounded (+6% for 128-399 messages, 0% above).  The capacity claim (+45-55%) does not transfer: on this mix it is about +3%.  Do not wire S3 into the gateway on the strength of the synthetic result.  The next steps are the live reuse-share count above, P1 (the real `read_request` share is 42%), and the JSON path (loads and dumps are 30% of a real request and the pure-Python JSON state costs +250%).


## 10. Gateway integration (default off) and validation on the real sample

`server.prefix_cache` (`enabled`, default `false`; `max_bytes`, default 64 MiB; `idle_ttl`, default 1800 s) turns the cache on for Messages -> Chat Completions requests that declare a session id.  The blockers listed in section 8 are resolved as follows.

| Blocker | Resolution |
|---|---|
| Routing facts read the tail-only IR | Rule facts come from the P1 pre-read (#2198).  The stages that fingerprint the IR (`session_header`, `conversation_identity`, `provider_key_affinity`) read `system_instruction` and the first two messages: the cursor keeps that head from the segment that held message 0 and the gateway hands the stages the head plus the tail |
| Warnings of the prefix not replayed | Every segment's losses are stored with the cursor and written again into the request's sink before the tail's own, each logged once; a cut that would split a segment that warned backs off to that segment's start |
| `log_original_request` sees the tail | The summary counts the whole history; with `debug.log_bodies` on, the cache is off so the full IR is logged.  `request_conversion_ms` in the profile is the time of every segment |
| Gateway imports core privately | Only `llm_rosetta.api` (`PrefixCache`, `convert_messages_with_prefix_cache`, `prefix_cache_refusal`), with `test_public_api` updated |
| Private `_store` / `_ttl` | `ProviderMetadataStore.entry_stamps(scope, ids)`: a comparable stamp per call id that changes whenever `inject_into_request` would write something different (a live entry's creation time, or the signatures another route issued for the same call) |
| Scope | `prefix_cache_refusal`: Messages source, Chat target, no `mcp_servers`, no built-in or server tool, shim transforms limited to the ones that act on one message or one field (an unknown one refuses), no URL image or document (the converter downloads it), no tool-search bridge, no declared session -> ordinary path (counted as `refused` / `skip`) |
| Isolation, budget | Cursor key = client key hash + provider + model + the declared session id; the route's conversion options are in the fingerprint; a config reload builds an empty cache; byte budget and idle TTL come from the setting; a failure inside the cache falls back to the full conversion |
| Counters | `/admin/api/metrics` carries `prefix_cache`: `hit`, `miss`, `skip`, `refused`, `error`, `evict`, `msgs_reused`, `bytes`, `sessions`, `max_bytes`, `idle_ttl_s` |

Late (non-leading) system messages and the shim's `hoist_late_system_messages` rewrite are converted in place per message and verified byte for byte.

### Validation through the gateway (real sample; aggregates only; fake upstream; lambda10)

Sequential replay with the setting off and on; the fake upstream keeps the sha1 of every body it receives.

| replay | upstream bodies off / on | equal | differing | prefix cache counters (on): hit / miss / skip / error |
|---|---|---|---|---|
| recorded bodies, messages -> chat_completions, ts order | 118 / 118 | yes | 0 | 18 / 40 / 57 / 1 |
| recorded bodies + one edited variant each (tool renamed, old message edited, cache_control moved, compacted, system changed, option changed) after every long body | 458 / 458 | yes | 0 | 0 / 387 / 74 / 7 (each variant replaces the cursor; correctness run) |
| recorded bodies, then each session's last long body re-sent between its six variants (cursor primed) | 261 / 261 | yes | 0 | 39 / 158 / 61 / 1 |
| last 9 valid prefixes of each long recorded body as consecutive turns (derived), 11 sessions | 396 / 396 | yes | 0 | 362 / 34 / 0 / 0 |

"error" counts conversions that raised `ConversionError` (the one recorded body that cannot be converted, and its variants); they take the ordinary path and fail as they do with the setting off (HTTP 400 in both modes).
Gateway CPU per request, sequential, off -> on: recorded order 72.1 -> 70.9 ms; consecutive turns 105.6 -> 84.4 ms (-20%).

Mutations (`loadgen.py --replay --mutate`): tool renamed, an old message edited, `cache_control` moved to the last block, history compacted, system prompt changed, an option changed.  Every upstream body is byte-identical with the setting off and on (719 mutated and plain bodies over the two mutation runs).  Unit tests (`tests/gateway/test_prefix_conversion.py`) repeat these on synthetic histories and add: model alias, provider-metadata entry changed, late system messages, two sessions, no declared session, server tool, two clients with the same session string (two cursors), warnings replayed once per request, routing stages seeing the head, and the profile.

### Consecutive turns (derived from the real bodies)

The recorded sample keeps one failed turn per session, so reuse between recorded bodies is rare.  To measure the regime a live session is in, each of the 44 long recorded bodies (>= 144 messages, 11 sessions) is also replayed as its last 9 valid prefixes (a user message with every tool call answered), oldest first: the history a client would have sent over the last 9 turns.  The messages are the recorded ones.  In-process, 5 matched reps, master vs S3, per-request digests equal in 1980 of 1980 cells:

size quartile edges (bytes): [2317803, 2705295, 3000751]; reps: {'master': 5, 's3': 5}

| group | n | variant | CPU ms/req mean | p50 | p95 | net vs master (mean) | RSS end MB |
|---|---|---|---|---|---|---|---|
| all | 396 | master | 65.12 [60.23-66.90] | 62.51 [58.17-66.26] | 107.50 [96.43-111.95] |  | 1238 [1238-1238] |
| all | 396 | s3 | 50.11 [49.22-54.02] | 46.37 [45.53-49.86] | 86.43 [83.52-93.70] | -23.1% | 1241 [1241-1241] |
| size Q1 | 99 | master | 36.13 [33.96-36.67] | 27.83 [26.07-28.75] | 58.86 [57.77-66.54] |  |  |
| size Q1 | 99 | s3 | 33.68 [32.55-35.81] | 27.39 [26.95-29.68] | 59.54 [56.59-60.66] | -6.8% |  |
| size Q2 | 99 | master | 64.50 [58.57-66.11] | 60.39 [53.95-61.58] | 72.52 [67.35-92.16] |  |  |
| size Q2 | 99 | s3 | 46.36 [45.17-50.43] | 41.78 [39.94-44.38] | 60.88 [54.20-75.10] | -28.1% |  |
| size Q3 | 92 | master | 70.20 [66.05-73.72] | 69.07 [64.30-71.62] | 79.32 [73.29-87.45] |  |  |
| size Q3 | 92 | s3 | 52.07 [51.21-56.20] | 47.50 [46.43-51.28] | 65.13 [61.79-73.82] | -25.8% |  |
| size Q4 | 106 | master | 88.07 [81.26-91.32] | 78.87 [71.93-83.77] | 120.00 [105.04-138.41] |  |  |
| size Q4 | 106 | s3 | 68.18 [66.83-73.34] | 58.71 [56.70-66.08] | 124.26 [117.08-136.02] | -22.6% |  |
| pair messages->chat_completions | 396 | master | 65.12 [60.23-66.90] | 62.51 [58.17-66.26] | 107.50 [96.43-111.95] |  |  |
| pair messages->chat_completions | 396 | s3 | 50.11 [49.22-54.02] | 46.37 [45.53-49.86] | 86.43 [83.52-93.70] | -23.1% |  |
| messages->chat_completions, msgs 128-399 | 72 | master | 28.96 [28.01-29.70] | 26.89 [25.40-27.49] | 41.48 [35.53-47.75] |  |  |
| messages->chat_completions, msgs 128-399 | 72 | s3 | 28.10 [27.95-31.45] | 27.02 [26.26-29.20] | 40.86 [40.19-57.14] | -3.0% |  |
| messages->chat_completions, msgs >=400 | 324 | master | 73.19 [67.39-75.17] | 65.94 [60.02-68.00] | 109.66 [100.54-116.03] |  |  |
| messages->chat_completions, msgs >=400 | 324 | s3 | 55.03 [53.93-59.25] | 47.50 [46.34-51.10] | 89.66 [87.82-116.99] | -24.8% |  |

Output equivalence (per request digest vs master rep0):
  master: differing cells 0 of 1980; by pair {}
  s3: differing cells 0 of 1980; by pair {}
  conversion errors under master: {} (n=0)

S3 stats (rep0):
  eligible messages->chat 396; with >=128 msgs 396; hits 362
  reused fraction on hits: 0.99 [0.23-1.00]
  cache bytes 18837982 sessions 11 stats {'hit': 362, 'miss': 34, 'skip': 0, 'refused': 0, 'error': 0, 'evict': 0, 'msgs_reused': 302994}
  RSS base/end MB 1228/1241
  hits: 362 requests, CPU -20.2% vs master
  >=128 msgs without reuse: 34 requests, CPU +0.9% vs master

Gateway, same turns, sessions interleaved, open loop, 3 gateway cores (n = 2 per cell: the third repetition was stopped to free the host):

| offered rps | mode | n | served rps | CPU ms/req | loop cores | TTFB p50 ms | TTFB p95 ms | /health p95 ms | SSE gap p99 ms | RSS MB | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 9 | off | 2 | 7.47 [7.33-7.62] | 122 [119-126] | 0.91 [0.91-0.92] | 4403 [4242-4564] | 21222 [20153-22291] | 447 [432-462] | - | 2067 [2059-2075] | 0 |
| 9 | prefix | 2 | 8.05 [8.05-8.06] | 104 [103-104] | 0.83 [0.83-0.84] | 791 [698-884] | 3132 [3023-3240] | 438 [373-504] | - | 630 [625-634] | 0 |
| 12 | off | 2 | 8.13 [8.01-8.25] | 123 [121-125] | 1.00 [1.00-1.00] | 21872 [21719-22026] | 36738 [36103-37373] | 19235 [7672-30798] | - | 3246 [3192-3301] | 0 |
| 12 | prefix | 2 | 9.70 [9.61-9.78] | 99 [99-100] | 0.96 [0.96-0.97] | 4415 [2845-5985] | 18658 [18188-19129] | 1476 [882-2071] | - | 1929 [1901-1957] | 0 |
| 16 | off | 2 | 8.05 [7.75-8.35] | 124 [119-129] | 1.00 [0.99-1.00] | 32303 [30482-34124] | 43944 [42803-45085] | 42204 [39345-45062] | - | 3390 [3348-3432] | 0 |
| 16 | prefix | 2 | 10.71 [10.70-10.71] | 93 [93-93] | 1.00 [1.00-1.00] | 16429 [15057-17801] | 27800 [26410-29191] | 24317 [20405-28229] | - | 3048 [3028-3068] | 0 |
| 20 | off | 2 | 8.21 [7.89-8.53] | 122 [117-126] | 1.00 [0.99-1.00] | 34249 [32759-35739] | 43986 [42498-45475] | 41663 [40382-42944] | - | 3432 [3404-3460] | 0 |
| 20 | prefix | 2 | 10.68 [10.28-11.09] | 93 [89-97] | 0.99 [0.99-1.00] | 23527 [22378-24676] | 32810 [31995-33625] | 31402 [29679-33125] | - | 3093 [3060-3126] | 0 |
status {'200': 3168}
prefix runs (hit,miss,skip,bytes) [(358, 38, 0, 18837982), (359, 37, 0, 18837982), (359, 37, 0, 18837982), (361, 35, 0, 18837982), (362, 34, 0, 18837982), (362, 34, 0, 18837982), (362, 34, 0, 18837982), (362, 34, 0, 18837982)]

On these turns the cache serves 358-362 of 396 requests from the prefix (91%), and the gateway sustains 9.7-10.7 req/s where the setting off saturates at about 8 req/s: +19% at offered 12, +33% at 16, +30% at 20; CPU per request -19% to -25%; at offered 12, TTFB p95 36.7 -> 18.7 s; at offered 9, 21.2 -> 3.1 s (the off run is already queueing: loop 0.91 core, RSS 2 GB against 0.6 GB).  The cache held 18.8 MB for 11 sessions.

### Recorded order (hits are rare), gateway end to end

The 119 recorded messages -> chat_completions bodies once each in ts order, 3 reps: no measurable difference in either direction (CPU per request within the reps' ranges; one prefix cell at offered 16 is slower inside a wide range).

rep 4 master done
| offered rps | mode | n | served rps | CPU ms/req | loop cores | TTFB p50 ms | TTFB p95 ms | /health p95 ms | SSE gap p99 ms | RSS MB | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 9 | off | 3 | 7.44 [7.41-7.44] | 98 [97-99] | 0.73 [0.73-0.74] | 746 [709-748] | 1967 [1952-2386] | 285 [266-340] | - | 306 [279-311] | 3 |
| 9 | prefix | 3 | 7.43 [7.43-7.44] | 98 [93-100] | 0.73 [0.70-0.75] | 912 [694-963] | 1819 [1797-2155] | 393 [311-512] | - | 315 [312-341] | 3 |
| 12 | off | 3 | 9.42 [9.36-9.52] | 89 [88-93] | 0.85 [0.84-0.88] | 1747 [1525-1970] | 4699 [4269-5068] | 1096 [900-1365] | - | 423 [413-469] | 3 |
| 12 | prefix | 3 | 9.59 [9.50-9.62] | 90 [88-96] | 0.87 [0.84-0.93] | 3383 [1468-5157] | 5640 [3309-8497] | 922 [869-1969] | - | 514 [357-603] | 3 |
| 16 | off | 3 | 10.14 [9.83-10.54] | 91 [87-94] | 0.93 [0.92-0.93] | 5623 [5514-5827] | 8868 [7833-9113] | 2030 [1517-4895] | - | 625 [620-628] | 3 |
| 16 | prefix | 3 | 9.09 [8.75-10.84] | 103 [84-107] | 0.94 [0.91-0.94] | 6853 [5202-7903] | 10038 [7788-11018] | 2689 [2161-5330] | - | 612 [611-618] | 3 |
| 20 | off | 3 | 10.46 [9.30-11.06] | 89 [84-100] | 0.94 [0.94-0.94] | 6616 [5973-7589] | 9140 [8413-10205] | 1503 [823-2115] | - | 623 [620-624] | 3 |
| 20 | prefix | 3 | 10.99 [10.36-11.06] | 85 [84-91] | 0.94 [0.94-0.95] | 5948 [5742-6724] | 8473 [8302-9214] | 663 [558-1826] | - | 612 [609-617] | 3 |
status {'200': 1416, '400': 12}
counters sample {'hit': 18, 'miss': 40, 'skip': 57, 'refused': 0, 'error': 1, 'evict': 0, 'msgs_reused': 15414, 'bytes': 9884128, 'sessions': 22, 'max_bytes': 67108864, 'idle_ttl_s': 1800.0}
hits per run [18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 19]

### Expected effect in production (extrapolation, not a measurement)

Live request log (read-only, 19 885 messages -> chat_completions requests, 422 conversations): 97.9% of requests have a same-conversation predecessor; of the consecutive pairs 58.9% are long (previous input >= 60k tokens, a proxy for >= 128 messages) and extend the previous request, 14.7% are long and reset (compaction or new history), 25.7% short and extending, 0.7% short and resetting; the gap between consecutive requests of a conversation has p50 5.5 s and p95 40 s, so a cursor is warm and 1800 s of idle TTL is ample.  Caveats: input tokens only approximate the message count, and the log's conversation id may be a derived one (a derived id can merge projects; the cache never uses one, it needs the declared id).

The measured per-request effect on real consecutive turns is -20.2% per hit and +0.9% per long request without reuse; short histories are untouched.  With a fraction h of the long requests hitting (the first two requests of a conversation cannot; 0.75 is the prior above less that warm-up), the conversion-path CPU of a long request changes by -20.2% x h + 0.9% x (1 - h):

| h | 0.5 | 0.6 | 0.75 | 0.8 |
|---|---|---|---|---|
| long request | -9.7% | -11.8% | -14.9% | -16.0% |
| all requests if long ones carry 90% of the conversion CPU | -8.7% | -10.6% | -13.4% | -14.4% |

Gateway CPU per request also holds the HTTP path, so the end-to-end change is smaller than the in-process one at low h and approaches the consecutive-turn measurement above (-19% to -25% CPU per request, +19% to +33% capacity) when h is high.  Treat the capacity figure as the upper end of the range for a mix with this many long requests; the recorded-order run is the lower end.
