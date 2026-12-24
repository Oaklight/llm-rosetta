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
