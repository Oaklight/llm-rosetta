# Streaming path and extension listing (#1274 CPU audit, 2026-12-24)

**Synthetic workload** (`stream_shape.py`: role chunk, 1-6 word deltas, one tool call, finish chunk, usage
chunk; mean ~390 chunks like the production mean). lambda10, Python 3.12.14 conda, gateway pinned to 3 cores
(36-38), fake upstream core 39, load generator 40-43, in-process runs core 44. Gateway at master `3423679b`
(0.14.4.dev1), C `json`. Raw files: `raw_stream/`.

Production reference (cloud.usa2, read-only, one 30-40 s window plus the last hour of `request_log`): 0.34 req/s
(max 0.7), 1082 of 1222 requests Messages to Chat Completions streaming, mean 116k input tokens, mean 389 chunks,
`request_conversion_ms` p50 17.2 / p95 118; gateway 0.33 core, GIL busy only ~15% of the window.

## 1. What a chunk costs (end to end, `--gap 0`, 8 req/s, 30 s, small request bodies)

5 repetitions per point, gateway CPU from `/proc`, 0 errors (`raw_stream/e2e_slope.txt`):

| chunks/response | gateway CPU ms/request, median [min-max] |
| --- | --- |
| 40 | 51.5 [51.4-52.0] |
| 400 | 88.8 [87.7-90.0] |

Slope **104 us/chunk**; fixed cost **47 ms/request** (the 132 KB tool table is parsed and re-serialised on every
request). At the production mean of 389 chunks that is ~40 ms/request of streaming; at 0.34 req/s it is ~1.4% of
one core.

## 2. Where the per-chunk cost sits

`py-spy --nonblocking --gil`, 400 requests at 10 req/s (`raw_stream/spy_and_stream_bench.txt`). Stream-related
stacks are 19.4% of the 2056 GIL samples, ~15.5 ms/request:

| Cost centre | share of GIL samples | us/chunk (approx.) | owner |
| --- | --- | --- | --- |
| `StreamProcessor.process_chunk` | 4.6% | 9 | core (gateway code, already trimmed in #1410) |
| `_format_sse_messages` | 1.8% | 3.5 | gateway |
| generator layering (`stream_chunks`, `_forward_stream_chunks`, `_stream_event_generator`) | ~1.4% | ~3 | gateway |
| upstream chunked framing (`_aiter_chunked`, `_aiter_chunked_frames`) | 5.2% | 10 | **vendored** `httpclient` |
| `wait_for` / `Timeout` around each read | 2.1% | 4 | **vendored** `httpclient` |
| `StreamingResponse._write`, `_write_chunk_frame`, `ensure_future` per chunk | 4.5% | 9 | **vendored** `httpserver` |

In-process, no sockets (`bench_stream.py`, 3 runs, core 44): `process_chunk` + SSE format **11.8-12.0 us/chunk**;
with the gateway's three generator layers around it **14.3-15.0 us/chunk**. So the gateway-owned code is ~15 of
~104 us/chunk and the layering is ~3. The remaining ~90 us/chunk is the vendored HTTP client and server (one task
and one `wait_for` per chunk, a drain per write) plus asyncio and the kernel.

**Decision: no streaming optimisation PR.** Flattening the generator layers would save ~3 us/chunk (about 3% of the
per-chunk cost, ~1.2 ms of a 389-chunk response). The large items live in `_vendor/` (zerodep) and are not edited
in place; they belong upstream (a coalesced write when several events arrive in one read; no per-chunk task in the
disconnect check). Rejected ideas: coalescing events in the gateway (would change flush timing and needs the SSE
parser's buffer); batching `_detect_stream_chunk_error` (0.1%).

## 3. Extension listing (admin polling)

`extension_listing()` runs on the event loop. `_record` calls `plan_removal` per extension, which lists the
folder again, so N extensions parsed N*N manifests per call. `bench_extlist.py`, 5 repetitions alternating A/B,
median of 40 calls each, per-process median [min-max] ms (`raw_stream/extlist_ab.txt`):

| extensions | call | master | with manifest cache |
| --- | --- | --- | --- |
| 6 | `installed_extensions` | 3.39 [3.27-3.43] | 0.14 [0.13-0.15] |
| 6 | `extension_listing` | 28.75 [28.49-29.61] | 5.62 [5.50-5.71] |
| 20 | `installed_extensions` | 11.39 [11.29-11.44] | 0.36 [0.36-0.37] |
| 20 | `extension_listing` | 256.47 [253.83-259.37] | 23.74 [23.45-23.99] |

Production profile: `extension_listing` was 6.5% of the GIL samples in a 40 s window (one admin refresh).
