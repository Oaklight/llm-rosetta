# P1 / P2 matched repetitions (#1274 CPU audit)

**Synthetic workload** (`workload.py`, 6 sessions growing from 201 messages, ~0.7 MB bodies, all ASCII), Messages
to Chat Completions, C `json`, `capabilities` config (`config_caps.jsonc`), 5 req/s open loop, 300 requests per run.
lambda10; gateway on cores 4-6, fake upstream core 7, load generator cores 8-11; Python 3.12.

Variants (checkouts, selected with `PYTHONPATH`): **A** master `3423679b`; **B** A + P1 (adopt the routing read's IR);
**C** A + P2 (ASCII-first upstream dump); **D** A + P1 + P2.  5 repetitions each, the order rotated every repetition:

```bash
WT=$HOME/perf-v/B benchmarks/conversion_cpu/matched_ab.sh m4 5 c A=$HOME/perf-v/A B=$HOME/perf-v/B \
  C=$HOME/perf-v/C D=$HOME/perf-v/D -- --rate 5 --duration 60 --sessions 6 --start-k 201
```

Median [min-max] over 5 runs.  Raw per-run summaries: `raw/p1p2_e2e_summaries.json`.

| metric | A master | B +P1 | C +P2 | D +P1+P2 |
|---|---|---|---|---|
| gateway CPU ms/request | 87.8 [87.4-88.1] | 83.5 [82.8-84.9] | 86.4 [85.7-87.5] | 81.3 [79.0-81.6] |
| TTFB p50 ms | 390 [389-393] | 381 [380-382] | 386 [386-387] | 376 [376-377] |
| TTFB p95 ms | 527 [513-540] | 490 [478-492] | 518 [513-536] | 479 [458-482] |
| SSE chunk gap p95 ms | 68.8 [66.9-70.6] | 64.4 [60.5-65.9] | 67.8 [64.4-68.7] | 61.4 [56.4-62.0] |
| `/health` p95 ms | 89.9 [81.9-96.0] | 75.5 [74.6-78.0] | 83.5 [79.1-84.0] | 69.4 [68.4-73.8] |
| throughput req/s | 5.3 | 5.3 | 5.3 | 5.3 |
| gateway RSS MB | 107 [104-110] | 107 [107-108] | 105 [101-106] | 104 [101-110] |

Correctness: the sha1 of the body the fake upstream received, for each of the 300 requests, is identical across all 20
runs (`upstream bodies identical across all runs: True`).  The workload is ASCII only, so the end-to-end run takes the
fast path of P2 every time; the non-ASCII, control-character, literal backslash-u and non-serializable cases are
covered by `tests/gateway/test_transport_json_body.py`.

In-process probes (one core, warm, 784 KB body):

* routing-facts read 3.6-3.9 ms against the pipeline's own read 5.8-6.2 ms; the two IRs compare equal (messages source,
  three targets) when the model is not rewritten;
* `json.dumps` of the converted body: `ensure_ascii=False` 7.3 ms, `ensure_ascii=True` 4.4 ms (the 0.8 MB ASCII body
  has no escape either way); `allow_nan` makes no difference;
* `write_request` substeps (real time, not profiled): `ir_messages_to_p` 3.7 ms, `_apply_tool_config` 1.9 ms,
  `normalize_tool_pairing` 1.2 ms, `strip_internal_metadata` 0.8 ms, the three history passes 0.9 ms together,
  out of 9.1 ms.  No single duplicate pass: see "Rejected".

## Rejected

* **Skipping `strip_internal_metadata` when no carrier was written.** It costs 0.8 ms, and the function documents that
  a caller-supplied key of the same name is removed anywhere (tool schemas, arguments); a skip would change that.
* **A cheaper tool-key path** (`_canonical_json_bytes` 93 calls, ~1.8 ms profiled): the content-addressed key is the
  invariant of #1419 / #1420; a key by object identity does not survive the per-request parse.
* **Caching `arguments_text`** (175 `json.dumps` calls per request, ~1.2 ms profiled): per-message conversion, which is
  slice S3 of #1274 and was measured not to pay on this workload.
* **Reusing the routing read when the upstream model is renamed:** the model enters converter behaviour outside the
  context options the pre-read can see, so it reads again (an alias route pays both reads as before).
