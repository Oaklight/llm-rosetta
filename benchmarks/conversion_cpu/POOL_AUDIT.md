# Conversion worker pool: code audit

Scope: separate the gateway's I/O and control work from CPU conversion with a bounded
local worker pool.  This is **not** Candidate E (`benchmarks/gateway_db/multiproc/REPORT.md`,
whole-gateway replication, abandoned).  One gateway process keeps auth, routing,
admission, SQLite, upstream I/O, response and stream state, and failover.  Line numbers
are for this branch (`proto/conversion-process-pool`, base `b338cd14`).

## 1. Where the request leg runs today

`proxy/prepare.py::prepare_request` is the one place both handlers (`engine.py:1045`
non-stream, `streaming.py:743` stream, plus the MCP "look" at `engine.py:900`) convert a
request.  In order:

| step | where | needs |
| --- | --- | --- |
| model, declared session | `prepare.py` (`extract_model`, `declared_session`) | headers, parsed body |
| `ConversionPipeline(...)` | built per request (~11 us, ~1.1 KB; #1274) | route facts only (strings, bools, `ModelCapabilities`) |
| `read_request(body, on_ir_ready=...)` | `pipeline/chat/pipeline.py:410` | parsed body; **gateway state** via the callback |
| metadata injection | callback: `ProviderMetadataStore.inject_into_request` (`proxy/metadata.py:100`) | the store, keyed `((provider, model), tool_call_id)` |
| `tool_search_bridge.apply_request` | gateway object, mutates the IR | gateway state |
| `_resolve_mcp` (async) | `prepare.py:150`; `resolve_mcp_groups` does network I/O | event loop, fetch policy |
| `write_request(ir, mcp_listings=)` | `pipeline.py:553` | IR, listings |
| `tool_search_bridge.augment_after_write(pipeline)` | gateway object | pipeline internals |
| fidelity check + dump | `_fidelity_check_and_dump` (`prepare.py:375`) | body, target body, persistence |
| `log_original_request`, `selection.with_ir_request(pipeline.ir_request)` | `prepare.py:379`, `:390` | the IR: routing facts read it (`routing/rules.py:292-343`, the token estimate) |

The request leg is pure CPU **except** four things: the metadata store callback, the async
MCP resolution between the two halves, the sync image fetch (`proxy/image_fetch.py:16`,
vendored `httpclient`, blocking; already blocks the loop today), and the tool-search bridge.

## 2. What the response side reads from the request leg

The response and stream legs (`engine.py:1240` `pipeline.convert_response`,
`engine.py:341/380`, `streaming.py:1113` `create_stream_processor`) read the *same pipeline
object*: `_ctx` (options, metadata incl. `_required_headers` and the request tool
vocabulary, warnings, session key), `_ir_request`, `_name_map` (also `tool_name_map` /
`tool_name_collisions` at `engine.py:615`, `:1207`, `streaming.py:1105`), `_mcp_expanded`,
`_profile`.  The pipeline is one-shot by contract (`pipeline.py:410`: a second
`read_request` raises).  So "request-only offload" needs a **continuation**: that state,
moved once per request.  The prototype adds `ConversionPipeline.export_request_state()` /
`adopt_request_state()` (`pipeline.py`, next to `_write_search_hits`).  The gateway builds a
fresh pipeline (cheap, it holds the converters, shims and capability tables by reference),
adopts the state, and the response and stream legs run in the gateway unchanged.  **No IPC
per stream event and no pipeline pickling.**

## 3. What crosses the boundary (request-only offload)

Out (gateway to worker), once per request:

* the pipeline kwargs: strings, bools, ints, `ModelCapabilities` (a dataclass), the reasoning
  override; `mcp_executor` is computed in the gateway (`serves_mcp`);
* the parsed body (pickled by the pool) **or** its JSON bytes (`..._WIRE=json`);
* the session key (str) and the metadata scope `(provider, model)`;
* a snapshot of the metadata store.  The injection callback also scans *every* entry for a
  conflicting Google thought signature, so the snapshot is the whole store.  The prototype
  ships it only when the store holds at most 256 entries and converts inline otherwise.
  That is a **correctness gate, not an optimisation**: a larger store must go through a
  shared or incrementally synced copy before this can ship.

Back (worker to gateway), once per request:

* the target body (a dict, which the transport serialises later);
* the exported state above, **including the full IR** (routing facts and
  `log_original_request` read it).  This makes the return trip roughly one body-size of
  pickle on top of the target body.  A design that returns only the routing facts the stages
  need (token estimate, tool-name set, fingerprints) would shrink it, but then
  `pipeline.ir_request` is no longer the IR the response leg may read; see section 6.

Not picklable or not shareable, so they stay in the gateway: the `ProviderMetadataStore`
(mutated by responses), `FidelityChecker` / persistence (SQLite), `tool_search_bridge`,
`ToolRegistry`/MCP executor state, the HTTP client, the live `GatewayConfig`.  The worker
builds its own converters, shims and capability tables through the same import.  Gap: a shim
that an **extension** installs at runtime is loaded by the gateway at startup
(`shims/` sources); the prototype's worker only sees what import registers, so a request routed
through an extension shim would convert with the wrong shim.  A shippable pool must replay the
gateway's shim-source loading in the worker initializer, or route extension-shim requests inline.

## 4. Offload eligibility in the prototype

Offloaded: a chat request on the plain path (`quiet=False`, no `tool_search_bridge`,
metadata store at most 256 entries).  Inline: the MCP look (`quiet=True`), any request with a
bridge, a larger store, a full queue (`overflow=inline`), a dead worker.  The worker returns
`fallback: "mcp"` when the IR declares MCP tool groups with a source (`_needs_mcp`), because
`_resolve_mcp` is async and needs the loop between `read_request` and `write_request`; the
gateway then converts that request inline from scratch (the worker's time is wasted, which is
fine while such requests are rare, and measured as `fallback_inline`).  Image fetch runs
inside the worker, synchronously (`image_fetch.py:16`): a slow image blocks one worker, not
the loop (an improvement over today), but the SSRF/proxy policy that `fetch_image` reads from
the environment must be the same in the worker.

## 5. Failure, cancellation, backpressure

* **Worker crash.** `BrokenProcessPool` while submitting or awaiting restarts that worker's
  executor and returns `None`; the caller converts inline.  A request in flight when the
  worker dies is retried inline once.
* **Conversion error.** `ConversionError` carries keyword fields and does not survive
  pickling; the worker catches it and returns `{"error": (message, phase)}`, and the gateway
  re-raises, so `RequestRefused` and the error dump are unchanged.
* **Cancellation.** A client disconnect cancels the awaiting task.  A job already running in
  a worker cannot be interrupted (`ProcessPoolExecutor`); its slot stays held until it
  finishes (done callback), so cancelled work still consumes a worker, but it cannot
  accumulate beyond `queue` per worker.  Measured in `POOL_RESULTS.md`.
* **Backpressure.** `queue` jobs per worker (running plus waiting).  Beyond that, `overflow=inline`
  converts on the loop (graceful, but then the loop carries the burst) or `overflow=wait`
  polls for a slot (bounded latency growth, unbounded waiting tasks).  The prototype has no
  admission integration: a shippable design would count the waiting time against the request's
  deadline and shed (429/503) rather than convert inline.

## 6. What a shippable design would still have to solve

1. The metadata store sync (section 3).  Either a worker-visible copy updated by the response
   leg (an IPC per response, or a shared-memory table), or restrict offload to requests whose
   tool-call ids are absent from the store (needs a pre-scan of the body).
2. Extension shims in workers (section 3).
3. `tool_search_bridge` and MCP requests (inline today).
4. The returned IR: size and the unpickle cost on the loop (measured below).
5. Session affinity versus load balance: the #1274 verified-prefix cursor is per process
   memory, so a session must stay on one worker.  Historical cross-session sharing is only
   1.6% (#1274), so a worker-local cache loses nothing material.
6. Operational: a process pool changes memory (a warm worker holds the converter and shim
   tables, plus a validation cursor per session), start-up (spawn plus warm-up per worker),
   shutdown, and `docker` PID semantics (the hotspot monitor must sum the tree).
