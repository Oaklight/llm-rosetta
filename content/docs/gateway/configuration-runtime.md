---
title: "Runtime"
---


## Request Body Size

The inbound server accepts request bodies up to **50 MB** by default. A
deployment that forwards long tool-heavy conversations, or a document that
travels in a vision request, can raise the cap:

```jsonc
{
  "server": {
    "max_body_size": 100000000
  }
}
```

The value is in **bytes** and is the limit on the whole request body, applied
before parsing: a request above it is answered `413` and is not converted. The
floor is **1 MB** — a smaller value is clamped to it, because no provider
payload is that small and the value can only be a typo. A value that is not a
number is a load error naming the key, not a silent fallback to the default:
a deployment that thinks it raised the cap must not keep the old one.
## Conversion prefix cache { #prefix-cache }

The gateway can reuse the converted prefix of a long Anthropic Messages
conversation. With the cache on, a request that declares a session id and
extends that session's history sends only the new tail through the conversion
pipeline, while the prefix already converted for the same session is reused
after a byte-for-byte check. The setting is **off by default**:

```jsonc
{
  "server": {
    "prefix_cache": {
      "enabled": true,        // default: false
      "max_bytes": 67108864,  // default: 64 MiB of estimated message data
      "idle_ttl": 1800        // default: 1800 seconds
    }
  }
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Turn the conversion prefix cache on. `server.prefix_cache` may also be a bare boolean. |
| `max_bytes` | `67108864` | Byte budget of the store (estimated message data); a cursor larger than the budget is not cached. |
| `idle_ttl` | `1800` | Idle seconds before a cursor is evicted. |

Only Messages-source to Chat Completions-target requests can use it, and they
must declare a session id (the gateway does not derive one from content).
Requests with MCP servers, built-in or server tools, a tool-search bridge, URL
image/document blocks, or shim transforms that do not act on one message or
field take the ordinary full conversion and count as refused or skipped. A
cursor is isolated by client key, provider, model and declared session id; a
context or option change, an edited or compacted history, a changed tool
signature, or a config reload drops it. `debug.log_bodies` turns the cache off
so the full IR is still logged. Eviction and any cache failure fall back to the
ordinary conversion.

When enabled, process-lifetime counters appear under `prefix_cache` in
`GET /admin/api/metrics`: `hit`, `miss`, `skip`, `refused`, `error`, `evict`,
`msgs_reused`, `bytes`, `sessions`, `max_bytes` and `idle_ttl_s`. The replay
harness (`benchmarks/conversion_cpu/replay_dumps.py`) classifies misses with
`warm_up`, `seed`, `context_change`, `compaction`, `tool_change`,
`metadata_change`, `history_rewrite` and `other`. Committed evidence for the
proposal is in `benchmarks/conversion_cpu/S3_RESULTS.md`: synthetic workloads
plus derived consecutive turns from recorded bodies, where one aggregate run
reports 362 hits and 34 misses over 396 derived requests. Those are not live
production traffic, the production cache was off during that evidence, and no
live production hit rate has been measured — treat this as an opt-in
experiment to measure on your own traffic.

## Tool Search { #tool-search }

Clients that speak Open Responses or Anthropic Messages can ask for tool
search: one search tool plus tools marked as deferred, loaded on demand. The
gateway relays the construct to an upstream that supports it natively, and can
run the search itself for an upstream that does not:

```jsonc
{
  "tool_search": {
    "bridge": true,            // Default: false
    "top_k": 10,               // Default: 10
    "min_relative_score": 0.3  // Default: 0.3, between 0 and 1
  }
}
```

With `bridge: false` (the default) nothing changes: a declaration keeps the
drop/report path, and a shim may declare `tools.search_mode: native` to carry
the construct itself. With `bridge: true`, a request that declared tool search
gets one synthetic search tool in place of the deferred ones; the gateway runs
a BM25F search over the request's own tools (plus expanded MCP members and
intrinsic kinds), enables the hits, and answers in the client's dialect. A
shim that declares `native` is never bridged. See
[Tool Search](../guide/tool-search/).
## Batch { #batch }

Batch capability belongs to the provider, not to the wire family: a vendor
that speaks an OpenAI-shaped chat API is not automatically a batch vendor. A
shim declares it in `provider.yaml` (`batch.dialect`: a native dialect, or
`emulated`); a provider that declares nothing answers `unsupported`. See
[Batch API](../guide/batch/).

`emulated_batch` bounds and schedules batches the gateway runs itself for a
provider that declares `batch: {dialect: emulated}`:

```jsonc
{
  "emulated_batch": {
    "max_items": 500,
    "max_bytes": 5000000,
    "window_seconds": 86400,
    "attempts": 3,
    "concurrency": 4,
    "workers": 2
  }
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `max_items` | `500` | Most items one emulated batch may carry |
| `max_bytes` | `5000000` | Most request bytes one emulated batch may carry |
| `window_seconds` | `86400` | After this, unfinished items are marked expired |
| `attempts` | `3` | Tries per item before its failure line |
| `concurrency` | `4` | In-flight requests per provider |
| `workers` | `2` | Emulated batches running at once |

Every value must be a positive integer; an unknown key stops the start.
Emulation spends the interactive pool: no batch discount, no separate
rate-limit pool. The defaults are low on purpose — a 50,000-item batch must be
a configuration change, not an accident.
## Deferred Startup

By default, the gateway defers blocking startup work (provider connectivity checks, model list fetches) to background tasks. The gateway starts accepting requests immediately while these tasks complete in the background. Startup progress is visible in the admin panel.
## Error Dump Retention

Configure retention under `server.request_log`.

```jsonc
{"server":{"request_log":{"success_max":50000,"error_dump_max":10000}}}
```

These are the defaults.

## Debug Options

```jsonc
{
  "debug": {
    "verbose": true,       // Enable DEBUG-level logging
    "log_bodies": true,
    "error_dumps": true,
    "log_format": "auto"
  }
}
```

These can also be set via environment variables: `LLM_ROSETTA_VERBOSE=1`, `LLM_ROSETTA_LOG_BODIES=1`.
## Request Tracing

Every proxy request is assigned an `X-Request-ID` header. If the incoming request already carries this header, its value is preserved; otherwise a new UUID is generated. The header is:

- Forwarded to the upstream provider
- Included in all response headers (including error responses)
- Logged with a `[request_id]` prefix for end-to-end traceability

No configuration is required — request ID propagation is always active.
## Health Check Endpoints

The gateway exposes three health check endpoints:

| Endpoint | HTTP status | Description |
|----------|------------|-------------|
| `/health` | Always 200 | Gateway status: uptime, request counts, errors in the last hour, and per-provider health |
| `/health/live` | Always 200 | Kubernetes liveness probe — confirms the process is running |
| `/health/ready` | 200 / 503 | Kubernetes readiness probe — 503 while startup work is unfinished or any provider is degraded |

`/health/ready` also reports what the gateway's post-startup repairs did, in a
`maintenance` object: `state` is `not_started`, `running`, `done`, or `partial`
with the failed step names.  A repair that failed does not make the probe answer
503 — each one is safe to retry, and withholding traffic over it would turn a
late repair into an outage.  See [the admin API
reference](../api/admin/#maintenance).

Example `/health` response:

```json
{
  "status": "ok",
  "uptime": 3600.5,
  "requests_total": 1234,
  "errors_last_hour": 2,
  "providers": {
    "openai-prod":    { "status": "ok" },
    "anthropic-prod": { "status": "ok" }
  }
}
```

The `status` field is `"ok"` when all providers are healthy, or `"degraded"` when one or more providers are experiencing errors.
