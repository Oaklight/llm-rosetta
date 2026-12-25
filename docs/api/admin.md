---
title: Admin API
---

# Admin API Reference

The gateway ships a built-in REST API under `/admin/api/` that powers the
[Admin Panel](../gateway/admin-panel.md) and can be consumed by scripts or
external tooling.  All endpoints return JSON unless otherwise noted.

!!! tip "Base path"
    Every endpoint below is relative to the gateway's listen address, e.g.
    `http://localhost:8765`.

---

## Authentication

### Check auth requirement

Check whether the admin panel requires a password.

```
GET /admin/api/auth-check
```

**Response**

```json
{"requires_auth": true}
```

| Field | Type | Description |
|-------|------|-------------|
| `requires_auth` | `bool` | `true` when `server.admin_password` is set in the config. |

---

### Login

Validate the admin password and obtain a session token.  Rate-limited to
5 failures per IP; the IP is locked out for 5 minutes after the threshold.

```
POST /admin/api/login
```

**Request body**

```json
{"password": "my-admin-password"}
```

**Success response**

```json
{"ok": true, "token": "<session-token>"}
```

**Error responses**

| Status | Body | Condition |
|--------|------|-----------|
| 400 | `{"error": "Admin password not configured"}` | No `server.admin_password` in config |
| 400 | `{"error": "Invalid JSON body"}` | Malformed request body |
| 401 | `{"error": "Invalid password"}` | Wrong password |
| 429 | `{"error": "Too many failed attempts. Try again in Ns."}` | Rate-limited |

---

## Configuration

### Get config

Return the full gateway configuration with masked API keys.

```
GET /admin/api/config
```

**Response**

```json
{
  "config_path": "/home/user/.local/share/llm-rosetta/config.jsonc",
  "providers": {
    "openai": {
      "api_key": "sk-a***abcd",
      "base_url": "https://api.openai.com/v1",
      "type": "chat_completions"
    }
  },
  "models": {
    "gpt-4o": {
      "provider": "openai",
      "capabilities": ["text", "vision", "tools"]
    }
  },
  "server": {"proxy": "http://proxy:8080"},
  "credential_visible": false,
  "known_provider_types": ["chat_completions", "open_responses", "messages", "google_generate", "google_interactions"],
  "registered_shims": [
    {
      "name": "openai--chat_completions",
      "base": "chat_completions",
      "logo": "https://...",
      "default_base_url": "https://api.openai.com/v1",
      "default_api_key_env": "OPENAI_API_KEY"
    }
  ]
}
```

!!! note "Key masking"
    Literal API keys are masked (`sk-a***abcd`).  Environment variable
    placeholders like `${OPENAI_API_KEY}` are returned as-is.

---

### Add / update provider

Create a new provider or update an existing one.  Supports renaming
(with automatic model reference updates).

```
PUT /admin/api/config/providers/<name>
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `api_key` | `string` | Yes* | Provider API key.  Omit or send empty to keep the existing key when editing. |
| `base_url` | `string` | Yes | Provider base URL. |
| `type` | `string` | No | API standard or shim name (e.g. `chat_completions`, `messages`). |
| `proxy` | `string` | No | Per-provider proxy URL. |
| `rename_from` | `string` | No | Original name when renaming — old entry is removed and model refs updated. |

**Success response**

```json
{
  "ok": true,
  "provider": "openai",
  "providers": ["openai", "anthropic"]
}
```

**Errors**: 400 (missing fields, invalid JSON), 404 (rename source not found), 409 (rename target exists), 500 (disk / reload failure).

---

### Delete provider

```
DELETE /admin/api/config/providers/<name>?cascade=true
```

| Query param | Type | Default | Description |
|-------------|------|---------|-------------|
| `cascade` | `"true"` \| `"1"` | — | Also delete models that reference this provider. |

**Success response**

```json
{
  "ok": true,
  "deleted": "openai",
  "providers": ["anthropic"],
  "cascade_deleted_models": ["gpt-4o"]
}
```

**Errors**: 404 (not found), 409 (models still reference this provider and `cascade` not set).

---

### Toggle provider

Enable or disable a provider without removing it.

```
POST /admin/api/config/providers/<name>/toggle
```

**Response**

```json
{"ok": true, "provider": "openai", "enabled": false}
```

---

### Add / update model

```
PUT /admin/api/config/models/<name>
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `provider` | `string` | Yes | Target provider name (must exist). |
| `capabilities` | `string[]` | No | List of capabilities.  Defaults to `["text"]`. |
| `upstream_model` | `string` | No | Upstream model ID if different from the gateway-facing name. |
| `rename_from` | `string` | No | Original name when renaming. |

**Success response**

```json
{
  "ok": true,
  "model": "gpt-4o",
  "provider": "openai",
  "capabilities": ["text", "vision", "tools"],
  "models": {"gpt-4o": "openai"}
}
```

---

### Delete model

```
DELETE /admin/api/config/models/<name>
```

**Response**

```json
{"ok": true, "deleted": "gpt-4o", "models": {}}
```

---

### Update server settings

Currently supports the global proxy setting.

```
PUT /admin/api/config/server
```

**Request body**

```json
{"proxy": "http://proxy:8080"}
```

Send an empty string (`""`) to remove the proxy.

**Response**

```json
{"ok": true, "server": {"proxy": "http://proxy:8080"}}
```

---

### Reload config

Force a hot-reload of the config from disk, without restarting the gateway.

```
POST /admin/api/config/reload
```

**Response**

```json
{
  "ok": true,
  "providers": ["openai", "anthropic"],
  "models": {"gpt-4o": "openai"}
}
```

---

### Fetch upstream models

Ask the provider's transport for its model catalogue. An HTTP lane queries the
upstream `/v1/models` endpoint; an ACP lane opens a prompt-free session and
reads the agent session's `model` config option, ignoring any listing URL.

```
GET /admin/api/config/providers/<name>/models
```

**Response**

```json
{
  "provider": "openai",
  "api_standard": "chat_completions",
  "models": ["gpt-4o", "gpt-4o-mini", "o3-mini"]
}
```

**Errors**: 404 (provider not found), 502 (upstream connection or HTTP error).

An ACP lane caches a successful advertised list for five minutes and reports
lane-specific failures in `error` with optional `needs_sign_in` and `code`
(`discovery_timeout`, `agent_start_failed`, `agent_refused_session`,
`model_option_missing`, `model_option_empty` or `discovery_failed`).

---

### Bulk-add models

Add multiple models for a provider in a single call.

```
POST /admin/api/config/models
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `provider` | `string` | Yes | Target provider name. |
| `models` | `string[]` | Yes | List of model IDs to add. |
| `prefix` | `string` | No | Prefix prepended to each model name.  When used, the original ID is stored as `upstream_model`. |
| `capabilities` | `string[]` | No | Capabilities for all added models.  Defaults to `["text", "vision", "tools"]`. |

**Response**

```json
{
  "ok": true,
  "added": ["my/gpt-4o", "my/gpt-4o-mini"],
  "skipped": ["my/o3-mini"],
  "models": {"my/gpt-4o": "openai", "my/gpt-4o-mini": "openai"}
}
```

---

### Provider groups

Provider-group routes edit the grouped document, never the compiled
`<group>/<channel>` runtime entries. The group and channel are separate path
parameters because a compiled id contains `/`. All routes require the
`providers` admin permission.

| Method and path | Purpose |
|-----------------|---------|
| `PUT /admin/api/config/provider-groups/<group>` | Create or update group settings (`label`, `logo`, `logo_dark`, `models_path`); other keys are kept. |
| `DELETE /admin/api/config/provider-groups/<group>?cascade=refuse\|trim\|delete` | Remove a group, refusing or cascading lanes that name it. |
| `PUT /admin/api/config/provider-groups/<group>/channels/<channel>` | Create or update a channel; `rename_from` rewrites lanes and returns `renamed_lanes`. |
| `DELETE /admin/api/config/provider-groups/<group>/channels/<channel>` | Remove a channel; the refusal reports the affected `impact`. |
| `POST /admin/api/config/provider-groups/<group>/channels/<channel>/toggle` | Enable or disable one channel; body `{"enabled": bool}` sets it, empty body flips it. |
| `GET /admin/api/config/provider-groups/<group>/channels/<channel>/impact` | Return the model lanes a channel removal or rename touches. |
| `GET /admin/api/config/provider-groups/<group>/channels/<channel>/models` | Fetch one channel's model list through the shared transport path. |
| `POST /admin/api/config/provider-groups/<group>/channels/<channel>/test` | Probe one channel's base URL and endpoints. |
| `POST /admin/api/config/provider-groups/<group>/models/apply` | Apply an operator-reviewed merged catalogue; see below. |
| `POST /admin/api/config/provider-groups/<group>/alias` | Add explicitly listed lanes to one model alias (`model`, `lanes`, optional `capabilities`); existing lanes are skipped and nothing added returns `409`. |
| `GET /admin/api/config/provider-groups/presets` | List vendor group presets declared by installed shim trees. |
| `POST /admin/api/config/provider-groups/presets/<vendor>/register` | Register one vendor preset as a group or a single provider. |

**Apply a merged catalogue.**

```
POST /admin/api/config/provider-groups/<group>/models/apply
```

**Request body**

```json
{
  "models": [
    {
      "name": "claude-sonnet",
      "lanes": [{"channel": "claude", "upstream_model": "claude-sonnet-4-5"}],
      "capabilities": ["text", "tools"]
    }
  ]
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `models` | `array` | Yes | Non-empty list of selected rows. |
| `models[].name` | `string` | Yes | Alias name (unique within the request). |
| `models[].lanes` | `array` | Yes | Non-empty list of `{channel, upstream_model}` lanes; the same channel may not appear twice with the same upstream model. |
| `models[].capabilities` | `string[]` | No | Capabilities for a new model; existing model settings are preserved. |

**Response**

```json
{
  "ok": true,
  "group": "argo",
  "added": [{"model": "claude-sonnet", "channel": "claude", "upstream_model": "claude-sonnet-4-5"}],
  "skipped": [],
  "created_models": ["claude-sonnet"],
  "models": ["claude-sonnet"]
}
```

Every row and channel is validated before the first write. Unknown channels or
models return `404`; a disabled channel returns `409`; a non-chat model target
or malformed row returns `400`; a request whose requested lanes are all already
configured returns `409` with `added: []` and the `skipped` lanes.

---

### Reveal provider API key

Return the unmasked API key for a provider.  Only available when
`server.credential_visible` is `true` in the config.

```
GET /admin/api/config/providers/<name>/key
```

**Response**

```json
{"api_key": "sk-abc123..."}
```

**Errors**: 403 (credential visibility disabled), 404 (provider not found).

---

## API Key Management

### List keys

Return all gateway API keys with masked values.

```
GET /admin/api/keys
```

**Response**

```json
{
  "keys": [
    {
      "id": "a1b2c3d4",
      "key": "rsk-***abcd",
      "label": "production",
      "created": "2025-01-15T10:30:00+00:00"
    }
  ]
}
```



---

### Create key

Generate a new gateway API key (or register a manually specified one).

```
POST /admin/api/keys
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `label` | `string` | No | Human-readable label. |
| `key` | `string` | No | Manual key value.  If omitted, a random `rsk-<hex>` key is generated. |

**Response**

```json
{
  "ok": true,
  "key": {
    "id": "e5f6a7b8",
    "key": "rsk-0123456789abcdef0123456789abcdef",
    "label": "staging",
    "created": "2025-01-15T12:00:00+00:00"
  }
}
```

!!! warning
    The full key value is returned **only once** in this response.
    Subsequent `GET /admin/api/keys` calls return masked values.

---

### Update key label

```
PUT /admin/api/keys/<key_id>
```

**Request body**

```json
{"label": "new-label"}
```

**Response**

```json
{"ok": true, "id": "a1b2c3d4", "label": "new-label"}
```

---

### Delete key

```
DELETE /admin/api/keys/<key_id>
```

**Response**

```json
{"ok": true, "deleted": "a1b2c3d4"}
```

---

### Key usage

Per-key token usage over rolling windows (5h / 24h / 7d / 30d).  Usage is
attributed by credential, so renaming a key does not change its stats and
rotating a key starts a fresh bucket.  Keys with no traffic are present and
zero-filled; buckets with no live key are omitted.

!!! note
    The `30d` figure is bounded by log retention: once the success cap
    (`RetentionPolicy.success_max`, default 50 000) prunes older rows, the
    widest window undercounts.

```
GET /admin/api/keys/usage
```

**Response**

```json
{
  "windows": ["5h", "24h", "7d", "30d"],
  "keys": {
    "a1b2c3d4": {
      "label": "production",
      "windows": {
        "5h": {
          "request_count": 412,
          "input_tokens": 1200000,
          "output_tokens": 340000,
          "total_tokens": 1600000,
          "cache_read_tokens": 0,
          "cache_creation_tokens": 0,
          "reasoning_tokens": 0
        },
        "24h": {"...": "..."},
        "7d": {"...": "..."},
        "30d": {"...": "..."}
      }
    }
  }
}
```

---

### Reveal key

Return the unmasked value of a specific API key.  Requires
`server.credential_visible: true`.

```
GET /admin/api/keys/<key_id>/reveal
```

**Response**

```json
{"key": "rsk-0123456789abcdef0123456789abcdef"}
```

**Errors**: 403 (credential visibility disabled), 404 (key not found).

---

### Get internal token

Return the ephemeral internal token used by the admin panel to make test
requests through the gateway.

```
GET /admin/api/internal-token
```

**Response**

```json
{"token": "internal-abc123"}
```

---

## Observability

### Metrics snapshot

Return real-time gateway metrics including counters, breakdowns, and a
rolling time-series.

```
GET /admin/api/metrics?seconds=60
```

| Query param | Type | Default | Range | Description |
|-------------|------|---------|-------|-------------|
| `seconds` | `int` | `60` | 1–300 | Length of the time-series window. |

**Response**

```json
{
  "uptime_seconds": 3600.5,
  "total_requests": 1234,
  "total_errors": 12,
  "total_streams": 456,
  "error_rate": 0.0097,
  "active_streams": 3,
  "by_model": {"gpt-4o": 800, "claude-sonnet-4-20250514": 434},
  "by_source_provider": {"chat_completions": 1000, "messages": 234},
  "by_target_provider": {"chat_completions": 800, "messages": 434},
  "by_status_code": {"200": 1222, "500": 12},
  "series": [
    {"t": -59, "count": 2, "avg_ms": 450.12, "errors": 0},
    {"t": -58, "count": 0, "avg_ms": 0, "errors": 0}
  ]
}
```

| Series field | Description |
|-------------|-------------|
| `t` | Negative offset in seconds (e.g. `-59` = 59 seconds ago). |
| `count` | Requests in that second. |
| `avg_ms` | Average latency (ms). |
| `errors` | Number of error responses (status >= 400). |

When `server.prefix_cache` is enabled, the snapshot also carries `prefix_cache`: process-lifetime counters `hit`, `miss`, `skip`, `refused`, `error`, `evict`, `msgs_reused`, `bytes`, `sessions`, `max_bytes` and `idle_ttl_s` (not persisted).

---

### Request log

Return paginated, filtered request log entries (newest first).

```
GET /admin/api/requests?limit=50&offset=0&model=gpt-4o&provider=openai&status=ok
```

| Query param | Type | Default | Description |
|-------------|------|---------|-------------|
| `limit` | `int` | `50` | Page size. Clamped to 1–500 (a negative value must not reach SQLite, where `LIMIT -1` means unbounded); a non-integer returns `400`. |
| `offset` | `int` | `0` | Number of entries to skip. Negative values are clamped to 0; a non-integer returns `400`. |
| `model` | `string` | — | Filter by model name. |
| `provider` | `string` | — | Filter by target provider. |
| `status` | `"ok"` \| `"error"` | — | `ok` = 2xx/3xx, `error` = 4xx/5xx. |
| `api_key_label` | `string` | — | Filter by API key label. |
| `since` | ISO 8601 | — | Lower bound (inclusive) on the entry timestamp. An explicit UTC offset (or `Z`) is required; a timestamp without one returns `400`. |
| `until` | ISO 8601 | — | Upper bound (**exclusive**), so adjacent windows do not double-count the boundary. Accepts `Z` or an explicit offset; an unparseable or offset-less value returns `400`. |

**Response**

```json
{
  "entries": [
    {
      "id": "a1b2c3d4e5f6...",
      "timestamp": "2025-01-15T12:00:00+00:00",
      "model": "gpt-4o",
      "source_provider": "chat_completions",
      "target_provider": "openai",
      "is_stream": false,
      "status_code": 200,
      "duration_ms": 1234.56,
      "api_key_label": "production"
    }
  ],
  "total": 100
}
```

---

### Clear request log

```
DELETE /admin/api/requests
```

**Response**

```json
{"ok": true}
```

---

### Network diagnostics

Run IP geolocation and Google connectivity checks through the gateway's
configured proxy (if any).

```
GET /admin/api/diagnostics/network
```

**Response**

```json
{
  "proxy": "http://proxy:8080",
  "ip": {
    "ok": true,
    "ip": "203.0.113.42",
    "country": "United States",
    "city": "San Francisco",
    "isp": "Example ISP"
  },
  "google": {
    "ok": true,
    "status": 204
  }
}
```

The `proxy` field is present only when a global proxy is configured.
Each sub-object includes `"ok": false` and an `"error"` message on failure.

---

### Rebuild metrics

Rebuild all metrics counters from the persisted request log.  Useful after
fixing a counter bug or when in-memory counters have drifted from the actual
log data.

```
POST /admin/api/metrics/rebuild
```

**Response**

```json
{
  "ok": true,
  "rebuilt_from": 1234,
  "counters": {
    "total_requests": 1234,
    "total_errors": 12,
    "total_streams": 456
  }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `rebuilt_from` | `int` | Number of log entries used to rebuild the counters. |
| `counters` | `object` | The rebuilt counter values (immediately persisted). |

**Errors**: 400 (no persistence configured — gateway is running in memory-only mode).

---

## Maintenance

The gateway repairs existing data at startup — after the socket is open, never
before it — and these endpoints report what those repairs did and re-run one of
them on demand.  Nothing here is needed for a normal deployment: the repairs run
themselves at every start, and each one is idempotent, so running it again is
always safe.

### List the maintenance steps

```
GET /admin/api/maintenance
```

Every registry this process has, every step in it, whether it has run, and what
it did.  There are four kinds of registry, and the list says which is which:

| registry | policy | what it is |
| --- | --- | --- |
| `deferred` | `deferred` | the repairs that run after the socket is open; a failure is recorded and survived |
| `request_log` | `mandatory` | the request-log schema's versioned migrations; a failure aborts startup |
| `api_keys` | `mandatory` | the key store's schema, and its usage-bucket backfill; a failure aborts startup |
| `config` | `load_time` | the steps that correct a config document as it is loaded |

A store whose registry has not run yet, and a config that was not loaded through
one, are not listed at all: "no registry" and "a registry that did nothing" are
different answers.

**Response**

```json
{
  "registries": [
    {
      "name": "deferred",
      "policy": "deferred",
      "steps": [
        {
          "name": "request_log.backfill_provider_names",
          "description": "name the provider on rows written before the column existed",
          "store": "gateway.db",
          "ran": true,
          "ok": true,
          "changed": 128,
          "seconds": 0.041,
          "error": null
        },
        {
          "name": "request_log.backfill_total_tokens",
          "description": "repair totals written while cache tokens were excluded",
          "store": "gateway.db",
          "ran": true,
          "ok": false,
          "changed": 0,
          "seconds": 0.002,
          "error": "OperationalError: database is locked"
        }
      ]
    }
  ]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `registries[].name` | `string` | The registry the steps belong to; `deferred` is the post-startup set. |
| `registries[].policy` | `string` | `deferred` (a failure is recorded and survived), `mandatory` (a failure aborts startup) or `load_time` (a failure fails the load). |
| `steps[].store` | `string` | The store the step repairs, as it is on disk (`gateway.db`, `keys.db`), or `config` for a load-time step, whose store is the document itself — the answer to "which one is half-repaired" after a `partial` run, without reading it back out of the step name. |
| `steps[].ran` | `bool` | Whether a result exists yet.  A step that has not run is listed with `ran: false` rather than omitted. |
| `steps[].changed` | `int` | The step's own unit — rows repaired, usually.  `0` means "nothing left to do", which is also what a failed step reports: what it half-did is not a count. |
| `steps[].error` | `string \| null` | Why it failed, when it did. |

**Errors**: none beyond the usual auth.  A step that needs a store this
deployment does not have (an API key backfill with no key store) is not listed.

### Re-run one step

```
POST /admin/api/maintenance/<name>
```

Runs the named step and returns its result in the same shape as one entry of the
list above.  Steps of the two `mandatory` registries and of `deferred` can be
re-run whenever an operator wants: each is idempotent by its own ledger or its
own `WHERE` clause.

**Response**

```json
{
  "name": "request_log.backfill_total_tokens",
  "store": "gateway.db",
  "ok": true,
  "changed": 42,
  "seconds": 0.318,
  "error": null
}
```

A step that fails still answers `200`, with `ok: false` and the error: the
request was to run the step, and "it failed, here is why" is the answer to it.
The failure is also kept for the next reader of the list above.

**Errors**: 404 (no maintenance step has that name), 409 (the step is a
load-time one — `config.*` — which runs when a config is loaded and never on
demand: the document it would correct is the one a previous load read, and a
caller that wrote the result back would rewrite the config from a stale copy).

### The two older backfill routes

These predate the surface above and are unchanged for callers — same method,
same response — but they now run the same steps:

| Route | Step it runs |
|-------|--------------|
| `POST /admin/api/keys/backfill-last-used` | `api_keys.backfill_last_used` |
| `POST /admin/api/error-dumps/backfill-log-ids` | `error_dumps.backfill_log_ids` |

Both answer `{"updated": <rows>}` and `400` when persistence is not configured.

### In the readiness probe

`GET /health/ready` carries a `maintenance` object beside its `status`, so a
deployment can tell "the repairs are done" from "the startup task finished":

```json
{
  "status": "ready",
  "maintenance": {
    "state": "partial",
    "registry": "deferred",
    "failed": ["request_log.backfill_total_tokens"],
    "steps": [{"name": "request_log.backfill_provider_names", "store": "gateway.db", "ok": true, "changed": 128, "seconds": 0.041}]
  }
}
```

`state` is `not_started` before the steps run, `running` while the task is in
flight, `done` when every step succeeded, and `partial` when some failed or did
not run at all.  A failed repair deliberately does **not** turn the probe into a
`503`: these steps can be retried, and refusing traffic over one that failed is
worse than the repair being late.

The probe's payload carries no failure *text*: `/health/ready` is an unguarded
route and an exception string can name a path, a file or a fragment of SQL.
`failed` names the steps; the error text is in the log line the step wrote and
on the authenticated surface above.

---

## Profiling

On-demand deep profiling, built in and always available: the analyzer is the
vendored cProfile-based profiler, so there is nothing to install.  When enabled,
the gateway profiles the next *N* requests and stores the results — formatted
text and a self-contained HTML flamegraph per request.

### Get status

Return the current profiling state.

```
GET /admin/api/profiling/status
```

**Response**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

| Field | Type | Description |
|-------|------|-------------|
| `enabled` | `bool` | Whether profiling is currently active. |
| `remaining` | `int` | Number of requests left to profile. |
| `results_count` | `int` | Number of stored profiling results. |
| `max_results` | `int` | Maximum number of results kept (oldest are trimmed). |

---

### Enable profiling

Enable profiling for the next *N* requests.

```
POST /admin/api/profiling/enable
```

**Request body**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `requests` | `int` | `5` | Number of requests to profile.  Clamped to **1–100**. |

**Response**

```json
{
  "enabled": true,
  "remaining": 10,
  "results_count": 0,
  "max_results": 20
}
```

---

### Disable profiling

Manually disable profiling before the remaining counter reaches zero.

```
POST /admin/api/profiling/disable
```

**Response**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

---

### List results

Return summaries of all stored profiling results (without the full HTML/text
bodies to keep the response compact).

```
GET /admin/api/profiling/results
```

**Response**

```json
{
  "results": [
    {
      "timestamp": "2025-01-15T12:00:00+00:00",
      "request_id": "a1b2c3d4",
      "model": "gpt-4o",
      "source": "chat_completions",
      "target": "openai",
      "is_stream": false,
      "duration_ms": 1234.56
    }
  ],
  "total": 1
}
```

---

### Get single result

Return a single profiling result by index (0-based).

```
GET /admin/api/profiling/results/<index>
```

| Query param | Type | Default | Description |
|-------------|------|---------|-------------|
| `format` | `"html"` \| `"json"` | `"json"` | `html` returns the interactive flamegraph directly with `text/html` content type. |

**Response (JSON, default)**

Returns the full result object including `html` and `text` fields.

**Response (HTML)**

Returns the flamegraph HTML page directly (content type
`text/html`), suitable for viewing in a browser.

**Errors**: 400 (invalid index), 404 (index out of range).

---

### Download all results

Download all profiling results as a ZIP archive.  Each result is saved as an
HTML flamegraph file named `profile-<index>-<model>-<timestamp>.html`.

```
GET /admin/api/profiling/results/download
```

Returns a `application/zip` response with `Content-Disposition: attachment`.

**Errors**: 404 (no results to download).

---

### Clear results

Delete all stored profiling results.

```
DELETE /admin/api/profiling/results
```

**Response**

```json
{"ok": true}
```

---

## Error Dumps

When the gateway encounters an error during request processing, it can
persist detailed diagnostic dumps including the original request body,
converted body, error details, and timing information.  Error dumps require
persistence to be configured.

### List error dumps

Return paginated, filtered error dump entries (newest first).

```
GET /admin/api/error-dumps?limit=50&offset=0
```

| Query param | Type | Default | Description |
|-------------|------|---------|-------------|
| `limit` | `int` | `50` | Page size. Clamped to 1–500; a non-integer returns `400`. |
| `offset` | `int` | `0` | Number of entries to skip. Negative values are clamped to 0; a non-integer returns `400`. |
| `model` | `string` | — | Filter by model name. |
| `error_phase` | `string` | — | Filter by the phase where the error occurred. |
| `provider` | `string` | — | Filter by target provider. |

**Response**

```json
{
  "entries": [
    {
      "id": "d1e2f3a4",
      "timestamp": "2025-01-15T12:00:00+00:00",
      "model": "gpt-4o",
      "provider": "openai",
      "error_phase": "upstream",
      "error_message": "Connection refused",
      "status_code": 502,
      "body_hash": "abc123..."
    }
  ],
  "total": 42
}
```

**Errors**: 400 (no persistence configured).

---

### Get error dump detail

Return a single error dump with decompressed request and converted bodies.

```
GET /admin/api/error-dumps/<dump_id>
```

**Response**

```json
{
  "id": "d1e2f3a4",
  "timestamp": "2025-01-15T12:00:00+00:00",
  "model": "gpt-4o",
  "provider": "openai",
  "error_phase": "upstream",
  "error_message": "Connection refused",
  "status_code": 502,
  "body_hash": "abc123...",
  "request_body": {"model": "gpt-4o", "messages": [...]},
  "converted_body_hash": "def456...",
  "converted_body": {"model": "gpt-4o", "messages": [...]}
}
```

The `request_body` and `converted_body` fields contain the decompressed JSON
objects.  They are `null` if decompression fails or the body was not stored.

**Errors**: 400 (no persistence configured), 404 (dump not found).

---

### Download request body

Download the raw decompressed request body JSON for an error dump as a file.

```
GET /admin/api/error-dumps/<dump_id>/body
```

Returns a `application/json` response with
`Content-Disposition: attachment; filename="error-dump-<dump_id>.json"`.

**Errors**: 400 (no persistence configured), 404 (dump not found or no body stored).

---

### Clear error dumps

Delete all stored error dumps.

```
DELETE /admin/api/error-dumps
```

**Response**

```json
{"ok": true}
```

**Errors**: 400 (no persistence configured).

---

## Model Testing

The admin API runs model tests asynchronously.  `POST` starts a task,
then poll `GET` for the result.

### Start test

```
POST /admin/api/test
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `endpoint` | `string` | Yes | Gateway endpoint to call, e.g. `/v1/chat/completions`. |
| `payload` | `object` | Yes | Request body forwarded to the endpoint. |

**Response**

```json
{"task_id": "a1b2c3d4e5f6"}
```

The test request is routed through the gateway itself using an ephemeral
internal token, so it exercises the full proxy pipeline.

---

### Poll test result

```
GET /admin/api/test/<task_id>
```

**Response (pending)**

```json
{"status": "pending"}
```

**Response (completed)**

```json
{
  "status": "done",
  "status_code": 200,
  "body": {"id": "chatcmpl-...", "choices": [...]}
}
```

**Response (error)**

```json
{"status": "error", "error": "Connection refused"}
```

| Status value | Meaning |
|-------------|---------|
| `pending` | Task is still running. |
| `done` | Upstream responded; check `status_code` and `body`. |
| `error` | Exception during the request. |
| `cancelled` | Task was cancelled via `DELETE`. |

Tasks are automatically cleaned up after 5 minutes.

---

### Cancel test

```
DELETE /admin/api/test/<task_id>
```

**Response**

```json
{"ok": true}
```

---

## Common error format

All endpoints use a consistent error envelope:

```json
{"error": "Human-readable error message"}
```

Endpoints that write to disk may return a partial-success response when
the config was saved but the hot-reload failed:

```json
{
  "error": "Config saved but reload failed: ...",
  "saved": true,
  "reloaded": false
}
```
