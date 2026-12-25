---
title: "Observability and errors"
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
  "by_model": {"gpt-6.2-sol": 800, "claude-sonnet-5-6": 434},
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

When `server.prefix_cache` is enabled, the snapshot also carries `prefix_cache`: process-lifetime counters `hit`, `miss`, `skip`, `refused`, `error`, `evict`, `msgs_reused`, `bytes`, `sessions`, `max_bytes` and `idle_ttl_s` (not persisted). See [Runtime configuration](../gateway/configuration-runtime/#prefix-cache).

---

### Request log

Return paginated, filtered request log entries (newest first).

```
GET /admin/api/requests?limit=50&offset=0&model=gpt-6.2-sol&provider=openai&status=ok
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
      "model": "gpt-6.2-sol",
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
      "model": "gpt-6.2-sol",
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
  "model": "gpt-6.2-sol",
  "provider": "openai",
  "error_phase": "upstream",
  "error_message": "Connection refused",
  "status_code": 502,
  "body_hash": "abc123...",
  "request_body": {"model": "gpt-6.2-sol", "messages": [...]},
  "converted_body_hash": "def456...",
  "converted_body": {"model": "gpt-6.2-sol", "messages": [...]}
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
