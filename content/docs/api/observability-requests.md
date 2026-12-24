---
title: "Request records"
---


## RequestLogEntry

Frozen dataclass representing a single logged proxy request.

```python
entry = RequestLogEntry.create(
    model="gpt-6.2-sol",
    source_provider="chat_completions",
    target_provider="messages",
    is_stream=False,
    status_code=200,
    duration_ms=123.4,
    target_provider_name="My Anthropic",
)
```

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Auto-generated UUID hex |
| `timestamp` | `str` | ISO 8601 timestamp |
| `model` | `str` | Model name |
| `source_provider` | `str` | Source API format |
| `target_provider` | `str` | Target API format |
| `is_stream` | `bool` | Whether streaming was used |
| `status_code` | `int` | HTTP status code |
| `duration_ms` | `float` | Request duration in milliseconds |
| `error_detail` | `str \| None` | Error message (if any) |
| `api_key_label` | `str \| None` | API key label |
| `target_provider_name` | `str \| None` | Provider display name |
| `client_ip` | `str \| None` | Client IP address, resolved under `server.trusted_proxies` (the TCP peer until a proxy is listed) |
| `peer_ip` | `str \| None` | The TCP peer, as the socket showed it. For audit only |
| `forwarded_for` | `str \| None` | The `X-Forwarded-For` header as received, cut to 500 characters. For audit only: it is what the sender wrote, trusted or not |
| `profile` | `dict \| None` | Profiling data |
| `request_id` | `str \| None` | The id returned in `X-Request-Id`, so a client-visible id resolves to a row |

---
## RequestLog

Proxy request log with optional SQLite persistence.  Delegates to
`PersistenceManager` when available, otherwise falls back to an in-memory
ring buffer.

```python
# In-memory only
log = RequestLog(max_entries=500)

# With persistence
persistence = PersistenceManager("/var/data/myproxy")
log = RequestLog(persistence=persistence)

log.add(entry)
entries, total = log.get_entries(limit=50, status="error")
```

### Key methods

| Method | Description |
|--------|-------------|
| `add(entry)` | Record a request log entry |
| `get_entries(...)` | Paginated, filtered query (newest-first) |
| `get_entry(entry_id)` | Single entry by ID |
| `get_api_key_labels()` | Distinct API key labels |
| `update_profile(entry_id, data)` | Merge profile data into existing entry |
| `clear()` | Delete all entries |

---
