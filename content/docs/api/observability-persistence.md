---
title: "Persistence and retention"
---


## PersistenceManager

SQLite-backed persistence for request logs and metrics counters.  Uses WAL
journal mode and dual-threshold retention (success/error independently pruned).

```python
pm = PersistenceManager(
    data_dir="/var/data/myproxy",
    success_max=50000,
    error_max=10000,
)
```

### Key methods

| Method | Description |
|--------|-------------|
| `insert_log_entries(entries)` | Bulk insert request log entries |
| `query_log_entries(...)` | Filtered query with pagination |
| `save_metrics(data)` | Persist metrics counters |
| `load_metrics()` | Load persisted metrics |
| `count_log_entries()` | Total entry count |
| `count_success_entries()` | Successful entries (status < 400) |
| `count_error_entries()` | Error entries (status ≥ 400) |
| `db_file_sizes()` | On-disk byte sizes |
| `insert_dump_body(body_hash, data, orig_bytes)` | Insert a compressed body blob, deduplicating by hash |
| `insert_error_dump(dump_id, ...)` | Insert an error dump record and prune if over capacity |
| `query_error_dumps(limit, offset, ...)` | Filtered, paginated query of error dumps (newest-first) |
| `get_error_dump(dump_id)` | Return a single error dump by ID |
| `get_dump_body(body_hash)` | Return the compressed body blob for a hash |
| `count_error_dumps()` | Total number of error dump entries |
| `clear_error_dumps()` | Delete all error dumps and orphaned bodies |
| `close()` | Commit and close the database |

### Retention defaults

| Constant | Default | Description |
|----------|---------|-------------|
| `DEFAULT_SUCCESS_MAX` | 50,000 | Max successful entries |
| `DEFAULT_ERROR_MAX` | 10,000 | Max error entries |

---
## Backward compatibility

All classes remain importable from their original `gateway.admin` locations:

```python
# These still work (re-exports from observability)
from llm_rosetta_gateway.admin.metrics import MetricsCollector
from llm_rosetta_gateway.admin.request_log import RequestLog, RequestLogEntry
from llm_rosetta_gateway.admin.persistence import PersistenceManager
from llm_rosetta_gateway.admin.routes.profiling import ProfilerState
```

The telemetry modules' old `llm_rosetta.observability.*` paths moved in
#1161 and are removed in 0.14.0: importing one raises `ModuleNotFoundError`.

New code imports from `llm_rosetta_gateway.observability` for telemetry, and
from `llm_rosetta.contracts.usage` for metering.
