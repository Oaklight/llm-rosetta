---
title: "Metrics and profiling"
---


## MetricsCollector

Lightweight in-process metrics.  All data structures are plain Python objects —
no framework dependencies.  Designed for single-threaded asyncio event loops
(no locks required).

```python
metrics = MetricsCollector()
metrics.record_request(
    model="gpt-6.2-sol",
    source="chat_completions",
    target="messages",
    status_code=200,
    duration_ms=150.0,
    is_stream=False,
    provider_name="My Anthropic",
)
snapshot = metrics.snapshot(series_seconds=60)
```

### Key methods

| Method | Description |
|--------|-------------|
| `record_request(...)` | Record a completed proxy request |
| `snapshot(series_seconds)` | Return a JSON-serializable metrics snapshot |
| `export_counters()` | Return counters for persistence (no time-series) |
| `load_counters(data)` | Restore counters from exported dict |
| `rebuild_counters(rows)` | Rebuild all counters from request log rows |
| `provider_health_snapshot()` | Per-provider health status |
| `any_critical_provider()` | True if any provider is critically unhealthy |

---
## ProfilerState

Manages on-demand per-request profiling sessions, each backed by the built-in
cProfile profiler (`DeepProfiler`, no optional dependency).  Framework-agnostic
data layer — route handlers that wire `ProfilerState` into a web framework live
in the consumer.

```python
state = ProfilerState(max_results=20)
state.enable(requests=5)

if state.should_profile():
    profiler = state.create_profiler()
    profiler.start()
    # ... do work ...
    profiler.stop()
    state.store_result(profiler, model="gpt-6.2-sol", duration_ms=150.0)
```

### Key methods

| Method | Description |
|--------|-------------|
| `enable(requests)` | Enable profiling for next N requests |
| `disable()` | Manually disable |
| `should_profile()` | Check and consume one profiling slot |
| `create_profiler()` | Create a `DeepProfiler` instance |
| `store_result(profiler, ...)` | Store profiling result |
| `status()` | Current profiling status dict |
| `clear_results()` | Remove all stored results |

---
