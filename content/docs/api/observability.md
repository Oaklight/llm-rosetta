---
title: "Observability API Reference"
---



The observability layer has two halves, in two distributions (epic #1127):

- **`llm_rosetta_gateway.observability`** — the telemetry stack: metrics,
  request logging, SQLite persistence, the ops log, error dumps, capture,
  maintenance, retention, header sanitizing and on-demand profiling.  Every
  consumer is a proxy server, so it ships with the gateway.
- **`llm_rosetta.contracts.usage`** — what a usage report *means*: the
  ledger, the per-model-type normalization and the rolling-window report.
  `pipeline.chat` reads it, so it stays in the core and needs no store.

A library that only converts imports the usage half and needs nothing else;
anything that writes a database imports from the gateway.  The blocks below
are framework-agnostic either way — no dependency on the gateway's config
system or HTTP server.

```python
from llm_rosetta_gateway.observability import (
    MetricsCollector,
    PersistenceManager,
    ProfilerState,
    RequestLog,
    RequestLogEntry,
    dump_error,
    offload_images,
    compute_body_hash,
    compress_body,
    decompress_body,
    OpsLog,
    OpsLogEntry,
)
```

---

## Contents

- [Metrics and profiling](observability-metrics/)
  <a id="metricscollector"></a>
  [MetricsCollector](observability-metrics/#metricscollector)
  <a id="profilerstate"></a>
  [ProfilerState](observability-metrics/#profilerstate)
- [Request records](observability-requests/)
  <a id="requestlogentry"></a>
  [RequestLogEntry](observability-requests/#requestlogentry)
  <a id="requestlog"></a>
  [RequestLog](observability-requests/#requestlog)
- [Persistence and retention](observability-persistence/)
  <a id="persistencemanager"></a>
  [PersistenceManager](observability-persistence/#persistencemanager)
  <a id="backward-compatibility"></a>
  [Backward compatibility](observability-persistence/#backward-compatibility)
- [Operations log](observability-operations/)
  <a id="operations-log-opslog"></a>
  [Operations Log (OpsLog)](observability-operations/#operations-log-opslog)
- [Error dumps](observability-errors/)
  <a id="error-dump"></a>
  [Error Dump](observability-errors/#error-dump)
- [Usage ledger](observability-usage/)
  <a id="usage"></a>
  [Usage](observability-usage/#usage)

<!-- section-nav:start -->

## In this section

- [Metrics and profiling](/docs/api/observability-metrics/)
- [Request records](/docs/api/observability-requests/)
- [Persistence and retention](/docs/api/observability-persistence/)
- [Operations log](/docs/api/observability-operations/)
- [Error dumps](/docs/api/observability-errors/)
- [Usage ledger](/docs/api/observability-usage/)

<!-- section-nav:end -->
