---
title: "可观测性 API 参考"
---



可观测性层分为两半，分属两个发行包（epic #1127）：

- **`llm_rosetta_gateway.observability`**——遥测栈：指标、请求日志、SQLite 持久化、
  操作日志、错误转储、捕获、维护、保留策略、请求头脱敏与按需性能分析。它的
  消费者都是代理服务器，因此随网关发行。
- **`llm_rosetta.contracts.usage`**——用量报告的**语义**：台账、按模型类型的
  归一化与滚动窗口报告。`pipeline.chat` 会读取它，因此留在核心里，且不需要存储。

只做转换的库只需导入用量这一半；任何写数据库的东西都从网关导入。下面的模块
两边都与框架无关——不依赖网关的配置系统或 HTTP 服务器。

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

## 内容索引

- [指标与性能分析](observability-metrics/)
  <a id="metricscollector"></a>
  [MetricsCollector](observability-metrics/#metricscollector)
  <a id="profilerstate"></a>
  [ProfilerState](observability-metrics/#profilerstate)
- [请求记录](observability-requests/)
  <a id="requestlogentry"></a>
  [RequestLogEntry](observability-requests/#requestlogentry)
  <a id="requestlog"></a>
  [RequestLog](observability-requests/#requestlog)
- [持久化与保留](observability-persistence/)
  <a id="persistencemanager"></a>
  [PersistenceManager](observability-persistence/#persistencemanager)
  <a id="向后兼容性"></a>
  [向后兼容性](observability-persistence/#向后兼容性)
- [操作日志](observability-operations/)
  <a id="操作日志-opslog"></a>
  [操作日志 (OpsLog)](observability-operations/#操作日志-opslog)
- [错误转储](observability-errors/)
  <a id="错误转储-error-dump"></a>
  [错误转储 (Error Dump)](observability-errors/#错误转储-error-dump)
- [用量账本](observability-usage/)
  <a id="用量usage--usage-"></a>
  [用量（Usage）](observability-usage/#用量usage--usage-)

<!-- section-nav:start -->

## 本节内容

- [指标与性能分析](/zh-cn/api/observability-metrics/)
- [请求记录](/zh-cn/api/observability-requests/)
- [持久化与保留](/zh-cn/api/observability-persistence/)
- [操作日志](/zh-cn/api/observability-operations/)
- [错误转储](/zh-cn/api/observability-errors/)
- [用量账本](/zh-cn/api/observability-usage/)

<!-- section-nav:end -->
