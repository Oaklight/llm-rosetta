---
title: "指标与性能分析"
---


## MetricsCollector

轻量级进程内指标收集器。所有数据结构均为纯 Python 对象——无框架依赖。
专为单线程 asyncio 事件循环设计（无需锁）。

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

### 核心方法

| 方法 | 描述 |
|------|------|
| `record_request(...)` | 记录已完成的代理请求 |
| `snapshot(series_seconds)` | 返回可 JSON 序列化的指标快照 |
| `export_counters()` | 返回用于持久化的计数器（不含时间序列） |
| `load_counters(data)` | 从导出的字典恢复计数器 |
| `rebuild_counters(rows)` | 从请求日志行重建所有计数器 |
| `provider_health_snapshot()` | 按提供方的健康状态 |
| `any_critical_provider()` | 任一提供方处于严重不健康状态时返回 True |

---
## ProfilerState

管理按需的请求级性能分析会话，每个会话都由内置的 cProfile 分析器（`DeepProfiler`，
无额外依赖）实现。与框架无关的数据层——将 `ProfilerState` 接入 Web 框架的路由处理器
由消费者实现。

```python
state = ProfilerState(max_results=20)
state.enable(requests=5)

if state.should_profile():
    profiler = state.create_profiler()
    profiler.start()
    # ... 执行工作 ...
    profiler.stop()
    state.store_result(profiler, model="gpt-6.2-sol", duration_ms=150.0)
```

### 核心方法

| 方法 | 描述 |
|------|------|
| `enable(requests)` | 为接下来的 N 个请求启用分析 |
| `disable()` | 手动禁用 |
| `should_profile()` | 检查并消费一个分析配额 |
| `create_profiler()` | 创建 `DeepProfiler` 实例 |
| `store_result(profiler, ...)` | 存储分析结果 |
| `status()` | 当前分析状态字典 |
| `clear_results()` | 移除所有已存储的结果 |

---
