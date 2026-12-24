---
title: "持久化与保留"
---


## PersistenceManager

基于 SQLite 的请求日志和指标计数器持久化。使用 WAL 日志模式，支持双阈值
保留策略（成功/错误独立修剪）。

```python
pm = PersistenceManager(
    data_dir="/var/data/myproxy",
    success_max=50000,
    error_max=10000,
)
```

### 核心方法

| 方法 | 描述 |
|------|------|
| `insert_log_entries(entries)` | 批量插入请求日志条目 |
| `query_log_entries(...)` | 带分页的过滤查询 |
| `save_metrics(data)` | 持久化指标计数器 |
| `load_metrics()` | 加载已持久化的指标 |
| `count_log_entries()` | 总条目数 |
| `count_success_entries()` | 成功条目数（status < 400） |
| `count_error_entries()` | 错误条目数（status ≥ 400） |
| `db_file_sizes()` | 磁盘文件大小 |
| `insert_dump_body(body_hash, data, orig_bytes)` | 插入压缩的 body 数据，按哈希去重 |
| `insert_error_dump(dump_id, ...)` | 插入错误转储记录并在超出容量时修剪 |
| `query_error_dumps(limit, offset, ...)` | 过滤、分页查询错误转储（最新优先） |
| `get_error_dump(dump_id)` | 按 ID 返回单条错误转储 |
| `get_dump_body(body_hash)` | 按哈希返回压缩的 body 数据 |
| `count_error_dumps()` | 错误转储总条目数 |
| `clear_error_dumps()` | 删除所有错误转储及孤立的 body 数据 |
| `close()` | 提交并关闭数据库 |

### 保留默认值

| 常量 | 默认值 | 描述 |
|------|--------|------|
| `DEFAULT_SUCCESS_MAX` | 50,000 | 最大成功条目数 |
| `DEFAULT_ERROR_MAX` | 10,000 | 最大错误条目数 |

---
## 向后兼容性

所有类仍可从原始 `gateway.admin` 路径导入：

```python
# 以下导入仍然有效（从 observability 重新导出）
from llm_rosetta_gateway.admin.metrics import MetricsCollector
from llm_rosetta_gateway.admin.request_log import RequestLog, RequestLogEntry
from llm_rosetta_gateway.admin.persistence import PersistenceManager
from llm_rosetta_gateway.admin.routes.profiling import ProfilerState
```

遥测模块旧的 `llm_rosetta.observability.*` 路径随 #1161 迁移，已在 0.14.0 移除：导入会抛 `ModuleNotFoundError`。

新代码：遥测从 `llm_rosetta_gateway.observability` 导入，计量从
`llm_rosetta.contracts.usage` 导入。
