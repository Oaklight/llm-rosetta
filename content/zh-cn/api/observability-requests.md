---
title: "请求记录"
---


## RequestLogEntry

表示单条已记录代理请求的冻结数据类。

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

### 字段

| 字段 | 类型 | 描述 |
|------|------|------|
| `id` | `str` | 自动生成的 UUID hex |
| `timestamp` | `str` | ISO 8601 时间戳 |
| `model` | `str` | 模型名称 |
| `source_provider` | `str` | 源 API 格式 |
| `target_provider` | `str` | 目标 API 格式 |
| `is_stream` | `bool` | 是否使用流式传输 |
| `status_code` | `int` | HTTP 状态码 |
| `duration_ms` | `float` | 请求耗时（毫秒） |
| `error_detail` | `str \| None` | 错误信息（如有） |
| `api_key_label` | `str \| None` | API 密钥标签 |
| `target_provider_name` | `str \| None` | 提供方显示名称 |
| `client_ip` | `str \| None` | 客户端 IP 地址，按 `server.trusted_proxies` 解析（未列出代理时就是 TCP 对端） |
| `peer_ip` | `str \| None` | TCP 对端地址，按套接字所见记录，仅供审计 |
| `forwarded_for` | `str \| None` | 收到的 `X-Forwarded-For` 原文，截断到 500 个字符。仅供审计：它是发送方写的内容，无论可信与否 |
| `profile` | `dict \| None` | 性能分析数据 |
| `request_id` | `str \| None` | `X-Request-Id` 中返回的 id，客户端看到的 id 因此能对应到一行 |

---
## RequestLog

支持可选 SQLite 持久化的代理请求日志。当提供 `PersistenceManager` 时委托给
SQLite，否则回退到内存环形缓冲区。

```python
# 仅内存
log = RequestLog(max_entries=500)

# 带持久化
persistence = PersistenceManager("/var/data/myproxy")
log = RequestLog(persistence=persistence)

log.add(entry)
entries, total = log.get_entries(limit=50, status="error")
```

### 核心方法

| 方法 | 描述 |
|------|------|
| `add(entry)` | 记录请求日志条目 |
| `get_entries(...)` | 分页、过滤查询（最新优先） |
| `get_entry(entry_id)` | 按 ID 查询单条 |
| `get_api_key_labels()` | 去重的 API 密钥标签 |
| `update_profile(entry_id, data)` | 合并性能分析数据到现有条目 |
| `clear()` | 删除所有条目 |

---
