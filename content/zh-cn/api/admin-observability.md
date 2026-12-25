---
title: "可观测性与错误"
---


## 可观测性

### 指标快照

返回实时网关指标，包括计数器、分类统计和滚动时间序列。

```
GET /admin/api/metrics?seconds=60
```

| 查询参数 | 类型 | 默认值 | 范围 | 说明 |
|---------|------|-------|------|------|
| `seconds` | `int` | `60` | 1–300 | 时间序列窗口长度。 |

**响应**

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

| 时间序列字段 | 说明 |
|-------------|------|
| `t` | 负偏移秒数（如 `-59` 表示 59 秒前）。 |
| `count` | 该秒内的请求数。 |
| `avg_ms` | 平均延迟（毫秒）。 |
| `errors` | 错误响应数（状态码 >= 400）。 |

当 `server.prefix_cache` 启用时，快照还会携带 `prefix_cache`：进程生命周期计数 `hit`、`miss`、`skip`、`refused`、`error`、`evict`、`msgs_reused`、`bytes`、`sessions`、`max_bytes` 与 `idle_ttl_s`（不持久化）。见[运行时配置](../gateway/configuration-runtime/#prefix-cache)。

---

### 请求日志

返回分页、可过滤的请求日志条目（最新优先）。

```
GET /admin/api/requests?limit=50&offset=0&model=gpt-6.2-sol&provider=openai&status=ok
```

| 查询参数 | 类型 | 默认值 | 说明 |
|---------|------|-------|------|
| `limit` | `int` | `50` | 每页条数。会被钳制到 1–500（负值绝不能到达 SQLite——在那里 `LIMIT -1` 表示不设上限）；非整数返回 `400`。 |
| `offset` | `int` | `0` | 跳过的条目数。负值会被钳制为 0；非整数返回 `400`。 |
| `model` | `string` | — | 按模型名称过滤。 |
| `provider` | `string` | — | 按目标提供方过滤。 |
| `status` | `"ok"` \| `"error"` | — | `ok` = 2xx/3xx，`error` = 4xx/5xx。 |
| `api_key_label` | `string` | — | 按 API 密钥标签过滤。 |
| `since` | ISO 8601 | — | 条目时间戳的下界（含）。必须带显式 UTC 偏移（或 `Z`）；不带偏移的时间戳返回 `400`。 |
| `until` | ISO 8601 | — | 条目时间戳的上界（**不含**），相邻时间窗不会重复计入边界时刻。接受 `Z` 或显式偏移；无法解析或不带偏移的值返回 `400`。 |

**响应**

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

### 清除请求日志

```
DELETE /admin/api/requests
```

**响应**

```json
{"ok": true}
```

---

### 网络诊断

通过网关配置的代理（如有）执行 IP 地理定位和 Google 连通性检查。

```
GET /admin/api/diagnostics/network
```

**响应**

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

`proxy` 字段仅在配置了全局代理时出现。
每个子对象在失败时返回 `"ok": false` 和 `"error"` 消息。

---

### 重建指标

从持久化的请求日志重建所有指标计数器。适用于修复计数器 bug 后或内存中的计数器与
实际日志数据不一致的情况。

```
POST /admin/api/metrics/rebuild
```

**响应**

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

| 字段 | 类型 | 说明 |
|------|------|------|
| `rebuilt_from` | `int` | 用于重建计数器的日志条目数。 |
| `counters` | `object` | 重建后的计数器值（已立即持久化）。 |

**错误**：400（未配置持久化——网关以纯内存模式运行）。

---
## 错误转储

当网关在请求处理过程中遇到错误时，可以持久化详细的诊断转储，包括原始请求体、
转换后的请求体、错误详情和计时信息。错误转储功能需要配置持久化。

### 列出错误转储

返回分页、可过滤的错误转储条目（最新优先）。

```
GET /admin/api/error-dumps?limit=50&offset=0
```

| 查询参数 | 类型 | 默认值 | 说明 |
|---------|------|-------|------|
| `limit` | `int` | `50` | 每页条数。会被钳制到 1–500；非整数返回 `400`。 |
| `offset` | `int` | `0` | 跳过的条目数。负值会被钳制为 0；非整数返回 `400`。 |
| `model` | `string` | — | 按模型名称过滤。 |
| `error_phase` | `string` | — | 按错误发生阶段过滤。 |
| `provider` | `string` | — | 按目标提供方过滤。 |

**响应**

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

**错误**：400（未配置持久化）。

---

### 获取错误转储详情

返回单个错误转储，包含解压后的请求体和转换后的请求体。

```
GET /admin/api/error-dumps/<dump_id>
```

**响应**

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

`request_body` 和 `converted_body` 字段为解压后的 JSON 对象。
如果解压失败或未存储请求体，这些字段为 `null`。

**错误**：400（未配置持久化）、404（转储不存在）。

---

### 下载请求体

下载错误转储的原始解压请求体 JSON 文件。

```
GET /admin/api/error-dumps/<dump_id>/body
```

返回 `application/json` 响应，带
`Content-Disposition: attachment; filename="error-dump-<dump_id>.json"` 头。

**错误**：400（未配置持久化）、404（转储不存在或未存储请求体）。

---

### 清除错误转储

删除所有已存储的错误转储。

```
DELETE /admin/api/error-dumps
```

**响应**

```json
{"ok": true}
```

**错误**：400（未配置持久化）。

---
