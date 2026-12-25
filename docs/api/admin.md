---
title: Admin API
---

# Admin API 参考

网关在 `/admin/api/` 路径下提供内置 REST API，为
[管理面板](../gateway/admin-panel.md)提供数据支持，也可供脚本或外部工具直接调用。
除特别说明外，所有端点均返回 JSON。

!!! tip "基础路径"
    以下所有端点均相对于网关监听地址，例如
    `http://localhost:8765`。

---

## 认证

### 检查认证要求

检查管理面板是否需要密码。

```
GET /admin/api/auth-check
```

**响应**

```json
{"requires_auth": true}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `requires_auth` | `bool` | 当配置中设置了 `server.admin_password` 时为 `true`。 |

---

### 登录

验证管理员密码并获取会话令牌。每个 IP 最多允许 5 次失败尝试，超过后锁定 5 分钟。

```
POST /admin/api/login
```

**请求体**

```json
{"password": "my-admin-password"}
```

**成功响应**

```json
{"ok": true, "token": "<session-token>"}
```

**错误响应**

| 状态码 | 响应体 | 触发条件 |
|--------|--------|---------|
| 400 | `{"error": "Admin password not configured"}` | 配置中未设置 `server.admin_password` |
| 400 | `{"error": "Invalid JSON body"}` | 请求体格式错误 |
| 401 | `{"error": "Invalid password"}` | 密码错误 |
| 429 | `{"error": "Too many failed attempts. Try again in Ns."}` | 触发速率限制 |

---

## 配置管理

### 获取配置

返回完整的网关配置，API Key 已脱敏。

```
GET /admin/api/config
```

**响应**

```json
{
  "config_path": "/home/user/.local/share/llm-rosetta/config.jsonc",
  "providers": {
    "openai": {
      "api_key": "sk-a***abcd",
      "base_url": "https://api.openai.com/v1",
      "type": "chat_completions"
    }
  },
  "models": {
    "gpt-4o": {
      "provider": "openai",
      "capabilities": ["text", "vision", "tools"]
    }
  },
  "server": {"proxy": "http://proxy:8080"},
  "credential_visible": false,
  "known_provider_types": ["chat_completions", "open_responses", "messages", "google_generate", "google_interactions"],
  "registered_shims": [
    {
      "name": "openai--chat_completions",
      "base": "chat_completions",
      "logo": "https://...",
      "default_base_url": "https://api.openai.com/v1",
      "default_api_key_env": "OPENAI_API_KEY"
    }
  ]
}
```

!!! note "Key 脱敏"
    明文 API Key 会被脱敏显示（`sk-a***abcd`）。环境变量占位符（如
    `${OPENAI_API_KEY}`）保持原样返回。

---

### 添加 / 更新提供方

创建新提供方或更新已有提供方。支持重命名（自动更新关联的模型引用）。

```
PUT /admin/api/config/providers/<name>
```

**请求体**

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `api_key` | `string` | 是* | 提供方 API Key。编辑时可省略或留空以保留原有 Key。 |
| `base_url` | `string` | 是 | 提供方 Base URL。 |
| `type` | `string` | 否 | API 标准或 shim 名称（如 `chat_completions`、`messages`）。 |
| `proxy` | `string` | 否 | 提供方级别的代理 URL。 |
| `rename_from` | `string` | 否 | 重命名时的原名称——旧条目将被删除，模型引用自动更新。 |

**成功响应**

```json
{
  "ok": true,
  "provider": "openai",
  "providers": ["openai", "anthropic"]
}
```

**错误**：400（缺少字段、JSON 格式错误）、404（重命名源不存在）、409（重命名目标已存在）、500（磁盘 / 重载失败）。

---

### 删除提供方

```
DELETE /admin/api/config/providers/<name>?cascade=true
```

| 查询参数 | 类型 | 默认值 | 说明 |
|---------|------|-------|------|
| `cascade` | `"true"` \| `"1"` | — | 同时删除引用该提供方的模型。 |

**成功响应**

```json
{
  "ok": true,
  "deleted": "openai",
  "providers": ["anthropic"],
  "cascade_deleted_models": ["gpt-4o"]
}
```

**错误**：404（提供方不存在）、409（仍有模型引用且未设置 `cascade`）。

---

### 切换提供方状态

启用或禁用提供方，无需删除。

```
POST /admin/api/config/providers/<name>/toggle
```

**响应**

```json
{"ok": true, "provider": "openai", "enabled": false}
```

---

### 添加 / 更新模型

```
PUT /admin/api/config/models/<name>
```

**请求体**

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `provider` | `string` | 是 | 目标提供方名称（必须已存在）。 |
| `capabilities` | `string[]` | 否 | 能力列表。默认为 `["text"]`。 |
| `upstream_model` | `string` | 否 | 上游模型 ID（当与网关侧名称不同时使用）。 |
| `rename_from` | `string` | 否 | 重命名时的原名称。 |

**成功响应**

```json
{
  "ok": true,
  "model": "gpt-4o",
  "provider": "openai",
  "capabilities": ["text", "vision", "tools"],
  "models": {"gpt-4o": "openai"}
}
```

---

### 删除模型

```
DELETE /admin/api/config/models/<name>
```

**响应**

```json
{"ok": true, "deleted": "gpt-4o", "models": {}}
```

---

### 更新服务器设置

目前支持全局代理设置。

```
PUT /admin/api/config/server
```

**请求体**

```json
{"proxy": "http://proxy:8080"}
```

发送空字符串（`""`）可移除代理设置。

**响应**

```json
{"ok": true, "server": {"proxy": "http://proxy:8080"}}
```

---

### 重载配置

从磁盘强制热重载配置，无需重启网关。

```
POST /admin/api/config/reload
```

**响应**

```json
{
  "ok": true,
  "providers": ["openai", "anthropic"],
  "models": {"gpt-4o": "openai"}
}
```

---

### 获取上游模型列表

向提供方的 transport 请求模型目录。HTTP 通道查询上游 `/v1/models` 端点；ACP 通道
打开一次不带 prompt 的会话，读取 agent 会话的 `model` 配置选项，忽略任何列表 URL。

```
GET /admin/api/config/providers/<name>/models
```

**响应**

```json
{
  "provider": "openai",
  "api_standard": "chat_completions",
  "models": ["gpt-4o", "gpt-4o-mini", "o3-mini"]
}
```

**错误**：404（提供方不存在）、502（上游连接或 HTTP 错误）。

ACP 通道会把成功公布过的列表缓存五分钟，并把通道特有的失败放在 `error` 中，附带
可选的 `needs_sign_in` 与 `code`（`discovery_timeout`、`agent_start_failed`、
`agent_refused_session`、`model_option_missing`、`model_option_empty` 或
`discovery_failed`）。

---

### 批量添加模型

一次为指定提供方添加多个模型。

```
POST /admin/api/config/models
```

**请求体**

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `provider` | `string` | 是 | 目标提供方名称。 |
| `models` | `string[]` | 是 | 要添加的模型 ID 列表。 |
| `prefix` | `string` | 否 | 添加到每个模型名称前的前缀。使用前缀时，原始 ID 存储为 `upstream_model`。 |
| `capabilities` | `string[]` | 否 | 所有添加模型的能力列表。默认为 `["text", "vision", "tools"]`。 |

**响应**

```json
{
  "ok": true,
  "added": ["my/gpt-4o", "my/gpt-4o-mini"],
  "skipped": ["my/o3-mini"],
  "models": {"my/gpt-4o": "openai", "my/gpt-4o-mini": "openai"}
}
```

---

### 提供方分组

提供方分组路由编辑的是分组文档，而不是编译后的 `<group>/<channel>` 运行时条目。
编译 id 含有 `/`，因此分组与渠道是两个独立路径参数。所有路由都要求 `providers`
管理权限。

| 方法与路径 | 用途 |
|------------|------|
| `PUT /admin/api/config/provider-groups/<group>` | 创建或更新分组设置（`label`、`logo`、`logo_dark`、`models_path`）；其他键保持不变。 |
| `DELETE /admin/api/config/provider-groups/<group>?cascade=refuse\|trim\|delete` | 删除分组，按策略拒绝或级联处理引用它的通道。 |
| `PUT /admin/api/config/provider-groups/<group>/channels/<channel>` | 创建或更新渠道；`rename_from` 会改写通道并返回 `renamed_lanes`。 |
| `DELETE /admin/api/config/provider-groups/<group>/channels/<channel>` | 删除渠道；拒绝时返回受影响的 `impact`。 |
| `POST /admin/api/config/provider-groups/<group>/channels/<channel>/toggle` | 启用或禁用一个渠道；请求体 `{"enabled": bool}` 直接设置，空请求体则翻转。 |
| `GET /admin/api/config/provider-groups/<group>/channels/<channel>/impact` | 返回渠道删除或重命名会触及的模型通道。 |
| `GET /admin/api/config/provider-groups/<group>/channels/<channel>/models` | 通过共享 transport 路径获取单个渠道的模型列表。 |
| `POST /admin/api/config/provider-groups/<group>/channels/<channel>/test` | 探测单个渠道的 Base URL 与端点。 |
| `POST /admin/api/config/provider-groups/<group>/models/apply` | 应用操作者审核后的合并目录；见下。 |
| `POST /admin/api/config/provider-groups/<group>/alias` | 向一个模型别名显式加入列出的通道（`model`、`lanes`、可选 `capabilities`）；已存在的通道跳过，什么都没加入时返回 `409`。 |
| `GET /admin/api/config/provider-groups/presets` | 列出已安装 shim 树声明的提供方分组预设。 |
| `POST /admin/api/config/provider-groups/presets/<vendor>/register` | 把某个提供方预设注册为分组或单个提供方。 |

**应用合并目录。**

```
POST /admin/api/config/provider-groups/<group>/models/apply
```

**请求体**

```json
{
  "models": [
    {
      "name": "claude-sonnet",
      "lanes": [{"channel": "claude", "upstream_model": "claude-sonnet-4-5"}],
      "capabilities": ["text", "tools"]
    }
  ]
}
```

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `models` | `array` | 是 | 非空的选中行列表。 |
| `models[].name` | `string` | 是 | 别名名称（请求内唯一）。 |
| `models[].lanes` | `array` | 是 | 非空的 `{channel, upstream_model}` 通道列表；同一渠道不能以相同的上游模型重复出现。 |
| `models[].capabilities` | `string[]` | 否 | 新模型的能力；已有模型设置保持不变。 |

**响应**

```json
{
  "ok": true,
  "group": "argo",
  "added": [{"model": "claude-sonnet", "channel": "claude", "upstream_model": "claude-sonnet-4-5"}],
  "skipped": [],
  "created_models": ["claude-sonnet"],
  "models": ["claude-sonnet"]
}
```

服务端在第一次写入前校验所有行与渠道。未知渠道或模型返回 `404`；已禁用的渠道返回
`409`；非对话模型目标或畸形行返回 `400`；若请求的所有通道都已配置，则返回 `409`，
`added: []` 并列出 `skipped` 通道。

---

### 查看提供方 API Key

返回提供方未脱敏的 API Key。仅在配置中 `server.credential_visible` 为 `true`
时可用。

```
GET /admin/api/config/providers/<name>/key
```

**响应**

```json
{"api_key": "sk-abc123..."}
```

**错误**：403（凭证可见性已禁用）、404（提供方不存在）。

---

## API Key 管理 { #api-key-management }

### 列出所有 Key

返回所有网关 API Key（值已脱敏）。

```
GET /admin/api/keys
```

**响应**

```json
{
  "keys": [
    {
      "id": "a1b2c3d4",
      "key": "rsk-***abcd",
      "label": "production",
      "created": "2025-01-15T10:30:00+00:00"
    }
  ]
}
```



---

### 创建 Key

生成新的网关 API Key（或注册手动指定的 Key）。

```
POST /admin/api/keys
```

**请求体**

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `label` | `string` | 否 | 可读标签。 |
| `key` | `string` | 否 | 手动指定的 Key 值。省略时自动生成 `rsk-<hex>` 格式的随机 Key。 |

**响应**

```json
{
  "ok": true,
  "key": {
    "id": "e5f6a7b8",
    "key": "rsk-0123456789abcdef0123456789abcdef",
    "label": "staging",
    "created": "2025-01-15T12:00:00+00:00"
  }
}
```

!!! warning
    完整 Key 值**仅在此响应中返回一次**。后续 `GET /admin/api/keys`
    调用返回的是脱敏值。

---

### 更新 Key 标签

```
PUT /admin/api/keys/<key_id>
```

**请求体**

```json
{"label": "new-label"}
```

**响应**

```json
{"ok": true, "id": "a1b2c3d4", "label": "new-label"}
```

---

### 删除 Key

```
DELETE /admin/api/keys/<key_id>
```

**响应**

```json
{"ok": true, "deleted": "a1b2c3d4"}
```

---

### Key 用量

按滚动窗口（5h / 24h / 7d / 30d）返回每个 Key 的令牌用量。归属按凭证计算，
因此重命名 Key 不影响其统计，而轮换 Key 会启用一个新的 bucket。没有流量的
Key 也会出现并填零；没有对应存活 Key 的 bucket 会被省略。

!!! note
    `30d` 数值受日志保留策略约束：一旦成功记录上限
    （`RetentionPolicy.success_max`，默认 50 000）触发、旧行被清理，
    最宽的窗口就会少算。

```
GET /admin/api/keys/usage
```

**响应**

```json
{
  "windows": ["5h", "24h", "7d", "30d"],
  "keys": {
    "a1b2c3d4": {
      "label": "production",
      "windows": {
        "5h": {
          "request_count": 412,
          "input_tokens": 1200000,
          "output_tokens": 340000,
          "total_tokens": 1600000,
          "cache_read_tokens": 0,
          "cache_creation_tokens": 0,
          "reasoning_tokens": 0
        },
        "24h": {"...": "..."},
        "7d": {"...": "..."},
        "30d": {"...": "..."}
      }
    }
  }
}
```

---

### 查看 Key 明文

返回指定 API Key 的未脱敏值。需要 `server.credential_visible: true`。

```
GET /admin/api/keys/<key_id>/reveal
```

**响应**

```json
{"key": "rsk-0123456789abcdef0123456789abcdef"}
```

**错误**：403（凭证可见性已禁用）、404（Key 不存在）。

---

### 获取内部令牌

返回管理面板用于测试请求的临时内部令牌。

```
GET /admin/api/internal-token
```

**响应**

```json
{"token": "internal-abc123"}
```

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
  "by_model": {"gpt-4o": 800, "claude-sonnet-4-20250514": 434},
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

当 `server.prefix_cache` 启用时，快照还会携带 `prefix_cache`：进程生命周期计数 `hit`、`miss`、`skip`、`refused`、`error`、`evict`、`msgs_reused`、`bytes`、`sessions`、`max_bytes` 与 `idle_ttl_s`（不持久化）。

---

### 请求日志

返回分页、可过滤的请求日志条目（最新优先）。

```
GET /admin/api/requests?limit=50&offset=0&model=gpt-4o&provider=openai&status=ok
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
      "model": "gpt-4o",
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

## 维护 { #maintenance }

网关在启动时修复既有数据——在 socket 打开**之后**、绝不阻塞启动——本组端点
用来查看这些修复做了什么，并按需重跑其中一步。正常部署不需要它们：修复每次
启动都会自己跑，且每一步都是幂等的，因此任何时候重跑都安全。

### 列出维护步骤

```
GET /admin/api/maintenance
```

列出本进程拥有的所有 registry、每个 registry 里的每一步、是否跑过、以及跑了什么。
registry 有四种，列表会标明各自是哪一种：

| registry | policy | 是什么 |
| --- | --- | --- |
| `deferred` | `deferred` | socket 打开后跑的修复；失败被记录并继续 |
| `request_log` | `mandatory` | 请求日志 schema 的版本化迁移；失败则中止启动 |
| `api_keys` | `mandatory` | key store 的 schema 及其 usage bucket 回填；失败则中止启动 |
| `config` | `load_time` | 加载配置文档时纠正它的步骤 |

尚未由 registry 打开过的存储、以及不是经由 registry 加载的配置，不会出现在列表里：
"没有 registry"与"有一个什么都没做的 registry"是两个不同的答案。

**响应**

```json
{
  "registries": [
    {
      "name": "deferred",
      "policy": "deferred",
      "steps": [
        {
          "name": "request_log.backfill_provider_names",
          "description": "name the provider on rows written before the column existed",
          "store": "gateway.db",
          "ran": true,
          "ok": true,
          "changed": 128,
          "seconds": 0.041,
          "error": null
        },
        {
          "name": "request_log.backfill_total_tokens",
          "description": "repair totals written while cache tokens were excluded",
          "store": "gateway.db",
          "ran": true,
          "ok": false,
          "changed": 0,
          "seconds": 0.002,
          "error": "OperationalError: database is locked"
        }
      ]
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `registries[].name` | `string` | 这些步骤所属的 registry；`deferred` 是启动后那一组。 |
| `registries[].policy` | `string` | `deferred`（失败被记录并继续）、`mandatory`（失败则中止启动）或 `load_time`（失败则这次加载失败）。 |
| `steps[].store` | `string` | 该步骤修复的存储，按它在磁盘上的名字（`gateway.db`、`keys.db`）；load-time 步骤则是 `config`，它的存储就是文档本身——一次 `partial` 运行之后"哪一个修了一半"的答案，不必从步骤名里反推。 |
| `steps[].ran` | `bool` | 是否已有结果。尚未跑过的步骤以 `ran: false` 列出，而不是被省略。 |
| `steps[].changed` | `int` | 该步骤自己的计量单位——通常是修好的行数。`0` 表示"没有可做的了"，失败的步骤同样报 0：它做了一半的量不算数。 |
| `steps[].error` | `string \| null` | 失败原因（若有）。 |

**错误**：除常规鉴权外没有。本部署没有对应存储的步骤（例如没有 key store 时的
API key 回填）不会出现在列表里。

### 重跑单个步骤

```
POST /admin/api/maintenance/<name>
```

跑指定名字的步骤，返回与上面列表条目同形状的结果。两个 `mandatory` registry
与 `deferred` 的步骤都可以随时重跑：每一步要么有自己的账本，要么有自己的
`WHERE` 子句，因此都是幂等的。

**响应**

```json
{
  "name": "request_log.backfill_total_tokens",
  "store": "gateway.db",
  "ok": true,
  "changed": 42,
  "seconds": 0.318,
  "error": null
}
```

步骤失败时仍返回 `200`，`ok: false` 并带上错误：这次的请求是"跑这一步"，
而"它失败了，原因是这个"就是对它的回答。该失败同样会留给之后查看上面列表的
人。

**错误**：404（没有这个维护步骤）；409（该步骤是 load-time 的——`config.*`——
它只在加载配置时运行、绝不按需运行：它会去纠正的文档是上一次加载读到的那份，
而把结果写回的调用方会据此重写配置）。

### 两个更早的回填路由

它们早于上面这套界面，对调用方保持不变——同样的方法、同样的响应——但现在跑的
是同一些步骤：

| 路由 | 它跑的步骤 |
|------|-----------|
| `POST /admin/api/keys/backfill-last-used` | `api_keys.backfill_last_used` |
| `POST /admin/api/error-dumps/backfill-log-ids` | `error_dumps.backfill_log_ids` |

两者都返回 `{"updated": <行数>}`，未配置持久化时返回 `400`。

### 在就绪探针里

`GET /health/ready` 在 `status` 旁边带一个 `maintenance` 对象，使部署能区分
"修复都完成了"与"启动任务结束了"：

```json
{
  "status": "ready",
  "maintenance": {
    "state": "partial",
    "registry": "deferred",
    "failed": ["request_log.backfill_total_tokens"],
    "steps": [{"name": "request_log.backfill_provider_names", "store": "gateway.db", "ok": true, "changed": 128, "seconds": 0.041}]
  }
}
```

`state` 在步骤跑之前是 `not_started`，任务进行中是 `running`，全部成功是
`done`，有失败则是 `partial`——有步骤压根没跑也算 `partial`。失败的一次修复
**故意**不会把探针变成 `503`：这些步骤可以重试，为一次失败的修复挡住流量，
比修复晚一点更糟。

探针的响应里**不含失败文本**：`/health/ready` 是不设防的路由，而异常字符串
可能带出路径、文件名或一段 SQL。`failed` 给出步骤名；错误原文在步骤自己写的
日志行里，以及上面那个需要鉴权的接口里。

---

## 性能分析 { #profiling }

按需的深度性能分析，内置、开箱即用：分析器是随包提供的 cProfile 实现，不需要安装任何东西。
启用后，网关会对接下来的 *N* 个请求进行性能分析，并保存每次请求的结果 —— 格式化文本与一份
自包含的 HTML 火焰图。

### 获取状态

返回当前的性能分析状态。

```
GET /admin/api/profiling/status
```

**响应**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `enabled` | `bool` | 性能分析是否已启用。 |
| `remaining` | `int` | 剩余待分析的请求数。 |
| `results_count` | `int` | 已存储的分析结果数量。 |
| `max_results` | `int` | 保留的最大结果数（超出时裁剪最旧的）。 |

---

### 启用性能分析

为接下来的 *N* 个请求启用性能分析。

```
POST /admin/api/profiling/enable
```

**请求体**

| 字段 | 类型 | 默认值 | 说明 |
|------|------|-------|------|
| `requests` | `int` | `5` | 要分析的请求数。取值范围 **1–100**。 |

**响应**

```json
{
  "enabled": true,
  "remaining": 10,
  "results_count": 0,
  "max_results": 20
}
```

---

### 禁用性能分析

在剩余计数归零之前手动禁用性能分析。

```
POST /admin/api/profiling/disable
```

**响应**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

---

### 列出分析结果

返回所有已存储分析结果的摘要（不含完整的 HTML/text 内容以保持响应紧凑）。

```
GET /admin/api/profiling/results
```

**响应**

```json
{
  "results": [
    {
      "timestamp": "2025-01-15T12:00:00+00:00",
      "request_id": "a1b2c3d4",
      "model": "gpt-4o",
      "source": "chat_completions",
      "target": "openai",
      "is_stream": false,
      "duration_ms": 1234.56
    }
  ],
  "total": 1
}
```

---

### 获取单个结果

按索引（从 0 开始）返回单个分析结果。

```
GET /admin/api/profiling/results/<index>
```

| 查询参数 | 类型 | 默认值 | 说明 |
|---------|------|-------|------|
| `format` | `"html"` \| `"json"` | `"json"` | `html` 直接返回交互式火焰图，Content-Type 为 `text/html`。 |

**响应（JSON，默认）**

返回完整结果对象，包含 `html` 和 `text` 字段。

**响应（HTML）**

直接返回火焰图 HTML 页面（Content-Type 为 `text/html`），可在浏览器中查看。

**错误**：400（无效索引）、404（索引超出范围）。

---

### 下载全部结果

将所有分析结果下载为 ZIP 压缩包。每个结果保存为 HTML 火焰图文件，
命名格式为 `profile-<index>-<model>-<timestamp>.html`。

```
GET /admin/api/profiling/results/download
```

返回 `application/zip` 响应，带 `Content-Disposition: attachment` 头。

**错误**：404（无结果可下载）。

---

### 清除分析结果

删除所有已存储的分析结果。

```
DELETE /admin/api/profiling/results
```

**响应**

```json
{"ok": true}
```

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
      "model": "gpt-4o",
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
  "model": "gpt-4o",
  "provider": "openai",
  "error_phase": "upstream",
  "error_message": "Connection refused",
  "status_code": 502,
  "body_hash": "abc123...",
  "request_body": {"model": "gpt-4o", "messages": [...]},
  "converted_body_hash": "def456...",
  "converted_body": {"model": "gpt-4o", "messages": [...]}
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

## 模型测试

Admin API 以异步方式执行模型测试。`POST` 启动任务后，通过 `GET` 轮询结果。

### 启动测试

```
POST /admin/api/test
```

**请求体**

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `endpoint` | `string` | 是 | 要调用的网关端点，如 `/v1/chat/completions`。 |
| `payload` | `object` | 是 | 转发到端点的请求体。 |

**响应**

```json
{"task_id": "a1b2c3d4e5f6"}
```

测试请求通过网关自身路由，使用临时内部令牌，因此会经过完整的代理管道。

---

### 轮询测试结果

```
GET /admin/api/test/<task_id>
```

**响应（进行中）**

```json
{"status": "pending"}
```

**响应（已完成）**

```json
{
  "status": "done",
  "status_code": 200,
  "body": {"id": "chatcmpl-...", "choices": [...]}
}
```

**响应（出错）**

```json
{"status": "error", "error": "Connection refused"}
```

| 状态值 | 含义 |
|--------|------|
| `pending` | 任务仍在执行中。 |
| `done` | 上游已响应；检查 `status_code` 和 `body`。 |
| `error` | 请求过程中发生异常。 |
| `cancelled` | 任务已通过 `DELETE` 取消。 |

任务在 5 分钟后自动清理。

---

### 取消测试

```
DELETE /admin/api/test/<task_id>
```

**响应**

```json
{"ok": true}
```

---

## 通用错误格式

所有端点使用一致的错误信封：

```json
{"error": "可读的错误信息"}
```

写入磁盘的端点在配置保存成功但热重载失败时，可能返回部分成功响应：

```json
{
  "error": "Config saved but reload failed: ...",
  "saved": true,
  "reloaded": false
}
```
