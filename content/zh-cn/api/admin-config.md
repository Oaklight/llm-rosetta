---
title: "配置 API"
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
    "gpt-6.2-sol": {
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
  "cascade_deleted_models": ["gpt-6.2-sol"]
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
  "model": "gpt-6.2-sol",
  "provider": "openai",
  "capabilities": ["text", "vision", "tools"],
  "models": {"gpt-6.2-sol": "openai"}
}
```

---

### 删除模型

```
DELETE /admin/api/config/models/<name>
```

**响应**

```json
{"ok": true, "deleted": "gpt-6.2-sol", "models": {}}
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
  "models": {"gpt-6.2-sol": "openai"}
}
```

---

### 获取上游模型列表

查询提供方的 `/v1/models` 端点以发现可用模型。

```
GET /admin/api/config/providers/<name>/models
```

**响应**

```json
{
  "provider": "openai",
  "api_standard": "chat_completions",
  "models": ["gpt-6.2-sol", "gpt-6.2-sol", "o3-mini"]
}
```

**错误**：404（提供方不存在）、502（上游连接或 HTTP 错误）。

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
  "added": ["my/gpt-6.2-sol", "my/gpt-6.2-sol"],
  "skipped": ["my/o3-mini"],
  "models": {"my/gpt-6.2-sol": "openai", "my/gpt-6.2-sol": "openai"}
}
```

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
