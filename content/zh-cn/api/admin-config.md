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

`provider_groups` 携带编译后的分组视图（标签、渠道、状态、凭据来源、模型数量），不含凭据值；文档没有声明分组时为空。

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
  "models": ["gpt-6.2-sol", "gpt-6.2-sol", "o3-mini"]
}
```

**错误**：404（提供方不存在）、502（上游连接或 HTTP 错误）。

ACP 通道会把成功公布过的列表缓存五分钟，并把通道特有的失败放在 `error` 中，附带
可选的 `needs_sign_in` 与 `code`（`discovery_timeout`、`agent_start_failed`、
`agent_refused_session`、`model_option_missing`、`model_option_empty` 或
`discovery_failed`）。发现超时或缺少/空的 `model` 选项是错误，而不是空列表。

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
