---
title: "Configuration API"
---


## Configuration

### Get config

Return the full gateway configuration with masked API keys.

```
GET /admin/api/config
```

**Response**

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

!!! note "Key masking"
    Literal API keys are masked (`sk-a***abcd`).  Environment variable
    placeholders like `${OPENAI_API_KEY}` are returned as-is.

---

### Add / update provider

Create a new provider or update an existing one.  Supports renaming
(with automatic model reference updates).

```
PUT /admin/api/config/providers/<name>
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `api_key` | `string` | Yes* | Provider API key.  Omit or send empty to keep the existing key when editing. |
| `base_url` | `string` | Yes | Provider base URL. |
| `type` | `string` | No | API standard or shim name (e.g. `chat_completions`, `messages`). |
| `proxy` | `string` | No | Per-provider proxy URL. |
| `rename_from` | `string` | No | Original name when renaming — old entry is removed and model refs updated. |

**Success response**

```json
{
  "ok": true,
  "provider": "openai",
  "providers": ["openai", "anthropic"]
}
```

**Errors**: 400 (missing fields, invalid JSON), 404 (rename source not found), 409 (rename target exists), 500 (disk / reload failure).

---

### Delete provider

```
DELETE /admin/api/config/providers/<name>?cascade=true
```

| Query param | Type | Default | Description |
|-------------|------|---------|-------------|
| `cascade` | `"true"` \| `"1"` | — | Also delete models that reference this provider. |

**Success response**

```json
{
  "ok": true,
  "deleted": "openai",
  "providers": ["anthropic"],
  "cascade_deleted_models": ["gpt-6.2-sol"]
}
```

**Errors**: 404 (not found), 409 (models still reference this provider and `cascade` not set).

---

### Toggle provider

Enable or disable a provider without removing it.

```
POST /admin/api/config/providers/<name>/toggle
```

**Response**

```json
{"ok": true, "provider": "openai", "enabled": false}
```

---

### Add / update model

```
PUT /admin/api/config/models/<name>
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `provider` | `string` | Yes | Target provider name (must exist). |
| `capabilities` | `string[]` | No | List of capabilities.  Defaults to `["text"]`. |
| `upstream_model` | `string` | No | Upstream model ID if different from the gateway-facing name. |
| `rename_from` | `string` | No | Original name when renaming. |

**Success response**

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

### Delete model

```
DELETE /admin/api/config/models/<name>
```

**Response**

```json
{"ok": true, "deleted": "gpt-6.2-sol", "models": {}}
```

---

### Update server settings

Currently supports the global proxy setting.

```
PUT /admin/api/config/server
```

**Request body**

```json
{"proxy": "http://proxy:8080"}
```

Send an empty string (`""`) to remove the proxy.

**Response**

```json
{"ok": true, "server": {"proxy": "http://proxy:8080"}}
```

---

### Reload config

Force a hot-reload of the config from disk, without restarting the gateway.

```
POST /admin/api/config/reload
```

**Response**

```json
{
  "ok": true,
  "providers": ["openai", "anthropic"],
  "models": {"gpt-6.2-sol": "openai"}
}
```

---

### Fetch upstream models

Query a provider's `/v1/models` endpoint to discover available models.

```
GET /admin/api/config/providers/<name>/models
```

**Response**

```json
{
  "provider": "openai",
  "api_standard": "chat_completions",
  "models": ["gpt-6.2-sol", "gpt-6.2-sol", "o3-mini"]
}
```

**Errors**: 404 (provider not found), 502 (upstream connection or HTTP error).

---

### Bulk-add models

Add multiple models for a provider in a single call.

```
POST /admin/api/config/models
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `provider` | `string` | Yes | Target provider name. |
| `models` | `string[]` | Yes | List of model IDs to add. |
| `prefix` | `string` | No | Prefix prepended to each model name.  When used, the original ID is stored as `upstream_model`. |
| `capabilities` | `string[]` | No | Capabilities for all added models.  Defaults to `["text", "vision", "tools"]`. |

**Response**

```json
{
  "ok": true,
  "added": ["my/gpt-6.2-sol", "my/gpt-6.2-sol"],
  "skipped": ["my/o3-mini"],
  "models": {"my/gpt-6.2-sol": "openai", "my/gpt-6.2-sol": "openai"}
}
```

---

### Reveal provider API key

Return the unmasked API key for a provider.  Only available when
`server.credential_visible` is `true` in the config.

```
GET /admin/api/config/providers/<name>/key
```

**Response**

```json
{"api_key": "sk-abc123..."}
```

**Errors**: 403 (credential visibility disabled), 404 (provider not found).

---
