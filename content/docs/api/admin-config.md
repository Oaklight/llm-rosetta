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

`provider_groups` carries the compiled group view (labels, channels, status,
credential source, model count) without credential values; it is empty when the
document declares no groups.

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

Ask the provider's transport for its model catalogue. An HTTP lane queries the
upstream `/v1/models` endpoint; an ACP lane opens a prompt-free session and
reads the agent session's `model` config option, ignoring any listing URL.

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

An ACP lane caches a successful advertised list for five minutes and reports
lane-specific failures in `error` with optional `needs_sign_in` and `code`
(`discovery_timeout`, `agent_start_failed`, `agent_refused_session`,
`model_option_missing`, `model_option_empty` or `discovery_failed`). A
discovery timeout or a missing/empty `model` option is an error, not an empty
list.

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

### Provider groups

Provider-group routes edit the grouped document, never the compiled
`<group>/<channel>` runtime entries. The group and channel are separate path
parameters because a compiled id contains `/`. All routes require the
`providers` admin permission.

| Method and path | Purpose |
|-----------------|---------|
| `PUT /admin/api/config/provider-groups/<group>` | Create or update group settings (`label`, `logo`, `logo_dark`, `models_path`); other keys are kept. |
| `DELETE /admin/api/config/provider-groups/<group>?cascade=refuse\|trim\|delete` | Remove a group, refusing or cascading lanes that name it. |
| `PUT /admin/api/config/provider-groups/<group>/channels/<channel>` | Create or update a channel; `rename_from` rewrites lanes and returns `renamed_lanes`. |
| `DELETE /admin/api/config/provider-groups/<group>/channels/<channel>` | Remove a channel; the refusal reports the affected `impact`. |
| `POST /admin/api/config/provider-groups/<group>/channels/<channel>/toggle` | Enable or disable one channel; body `{"enabled": bool}` sets it, empty body flips it. |
| `GET /admin/api/config/provider-groups/<group>/channels/<channel>/impact` | Return the model lanes a channel removal or rename touches. |
| `GET /admin/api/config/provider-groups/<group>/channels/<channel>/models` | Fetch one channel's model list through the shared transport path. |
| `POST /admin/api/config/provider-groups/<group>/channels/<channel>/test` | Probe one channel's base URL and endpoints. |
| `POST /admin/api/config/provider-groups/<group>/models/apply` | Apply an operator-reviewed merged catalogue; see below. |
| `POST /admin/api/config/provider-groups/<group>/alias` | Add explicitly listed lanes to one model alias (`model`, `lanes`, optional `capabilities`); existing lanes are skipped and nothing added returns `409`. |
| `GET /admin/api/config/provider-groups/presets` | List vendor group presets declared by installed shim trees. |
| `POST /admin/api/config/provider-groups/presets/<vendor>/register` | Register one vendor preset as a group or a single provider. |

**Apply a merged catalogue.**

```
POST /admin/api/config/provider-groups/<group>/models/apply
```

**Request body**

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

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `models` | `array` | Yes | Non-empty list of selected rows. |
| `models[].name` | `string` | Yes | Alias name (unique within the request). |
| `models[].lanes` | `array` | Yes | Non-empty list of `{channel, upstream_model}` lanes; the same channel may not appear twice with the same upstream model. |
| `models[].capabilities` | `string[]` | No | Capabilities for a new model; existing model settings are preserved. |

**Response**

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

Every row and channel is validated before the first write. Unknown channels or
models return `404`; a disabled channel returns `409`; a non-chat model target
or malformed row returns `400`; a request whose requested lanes are all already
configured returns `409` with `added: []` and the `skipped` lanes.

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
