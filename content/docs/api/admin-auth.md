---
title: "Authentication and keys"
---


## Authentication

### Check auth requirement

Check whether the admin panel requires a password.

```
GET /admin/api/auth-check
```

**Response**

```json
{"requires_auth": true}
```

| Field | Type | Description |
|-------|------|-------------|
| `requires_auth` | `bool` | `true` when `server.admin_password` is set in the config. |

---

### Login

Validate the admin password and obtain a session token.  Rate-limited to
5 failures per IP; the IP is locked out for 5 minutes after the threshold.

```
POST /admin/api/login
```

**Request body**

```json
{"password": "my-admin-password"}
```

**Success response**

```json
{"ok": true, "token": "<session-token>"}
```

**Error responses**

| Status | Body | Condition |
|--------|------|-----------|
| 400 | `{"error": "Admin password not configured"}` | No `server.admin_password` in config |
| 400 | `{"error": "Invalid JSON body"}` | Malformed request body |
| 401 | `{"error": "Invalid password"}` | Wrong password |
| 429 | `{"error": "Too many failed attempts. Try again in Ns."}` | Rate-limited |

---
## API Key Management

### List keys

Return all gateway API keys with masked values.

```
GET /admin/api/keys
```

**Response**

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

### Create key

Generate a new gateway API key (or register a manually specified one).

```
POST /admin/api/keys
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `label` | `string` | No | Human-readable label. |
| `key` | `string` | No | Manual key value.  If omitted, a random `rsk-<hex>` key is generated. |

**Response**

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
    The full key value is returned **only once** in this response.
    Subsequent `GET /admin/api/keys` calls return masked values.

---

### Update key label

```
PUT /admin/api/keys/<key_id>
```

**Request body**

```json
{"label": "new-label"}
```

**Response**

```json
{"ok": true, "id": "a1b2c3d4", "label": "new-label"}
```

---

### Delete key

```
DELETE /admin/api/keys/<key_id>
```

**Response**

```json
{"ok": true, "deleted": "a1b2c3d4"}
```

---

### Key usage

Per-key token usage over rolling windows (5h / 24h / 7d / 30d).  Usage is
attributed by credential, so renaming a key does not change its stats and
rotating a key starts a fresh bucket.  Keys with no traffic are present and
zero-filled; buckets with no live key are omitted.

!!! note
    The `30d` figure is bounded by log retention: once the success cap
    (`RetentionPolicy.success_max`, default 50 000) prunes older rows, the
    widest window undercounts.

```
GET /admin/api/keys/usage
```

**Response**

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

### Reveal key

Return the unmasked value of a specific API key.  Requires
`server.credential_visible: true`.

```
GET /admin/api/keys/<key_id>/reveal
```

**Response**

```json
{"key": "rsk-0123456789abcdef0123456789abcdef"}
```

**Errors**: 403 (credential visibility disabled), 404 (key not found).

---

### Get internal token

Return the ephemeral internal token used by the admin panel to make test
requests through the gateway.

```
GET /admin/api/internal-token
```

**Response**

```json
{"token": "internal-abc123"}
```

---
