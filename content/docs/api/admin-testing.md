---
title: "Model testing"
---


## Model Testing

The admin API runs model tests asynchronously.  `POST` starts a task,
then poll `GET` for the result.

### Start test

```
POST /admin/api/test
```

**Request body**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `endpoint` | `string` | Yes | Gateway endpoint to call, e.g. `/v1/chat/completions`. |
| `payload` | `object` | Yes | Request body forwarded to the endpoint. |

**Response**

```json
{"task_id": "a1b2c3d4e5f6"}
```

The test request is routed through the gateway itself using an ephemeral
internal token, so it exercises the full proxy pipeline.

---

### Poll test result

```
GET /admin/api/test/<task_id>
```

**Response (pending)**

```json
{"status": "pending"}
```

**Response (completed)**

```json
{
  "status": "done",
  "status_code": 200,
  "body": {"id": "chatcmpl-...", "choices": [...]}
}
```

**Response (error)**

```json
{"status": "error", "error": "Connection refused"}
```

| Status value | Meaning |
|-------------|---------|
| `pending` | Task is still running. |
| `done` | Upstream responded; check `status_code` and `body`. |
| `error` | Exception during the request. |
| `cancelled` | Task was cancelled via `DELETE`. |

Tasks are automatically cleaned up after 5 minutes.

---

### Cancel test

```
DELETE /admin/api/test/<task_id>
```

**Response**

```json
{"ok": true}
```

---
## Common error format

All endpoints use a consistent error envelope:

```json
{"error": "Human-readable error message"}
```

Endpoints that write to disk may return a partial-success response when
the config was saved but the hot-reload failed:

```json
{
  "error": "Config saved but reload failed: ...",
  "saved": true,
  "reloaded": false
}
```
