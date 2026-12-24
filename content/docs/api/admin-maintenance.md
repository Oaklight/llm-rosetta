---
title: "Maintenance and profiling"
---


## Maintenance

The gateway repairs existing data at startup — after the socket is open, never
before it — and these endpoints report what those repairs did and re-run one of
them on demand.  Nothing here is needed for a normal deployment: the repairs run
themselves at every start, and each one is idempotent, so running it again is
always safe.

### List the maintenance steps

```
GET /admin/api/maintenance
```

Every registry this process has, every step in it, whether it has run, and what
it did.  There are four kinds of registry, and the list says which is which:

| registry | policy | what it is |
| --- | --- | --- |
| `deferred` | `deferred` | the repairs that run after the socket is open; a failure is recorded and survived |
| `request_log` | `mandatory` | the request-log schema's versioned migrations; a failure aborts startup |
| `api_keys` | `mandatory` | the key store's schema, and its usage-bucket backfill; a failure aborts startup |
| `config` | `load_time` | the steps that correct a config document as it is loaded |

A store whose registry has not run yet, and a config that was not loaded through
one, are not listed at all: "no registry" and "a registry that did nothing" are
different answers.

**Response**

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

| Field | Type | Description |
|-------|------|-------------|
| `registries[].name` | `string` | The registry the steps belong to; `deferred` is the post-startup set. |
| `registries[].policy` | `string` | `deferred` (a failure is recorded and survived), `mandatory` (a failure aborts startup) or `load_time` (a failure fails the load). |
| `steps[].store` | `string` | The store the step repairs, as it is on disk (`gateway.db`, `keys.db`), or `config` for a load-time step, whose store is the document itself — the answer to "which one is half-repaired" after a `partial` run, without reading it back out of the step name. |
| `steps[].ran` | `bool` | Whether a result exists yet.  A step that has not run is listed with `ran: false` rather than omitted. |
| `steps[].changed` | `int` | The step's own unit — rows repaired, usually.  `0` means "nothing left to do", which is also what a failed step reports: what it half-did is not a count. |
| `steps[].error` | `string \| null` | Why it failed, when it did. |

**Errors**: none beyond the usual auth.  A step that needs a store this
deployment does not have (an API key backfill with no key store) is not listed.

### Re-run one step

```
POST /admin/api/maintenance/<name>
```

Runs the named step and returns its result in the same shape as one entry of the
list above.  Steps of the two `mandatory` registries and of `deferred` can be
re-run whenever an operator wants: each is idempotent by its own ledger or its
own `WHERE` clause.

**Response**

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

A step that fails still answers `200`, with `ok: false` and the error: the
request was to run the step, and "it failed, here is why" is the answer to it.
The failure is also kept for the next reader of the list above.

**Errors**: 404 (no maintenance step has that name), 409 (the step is a
load-time one — `config.*` — which runs when a config is loaded and never on
demand: the document it would correct is the one a previous load read, and a
caller that wrote the result back would rewrite the config from a stale copy).

### The two older backfill routes

These predate the surface above and are unchanged for callers — same method,
same response — but they now run the same steps:

| Route | Step it runs |
|-------|--------------|
| `POST /admin/api/keys/backfill-last-used` | `api_keys.backfill_last_used` |
| `POST /admin/api/error-dumps/backfill-log-ids` | `error_dumps.backfill_log_ids` |

Both answer `{"updated": <rows>}` and `400` when persistence is not configured.

### In the readiness probe

`GET /health/ready` carries a `maintenance` object beside its `status`, so a
deployment can tell "the repairs are done" from "the startup task finished":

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

`state` is `not_started` before the steps run, `running` while the task is in
flight, `done` when every step succeeded, and `partial` when some failed or did
not run at all.  A failed repair deliberately does **not** turn the probe into a
`503`: these steps can be retried, and refusing traffic over one that failed is
worse than the repair being late.

The probe's payload carries no failure *text*: `/health/ready` is an unguarded
route and an exception string can name a path, a file or a fragment of SQL.
`failed` names the steps; the error text is in the log line the step wrote and
on the authenticated surface above.

---
## Profiling

On-demand deep profiling, built in and always available: the analyzer is the
vendored cProfile-based profiler, so there is nothing to install.  When enabled,
the gateway profiles the next *N* requests and stores the results — formatted
text and a self-contained HTML flamegraph per request.

### Get status

Return the current profiling state.

```
GET /admin/api/profiling/status
```

**Response**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

| Field | Type | Description |
|-------|------|-------------|
| `enabled` | `bool` | Whether profiling is currently active. |
| `remaining` | `int` | Number of requests left to profile. |
| `results_count` | `int` | Number of stored profiling results. |
| `max_results` | `int` | Maximum number of results kept (oldest are trimmed). |

---

### Enable profiling

Enable profiling for the next *N* requests.

```
POST /admin/api/profiling/enable
```

**Request body**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `requests` | `int` | `5` | Number of requests to profile.  Clamped to **1–100**. |

**Response**

```json
{
  "enabled": true,
  "remaining": 10,
  "results_count": 0,
  "max_results": 20
}
```

---

### Disable profiling

Manually disable profiling before the remaining counter reaches zero.

```
POST /admin/api/profiling/disable
```

**Response**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

---

### List results

Return summaries of all stored profiling results (without the full HTML/text
bodies to keep the response compact).

```
GET /admin/api/profiling/results
```

**Response**

```json
{
  "results": [
    {
      "timestamp": "2025-01-15T12:00:00+00:00",
      "request_id": "a1b2c3d4",
      "model": "gpt-6.2-sol",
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

### Get single result

Return a single profiling result by index (0-based).

```
GET /admin/api/profiling/results/<index>
```

| Query param | Type | Default | Description |
|-------------|------|---------|-------------|
| `format` | `"html"` \| `"json"` | `"json"` | `html` returns the interactive flamegraph directly with `text/html` content type. |

**Response (JSON, default)**

Returns the full result object including `html` and `text` fields.

**Response (HTML)**

Returns the flamegraph HTML page directly (content type
`text/html`), suitable for viewing in a browser.

**Errors**: 400 (invalid index), 404 (index out of range).

---

### Download all results

Download all profiling results as a ZIP archive.  Each result is saved as an
HTML flamegraph file named `profile-<index>-<model>-<timestamp>.html`.

```
GET /admin/api/profiling/results/download
```

Returns a `application/zip` response with `Content-Disposition: attachment`.

**Errors**: 404 (no results to download).

---

### Clear results

Delete all stored profiling results.

```
DELETE /admin/api/profiling/results
```

**Response**

```json
{"ok": true}
```

---
