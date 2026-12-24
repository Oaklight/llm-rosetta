---
title: "Dashboard and observability"
---


## Dashboard

The **Dashboard** is the landing section and reports live traffic.

![Dashboard](/assets/en/gateway/images/admin-dashboard.png)

**Summary cards** — Total Requests, Error Rate, Active Streams, Uptime and Tokens (24h), the last with a link to its breakdown.

**Rolling charts** — Throughput (req/s) and Latency (ms) over the last 60 seconds. With no traffic they say "No data yet" rather than drawing a flat line.

**Requests histogram** — the request log folded into buckets, with a **5h** / **24h** toggle. Success stacks on the baseline and errors cap the bar, so the height stays the request count and red only ever means errors; hovering a bucket breaks it down.

**Token usage** — clicking a token count opens a modal with prompt / completion / total, cache creation and cache read (Anthropic-style providers), reasoning tokens, and the rolling 24-hour figures.

**Per-Provider Breakdown** — requests grouped by target provider in a two-column list. **Rebuild Counters** recomputes the totals from the request log when a counter has drifted.

**Network Diagnostics** — three checks from the gateway process:

| Item | Description |
|------|-------------|
| **IP Location** | The gateway's outgoing public IP and geolocation, from an external lookup |
| **Host IP** | The Docker host's gateway IP (e.g. `172.29.0.1`), read from the container's default route via `/proc/net/route`. Only shown inside a container. |
| **Google** | Basic connectivity check to `google.com` |
## Observability

**Observability** is one panel with five views of the same traffic.

![Observability — requests](/assets/en/gateway/images/admin-observability.png)

| View | Shows |
|------|-------|
| **Requests** | One row per proxied call — the request log |
| **Ops Log** | Server-level events: lifecycle, config, keys, data mutations, security, health |
| **Error Dumps** | The bodies behind a failed request |
| **Profiling** | The phase profiler; opening the view arms it |
| **Capture** | Request/response capture; opening the view arms it |

### Filters

Every view shares one filter vocabulary:

- **Time** — All time, Last 1h, Last 24h, Last 7d, Last 30d, or a custom range
- **Status** — All, OK (2xx/3xx), 4xx, 5xx, or a custom code
- **Provider**, **Model**, **API Key** — the same lists the config defines

### Request rows

| Column | Description |
|--------|-------------|
| Time | Request timestamp |
| Model | Model name from the request |
| Source → Target | Source format and target provider |
| Mode | `stream`, or a blank cell for a non-streaming call |
| API Key | Label of the key that called |
| Client IP | The resolved client (see `server.trusted_proxies`). When nothing trusted resolved and the request carried `X-Forwarded-For`, the first entry of that header is shown instead, marked *unverified*; hover the cell for the peer and the raw chain |
| Status | HTTP status, colour-coded |
| Tokens | Prompt and completion counts, plus cache reads where the provider reports them |
| Duration | End to end, and output tokens per second where token usage is known |

A stream's duration is the span of the streamed body, not the time to headers, so the rate beside it reflects what the client actually waited for.

**Pause refresh** freezes the list while you read it. **Clear Log** empties the view behind an inline confirmation.

### Error dumps

An error dump opens full screen at `#dump/<id>` — behind the same login gate as the rest of the panel — with copy and download per section, and a bulk selection (**select all**, **invert**) scoped to the filtered result rather than the page. The header box reflects the rows the filter leaves.

### Server ops log

The ops log records mutations and security events with structured metadata.

#### Event categories

| Category | Event Types | Description |
|----------|-------------|-------------|
| Lifecycle | `startup`, `shutdown` | Server start and graceful stop |
| Configuration | `config_reload`, `admin_setup` | Config hot-reload, admin panel init |
| API Keys | `key_create`, `key_update`, `key_delete`, `key_rotate` | Key management operations |
| Data Mutations | `data_cleared`, `data_cleanup`, `data_trimmed`, `data_vacuumed`, `data_rebuilt` | Database maintenance operations |
| Security | `password_changed`, `token_rotated`, `session_logout_all` | Authentication and session events |
| Extensions | `extension_cli_install`, `extension_remove`, `extension_update` | An administrator installed a program an extension declares, removed an extension with its programs (paths deleted and kept), or updated one (versions before and after); no environment or install output |
| Health | `health_status_change` | Provider health state changes |

#### Severity levels

- **info** — non-destructive operations (key creation, config reload, vacuum)
- **warning** — destructive data mutations (clear, trim, cleanup) and security events (password change, token rotation)

An operation that fails is recorded with elevated severity automatically.

#### Source filtering

| Source | Operations |
|--------|-----------|
| `admin` | Admin panel actions (clear data, session logout) |
| `auth` | Password change, token rotation |
| `keys` | API key create/update/delete/rotate |
| `persistence` | Background prune, periodic cleanup |
| `gateway` | Startup, shutdown |
| `config` | Configuration reload |

#### ops_log vs request_log

The **request log** records every proxy request (high volume, traffic-focused). The **ops log** records mutations and security events (low volume, audit-focused). They are queried independently, and auto-refresh follows the active view.

### Retention

Retention lives in **Settings → Logging & data** and applies per store — request log, error dumps and the ops log each have their own cap and age:

- **Count-based**: the maximum number of entries to keep (the oldest are pruned)
- **Age-based**: entries older than a threshold are cleaned up

Both thresholds apply independently — whichever triggers first wins.

### Background jobs

A destructive action no longer blocks the panel. Clearing the request log, a cleanup by age or date range, a trim to the retention caps, a VACUUM, and deleting the error dumps selected on the dashboard all return immediately with a job id; the **Jobs** page shows each one as it runs.

**Jobs** is its own rail section rather than a view of Observability. The routes behind it belong to the observability panel, so disabling Observability hides **Jobs** as well.

The board has two views. **Requests** holds the reserved `batch.*` namespace — request work such as the Batch API. **Ops** holds gateway maintenance: clear, cleanup, trim, VACUUM, counter rebuild and the deletion of selected error dumps. A job's `lane` is the worker queue, not a category, and the split runs as a SQL predicate, so a busy Ops history cannot push request work off the page. The board reads the selected view through `GET /admin/api/jobs?category=requests` or `?category=ops`; any other value is a 400. The state filter — **All**, **Active** and **Failed** — applies inside the selected view, and the header counts what that view holds (`6 jobs · 0 active`). Timestamps read like the request log's, with the raw ISO value in the tooltip.

- The rows a clear or cleanup targets stop being returned by every read the moment the job is queued, so the lists and the counts update immediately. The rows themselves are deleted in batches afterwards.
- A selection of error dumps hides nothing on the server: an id set is not a time window, so the table drops the selected rows from its own view while the job runs and refreshes when the job ends. Its id set is also its dedupe key — clicking the same selection again while the job is active returns that job, not a second one.
- Progress is per row (`5,000 / 20,000 rows`), and every batch is a point where the job can stop: **Cancel** takes effect between batches, never mid-statement. A cancel before or after a partial delete restores the rows that remain; a cancelled job is final and offers no action, so submit the operation again.
- A failed job releases its hidden rows too and offers **Retry**; retry re-hides the window recorded at enqueue and deletes only that window, so a row written after the clear request survives. A second **Clear** while the first is still queued moves its cutoff forward; once the job is running, the first cutoff stands. There is no separate Unhide action: when a job ends, its reservation ends with it.
- A job whose recorded window is missing is refused with a 409 rather than deleting rows that no read is hiding. At startup the gateway repairs terminal jobs from an earlier release, releasing their ranges and backfilling the window Retry needs.
- **Trim to cap** and **Vacuum** are jobs too, but hide nothing: their target is disk maintenance rather than a time window the operator asked to disappear. Vacuum cannot be interrupted once it starts, so it runs last.
- The dashboard's request total is the **lifetime** count and is never reset by clearing records; the footer's `ok:` segment shows how many rows the log currently holds. Counters rebuild only after an operation removed request-log rows; an empty cleanup, or one that touched only ops-log or error-dump rows, leaves them unchanged.
