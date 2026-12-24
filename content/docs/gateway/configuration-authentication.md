---
title: "Authentication"
---


## Gateway API Keys

Gateway API keys are managed through the **admin panel** — there is no
config-file setting for API keys.

Generate, rotate, and delete keys at `/admin` → **Keys** tab, or via the
[Admin API](../api/admin/#api-key-management). All keys are stored in a SQLite
keystore (`keys.db`).

When keys exist, all `/v1/*` endpoints require authentication using the
format native to each API standard:

| API Standard | Credential Format |
|-------------|-------------------|
| OpenAI Chat / Responses | `Authorization: Bearer <key>` |
| Anthropic | `x-api-key: <key>` |
| Google Generate Content | `x-goog-api-key: <key>` or `?key=<key>` query param |

!!! note "Admin panel"
    The admin panel (`/admin/*`) does **not** require a gateway API key. You can protect it with the built-in `admin_password` option (see below), or use a reverse proxy (e.g. Caddy with `basicauth`, Nginx with `auth_basic`).

When no keys are configured, behavior depends on `open_on_no_keys` (default: `false` — all `/v1/*` requests are blocked).
## Admin Panel Security

### `admin_password`

Optional. When set, the admin panel (`/admin/*`) requires a password login before granting access. Sessions are tracked server-side in an in-memory session store.

Supports `${ENV_VAR}` substitution:

```jsonc
{
  "server": {
    "admin_password": "${ADMIN_PASSWORD}"
  }
}
```

!!! tip
    If you expose the gateway publicly, setting `admin_password` is strongly recommended to prevent unauthorized access to provider configuration and request logs.

!!! warning "Unresolved placeholders"
    If `admin_password` contains an unresolved `${ENV_VAR}` placeholder (because the environment variable was not set at startup), the gateway **refuses to start** and logs a clear error. This prevents accidentally using the literal string `${ADMIN_PASSWORD}` as the password.

!!! info "Session-based auth vs. internal token"
    Browser authentication uses **session-based cookies** (HttpOnly +
    SameSite=Lax, 30-minute inactivity timeout).  The `X-Admin-Token`
    header is a separate mechanism for programmatic API access — it
    validates against the internal proxy token via HMAC comparison, not
    the admin password.

### `admin_session`

Defaults: `idle_minutes: 30` and `remember_days: 30`. Set idle_minutes to 0 for no inactivity expiry, or remember_days to 0 to disable remembered sign-in.

### `credential_visible`

Boolean, default `false`. When set to `false`, API key values are hidden across the admin UI — the copy and view controls are disabled. This is useful when the gateway is shared among multiple users and you want to prevent API keys from being read directly from the panel.

```jsonc
{
  "server": {
    "credential_visible": false
  }
}
```

!!! note
    This setting controls UI visibility only. The keys are still used by the gateway for upstream requests; they are simply not surfaced in the admin interface.

### `admin_cors_origins`

List of allowed origins for cross-origin requests to the admin API (`/admin/api/*`). By default (empty list), no `Access-Control-Allow-Origin` header is sent — only same-origin requests are permitted.

To allow a specific origin:

```jsonc
{
  "server": {
    "admin_cors_origins": ["https://my-dashboard.example.com"]
  }
}
```

!!! note
    CORS tightening applies to `/admin/api/*` endpoints only. The `/v1/*` proxy endpoints are unaffected.

### `update_check` and `self_update`

The admin panel can report a newer release, and can install it. Both behaviours are separate switches under `server`, and both default to `true`:

| Key | Effect |
|-----|--------|
| `update_check` | The gateway asks the package index for the newest `llm-rosetta` / `llm-rosetta-gateway` release and caches the answer for six hours; the panel shows a bubble while a newer release exists, and `serve` prints one line after its banner naming the upgrade for this installation. Only non-development releases are offered: a stable build sees finals, a release candidate sees later candidates and finals. `false` sends no outbound request at all. |
| `self_update` | **Update now** in the panel runs `pip install --upgrade` in this environment and then replaces the process with the same command line. `false` leaves the bubble (and the changelog) in place and disables the button. |

```jsonc
{
  "server": {
    "update_check": true,
    "self_update": false
  }
}
```

Only a literal `true` enables either switch: a quoted `"true"` in a hand-written file leaves it off, so an outbound check — or a pip run that replaces the running code — cannot be switched on by accident.

!!! warning "Editable installs and containers"
    A gateway installed from a source checkout refuses to update itself: pip would replace the working tree's package with an index release, and the next edit would stop taking effect. Inside a container the installed version survives until the container is recreated; a new image is the durable path.
## Rate Limiting

Rate limiting is configured as an object and is disabled by default.

```jsonc
{"server":{"rate_limit":{"enabled":true,"algorithm":"sliding_window","per_key":"10/m"}}}
```

Limits can be set with `global`, `per_ip`, `per_key` and `per_model`. Algorithms are `token_bucket`, `sliding_window` and `fixed_window`.

## Trusted Proxies { #trusted-proxies }

`server.trusted_proxies` lists the reverse proxies in front of the gateway, as CIDRs (a bare address is a single host):

```jsonc
{
  "server": {
    "trusted_proxies": ["10.0.0.0/8", "172.16.0.0/12", "127.0.0.1/32"]
  }
}
```

The client address is resolved once per request, and the per-IP rate limit, the admin login lockout, the request log and the rejected-request log all use it:

- With nothing listed (the default), the client is the TCP peer and every forwarding header is ignored.
- A peer outside the list is the client, whatever headers it sends.
- A peer in the list lets `X-Forwarded-For` speak. The chain is read **from the right**, skipping addresses in the list; the first other address is the client. Entries to the left of it are whatever the original caller wrote and are not used.
- A chain that is empty, entirely trusted, or holds an entry that is not an IP address names no client, and the peer is used.
- `X-Real-IP` is read only for a trusted peer that sent no usable `X-Forwarded-For`, and never overrides the chain.
- `X-Forwarded-Proto: https` (which decides the `Secure` flag of the admin session cookie) counts only from a trusted peer.

The request log also keeps, for audit only, the TCP peer (`peer_ip`) and the raw `X-Forwarded-For` header (`forwarded_for`, cut to 500 characters), whether or not the peer is trusted. Neither is read to decide anything: a forged header cannot change a limit or a login.

An invalid entry stops the start and names the item, for example `server.trusted_proxies[1]`. The list is applied again when the config is reloaded.

!!! warning "Behind a reverse proxy"
    Without a list, every client behind the proxy is the proxy's address: they share one per-IP limit and one admin login counter, so five wrong passwords lock everyone out. List the proxy, using the addresses the gateway actually sees as the TCP peer.

!!! note "Migration"
    `rate_limit.trust_proxy` was removed. The gateway refuses to start while it is in the config; replace it with `server.trusted_proxies`.
