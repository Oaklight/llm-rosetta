---
title: "API keys and authentication"
---


## API Keys

The **API Keys** section issues and revokes the keys that call `/v1/*`. Each key has a label, its model scope and request quota (below), a creation time and a last-used time. A new key is shown once, in full; the list keeps only its id and label. Deleting a key takes effect on the next request — no restart.

A key may also carry two limits of its own, and the list shows them as tags beside its label. **Allowed models** is a list: the field offers the models this deployment routes as a picker, and a name typed in is just as good, so a key can outlive the model it was written for. A blank field is every model; the API writes that as `["*"]`, and an explicitly empty list means *no model*. A request for any other model is refused with `403`. **Rate limit** takes the same `N/unit` string as the settings fields (`60/m`, or `30/m, 500/h` for more than one window), and every window counts separately — the minute's allowance does not buy back the hour's. A key's limit is a property of the key, not of the deployment: it is enforced whether or not **Server → Rate limiting** is on.

Both fields are validated when you save: the field that fails turns red and names the reason beneath it, and nothing is sent until both pass. The admin API validates the same two fields, so a value that reaches the store is one that parses.

The model scope holds on all three routes that take a `model` — the chat endpoints, `/v1/responses/compact` and `/v1/messages/count_tokens` — and `/v1/models` (Google's version too) answers only the models the key may call. A window allows at least one request: `0/m` is not "no limit" but a refusal of everything, so it is rejected with a hint to leave the field blank, which is how you say none.

Above the list, a collapsible **Connect** panel says how a tool reaches this gateway: the API (every format the catalog declares, grouped under its model type), the base URL, the model id, and a sample in ENV, curl, Python or Node — the ENV tab carries the Linux/macOS and Windows export lines. The values are templates (`<model-id>` where an id goes), so the panel reads the same on a gateway with one chat model and on one with every type; each value has its own copy control, and the sample block colours its tokens and copies from its top-right corner.
## Authentication

The admin panel does **not** require the gateway API key.

Set `server.admin_password` in your config to enable built-in password protection for the admin panel:

```jsonc
{ "server": { "admin_password": "${ADMIN_PASSWORD}" } }
```

See [Configuration — Admin Panel Security](configuration/#admin-panel-security) for details.

With password protection enabled, the console shows a login card: the product mark, one password field with a reveal button, a Caps Lock hint and a submit button that goes busy. A **Stay signed in** checkbox appears only when the gateway offers it, and it follows the last choice. The server's own message is shown verbatim, so a lockout names its remaining seconds instead of "Invalid password".

![Login card](/assets/en/gateway/images/admin-login.png)

!!! info "No content flash"
    While the browser verifies the stored session, the admin UI stays hidden (`body.auth-pending`) until authentication is confirmed. This prevents a brief flash of the interface before the login card appears.

- Authentication uses **HttpOnly + SameSite=Lax** session cookies with `Path=/admin` — no token is exposed to JavaScript.
- Without **Stay signed in**, the cookie dies with the browser and the session ends after the idle window (default 30 minutes without activity; mouse movement, keyboard input, scrolling and clicks all count).
- With it, the cookie carries a `Max-Age` of the remembered lifetime (default 30 days) and the session ignores the idle window — "stay signed in" and "idle timeout" are two promises, so only one applies to a given session.
- A **Logout** button sits in the rail footer. A password change mints the replacement session with the lifetime the user asked for, so remembering survives it.
- Sessions live in memory: a gateway restart ends every one, remembered or not.
- For programmatic API access, the `X-Admin-Token` header is still accepted as a fallback.

Alternatively, protect the admin panel using a reverse proxy:

- **Caddy**: Use `basicauth` directive
- **Nginx**: Use `auth_basic` directive
- **Traefik**: Use BasicAuth middleware

Gateway API keys (managed in the **API Keys** section) protect AI request endpoints (`/v1/*`). See [Configuration — Gateway API Keys](configuration/#gateway-api-keys) for details.
