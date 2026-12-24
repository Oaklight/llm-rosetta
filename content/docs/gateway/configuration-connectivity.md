---
title: "Connectivity"
---


## Proxy Configuration

A global proxy can be set in the `server` section and applies to all providers unless overridden per-provider:

```jsonc
{
  "server": {
    "host": "0.0.0.0",
    "port": 8765,
    "proxy": "http://proxy.example.com:8080"
  }
}
```

Both HTTP and SOCKS5 proxies are supported:

```jsonc
// HTTP proxy
"proxy": "http://proxy.example.com:8080"

// SOCKS5 proxy (no auth)
"proxy": "socks5://proxy.example.com:1080"

// SOCKS5 proxy (with username/password)
"proxy": "socks5://username:password@proxy.example.com:1080"
```

The CLI `--proxy` flag overrides the config-level proxy for all providers.
## Unix Domain Socket

The gateway can listen on a Unix domain socket instead of TCP. This is useful for shared multi-user hosts (e.g. HPC login nodes) where `127.0.0.1` still exposes the service to all local users:

```jsonc
{
  "server": {
    "socket": "/run/user/1000/rosetta.sock"
  }
}
```

Or via CLI:

```bash
llm-rosetta-gateway --socket /run/user/$(id -u)/rosetta.sock
```

When `socket` is set, `host` and `port` are ignored. The socket file is:

- Created with **owner-only permissions** (`0600`) — other users on the host cannot connect
- **Automatically removed** on shutdown
- **Stale sockets cleaned up** on startup (if a previous instance crashed)

Combined with SSH `LocalForward`, this locks down the entire access chain end-to-end.
## Outbound Connectivity { #outbound-connectivity }

The gateway can publish its own listener through a tunnel. Exposure is off
unless the top-level `connectivity` section selects a provider:

```jsonc
{
  "connectivity": {
    "provider": "cloudflare_auth",   // cloudflare_quick | cloudflare_auth | reverse_tunnel
    "fallback": false,
    "options": {
      "token_file": "/run/secrets/cf-tunnel-token",
      "hostname": "llm.example.com"
    }
  }
}
```

`cloudflare_quick` needs no account and prints a temporary `trycloudflare.com`
URL; `cloudflare_auth` uses a named tunnel and a fixed hostname;
`reverse_tunnel` relays through an ingress reachable from the gateway. Provider
options live under `options`, so a new provider adds keys without a schema
change. `serve --connectivity <provider>` overrides the file.

Exposure reaches the admin panel as well as the API, so it is refused unless
`server.admin_password` is strong (at least 12 characters, with upper case,
lower case, a digit and a symbol), API authentication is required
(`open_on_no_keys: false` with at least one key), and the listener is TCP on a
fixed port. The admin panel starts and stops the exposure and shows its status.
`llm-rosetta gateway connectivity install-cloudflared` installs the pinned
`cloudflared` binary ([CLI](cli/#connectivity-install-cloudflared)).
