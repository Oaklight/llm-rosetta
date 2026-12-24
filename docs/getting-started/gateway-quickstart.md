---
title: Gateway Quick Start
---

# Gateway Quick Start

Run a self-hosted HTTP proxy that accepts any supported LLM API format and
forwards it to any configured upstream, converting on the fly. The gateway owns
the provider call, routing, credentials and admin console.

## 1. Install

```bash
pip install llm-rosetta-gateway
```

`pip install "llm-rosetta[gateway]"` also works as a transitional alias that
installs both distributions. Docker images are available too:

```bash
docker pull oaklight/llm-rosetta-gateway:latest
```

See [Installation](installation.md) for image variants and Compose files.

## 2. Create the config

```bash
llm-rosetta-gateway init
```

This writes `<ROOT>/config.jsonc`. `<ROOT>` is the gateway's data directory:
`$XDG_DATA_HOME/llm-rosetta` on Linux, `~/Library/Application Support/llm-rosetta`
on macOS, `%LOCALAPPDATA%\llm-rosetta` on Windows, and `/config` in the
container. `llm-rosetta-gateway paths` prints the resolved location.

Edit the file. Add each upstream under `providers`, and map the model names
clients send under `models`:

```jsonc
{
  "providers": {
    "my-openai":    { "type": "chat_completions", "api_key": "${OPENAI_API_KEY}",    "base_url": "https://api.openai.com/v1" },
    "my-anthropic": { "type": "messages",         "api_key": "${ANTHROPIC_API_KEY}", "base_url": "https://api.anthropic.com" },
    "my-google":    { "type": "google_generate",  "api_key": "${GOOGLE_API_KEY}",    "base_url": "https://generativelanguage.googleapis.com" }
  },
  "models": {
    "gpt-4o": "my-openai",
    "gpt-4o-mini": "my-openai",
    "claude-sonnet-4-20250514": "my-anthropic",
    "gemini-2.0-flash": "my-google"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8765,
    // Local demo only. On a shared host, bind behind your network controls,
    // create a gateway key in /admin, and send it in the format's auth header.
    "open_on_no_keys": true
  }
}
```

Provider names are user-defined. `type` names the API standard or vendor shim.
A bare format type such as `messages` or `google_generate` is vendor-neutral and
needs `base_url`; a vendor shim such as `anthropic` supplies its default URL and
credential environment variable.

The gateway reads `<ROOT>/config.jsonc` by default. Pass `--config` to use
another file ([Paths and the ROOT](../gateway/paths.md)).

## 3. Start the gateway

```bash
llm-rosetta-gateway
```

It listens on the configured host and port, `http://localhost:8765` by default.
With Docker, mount the config at `/config`:

```bash
docker run -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway
```

## 4. Send requests

Use any supported format. The gateway routes by the `model` field:

```bash
# OpenAI-format request, routed to an Anthropic model
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Add `"stream": true` for SSE streaming. The same model is also reachable
through `/v1/messages`, `/v1/responses` and the Google routes: the source
format is yours to choose.

## 5. Open the admin console

`http://localhost:8765/admin/` manages providers, models, API keys, routing,
extensions and observability data. For a shared deployment, create a gateway
key there and turn off `server.open_on_no_keys`.

![Admin console](../gateway/images/admin-dashboard.png)

## Next Steps

- [Configuration](../gateway/configuration.md) — full config reference
- [CLI Reference](../gateway/cli.md) — all commands and options
- [CLI Integrations](../gateway/cli-integrations.md) — Claude Code, Codex,
  OpenCode, Kilo Code and Ollama
- [Extensions](../guide/extensions.md) — more providers and transports
- [Three Levels and a Toolbox](../index.md#control-levels) — where the gateway sits
