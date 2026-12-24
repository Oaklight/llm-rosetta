---
title: Gateway Quickstart
---

# Gateway Quickstart

This example connects an OpenAI-compatible client to an Anthropic model through a local gateway.

## Install and configure

```bash
pip install llm-rosetta-gateway
llm-rosetta-gateway init
llm-rosetta-gateway paths
```

Open the generated `config.jsonc` at the reported location and configure an upstream provider:

```jsonc
{
  "providers": {
    "my-anthropic": {
      "type": "messages",
      "api_key": "${ANTHROPIC_API_KEY}",
      "base_url": "https://api.anthropic.com"
    }
  },
  "models": {
    "claude-sonnet-5-6": "my-anthropic"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8765,
    "open_on_no_keys": true
  }
}
```

Set `ANTHROPIC_API_KEY` in your environment before starting the gateway. Replace the example model with one available to your account.

## Start the gateway

```bash
llm-rosetta-gateway
```

## Send a request

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-5-6",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

The gateway converts the request to Messages, calls Anthropic, and converts the response back to Chat Completions. Add `"stream": true` for streaming.

## Manage the gateway

Open [the admin console](http://localhost:8765/admin/) to configure providers, models, routes and keys.

The example allows unauthenticated local requests. Before exposing the gateway to other users, configure a gateway API key and disable `server.open_on_no_keys`.

[Configuration](../gateway/configuration.md) · [Docker installation](installation.md#docker) · [Client integrations](../gateway/cli-integrations.md)
