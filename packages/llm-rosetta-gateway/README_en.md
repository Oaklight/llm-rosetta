<p align="center">
  <img src="https://raw.githubusercontent.com/Oaklight/llm-rosetta/master/design/logo/out/rosetta-icon-github.svg" alt="LLM-Rosetta" width="96">
</p>

<h1 align="center">llm-rosetta-gateway</h1>

<p align="center">
  <a href="https://pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/pypi/v/llm-rosetta-gateway?label=stable&color=087D59&style=flat&labelColor=374151" alt="PyPI stable"></a>
  <a href="https://test.pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fllm-rosetta-gateway%2Fjson&query=%24.info.version&label=preview&color=64748B&style=flat&labelColor=374151" alt="TestPyPI preview"></a>
  <a href="https://hub.docker.com/r/oaklight/llm-rosetta-gateway"><img src="https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?label=image&color=087D59&style=flat&labelColor=374151" alt="Docker image"></a>
</p>

<p align="center">
  <a href="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml"><img src="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-374151?style=flat&labelColor=374151" alt="MIT license"></a>
</p>

<p align="center">
  English | <a href="https://github.com/Oaklight/llm-rosetta/blob/master/packages/llm-rosetta-gateway/README_zh.md">中文</a>
</p>

A self-hosted HTTP proxy for LLM APIs. It accepts a request in any supported
format, routes it by model name, converts it to the upstream provider's format
and converts the response back — including streaming for chat formats.

It adds weighted round-robin and affinity routing, key rotation, failover,
rate limits, request logs, usage reports and an admin console. Every upstream,
credential and route stays in your deployment.

This is the **gateway distribution**. It depends on `llm-rosetta` for the
conversion core and adds no third-party runtime dependencies of its own: the
HTTP server and client are vendored, stdlib-only modules. Python 3.10 also
gets the core's `typing_extensions`; Python 3.11+ has no third-party runtime
dependency at all.

## Install

```bash
pip install llm-rosetta-gateway
```

`pip install "llm-rosetta[gateway]"` remains a transitional alias that installs
both distributions.

## Run

```bash
llm-rosetta-gateway init     # writes <ROOT>/config.jsonc
llm-rosetta-gateway          # serves http://localhost:8765
```

`<ROOT>` is the gateway's data directory: `$XDG_DATA_HOME/llm-rosetta` on
Linux, `~/Library/Application Support/llm-rosetta` on macOS,
`%LOCALAPPDATA%\llm-rosetta` on Windows, and `/config` in the container.
`LLM_ROSETTA_HOME` moves it as a whole. Pass `--config` to use another file.
The admin console is at `http://localhost:8765/admin/`.

## Configure

List upstreams under `providers` and map the model names clients send under
`models`:

```jsonc
{
  "providers": {
    "my-openai":    { "type": "chat_completions", "api_key": "${OPENAI_API_KEY}",    "base_url": "https://api.openai.com/v1" },
    "my-anthropic": { "type": "messages",         "api_key": "${ANTHROPIC_API_KEY}", "base_url": "https://api.anthropic.com" }
  },
  "models": {
    "gpt-4o": "my-openai",
    "claude-sonnet-4-5": "my-anthropic"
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

A bare format type is vendor-neutral and must set `base_url`. A vendor shim
such as `anthropic` or `openai` supplies the default URL and credential
environment variable.

## Send a Request

Send an OpenAI-format request to an Anthropic model:

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Hello!"}]}'
```

With a gateway key configured, send it in the format's native header:
`Authorization: Bearer <key>` for OpenAI-style routes, `x-api-key: <key>` for
Messages, `x-goog-api-key: <key>` (or `?key=<key>`) for Google. A plain bearer
token is accepted on every route; an OpenAI-style route rejects `x-api-key`.

## Routes

The gateway serves Chat Completions, Open Responses, Anthropic Messages,
Google generateContent and Google Interactions, plus embeddings, rerank and
decision endpoints. A server that implements one of these formats can be an
upstream; for example, Ollama exposes three of them.

## Admin Console

![Admin console](https://raw.githubusercontent.com/Oaklight/llm-rosetta/docs_en/public/assets/en/gateway/images/admin-dashboard.png)

Use it to manage providers, models, API keys, routing, extensions, logs and
observability data without hand-editing the config file.

## Docker

```bash
docker run -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway
```

The image reads `/config/config.jsonc`. Three variants are published: the
default Alpine binary (~21 MB), a glibc build, and a Python build that can run
pip-based extensions. None carries Node.js or an agent CLI;
`llm-rosetta ext install-cli <id>` installs them into `/config/tools`, where
they survive an image change.

## CLI Integrations

Use the gateway behind Claude Code, Codex CLI, Aider, Antigravity CLI, OpenCode
and Kilo Code, and in front of Ollama — see
[CLI Integrations](https://llm-rosetta.readthedocs.io/en/latest/gateway/cli-integrations/).

## Documentation

- [Full README](https://github.com/Oaklight/llm-rosetta#readme)
- [Gateway Quick Start](https://llm-rosetta.readthedocs.io/en/latest/getting-started/gateway-quickstart/)
- [Configuration](https://llm-rosetta.readthedocs.io/en/latest/gateway/configuration/)
- [Admin Console](https://llm-rosetta.readthedocs.io/en/latest/gateway/admin-panel/)
- [Core distribution](https://pypi.org/project/llm-rosetta/)

## License

MIT — see the [LICENSE](https://github.com/Oaklight/llm-rosetta/blob/master/LICENSE)
file for details.
