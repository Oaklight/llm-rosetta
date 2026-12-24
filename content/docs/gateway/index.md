---
title: "Gateway"
---



LLM-Rosetta Gateway lets clients use their existing API format while routing requests to configured upstream models. It handles protocol conversion, authentication and forwarding.

![Gateway architecture](/assets/en/images/architecture.svg)

Start with the [quickstart](../getting-started/gateway-quickstart/), then [configure providers and routing](configuration/), [connect clients](cli-integrations/), and manage models and keys in the [admin panel](admin-panel/).

## Endpoints

| Path | Source Format | Description |
|------|-------------|-------------|
| `POST /v1/chat/completions` | OpenAI Chat | Drop-in for OpenAI SDK |
| `POST /v1/messages` | Anthropic | Drop-in for Anthropic SDK |
| `POST /v1/responses` | OpenAI Responses | Drop-in for OpenAI Responses SDK |
| `POST /v1/responses/compact` | OpenAI Responses | Context compaction, relayed unchanged; needs an `open_responses` upstream (`501` otherwise) |
| `POST /v1/messages/count_tokens` | Anthropic | Exact input-token count, delegated to the target's own endpoint; needs a `messages` upstream (`501` otherwise) |
| `POST /v1/embeddings` | OpenAI Embeddings | Cross-format conversion via IR (OpenAI, Cohere, Jina, Voyage) |
| `POST /v1/rerank` | Rerank (Jina default) | Cross-format conversion via IR (Jina, Cohere, Voyage) |
| `POST /v2/rerank` | Rerank (Cohere) | Auto-detected Cohere format; same handler as `/v1/rerank` |
| `POST /v1beta/models/{model}:generateContent` | Google Generate Content | Drop-in for Google REST API |
| `POST /v1beta/models/{model}:streamGenerateContent` | Google Generate Content (streaming) |
| `POST /v1beta/interactions` | Google Interactions | Drop-in for Google streaming |
| `GET /v1/models` | OpenAI / Anthropic | List configured models with `api_standard` and `capabilities` |
| `GET /v1beta/models` | Google Generate Content | List configured models (Google SDK format) |
| `GET /health` | — | Health check |
| `GET /admin/` | — | [Admin panel](admin-panel/) (web UI) |

The endpoint path determines the source format — no auto-detection needed.

## Streaming

Streaming conversion is available for supported text-generation routes. Request streaming the same way you would with the native API:

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-5-6",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

The gateway converts SSE chunks in real time between provider formats.

## Token counting

`POST /v1/messages/count_tokens` answers the Anthropic counting endpoint for
clients that count before sending a request (Claude Code is one). The gateway
does not estimate: it forwards the body — the `model` name rewritten to the
route's upstream model, nothing else touched — to the target provider's own
`/count_tokens` endpoint and relays the answer verbatim
(`x-rosetta-conversion: passthrough`).

The count is therefore exact whenever the target implements the Messages
counting endpoint, and identical to what that provider's own SDK reports. Two
limits follow from delegating rather than estimating:

- The body must be a valid counting request. Anthropic rejects generation-only
  fields there (`max_tokens`, `stream`), and the gateway relays that `400`
  unchanged instead of stripping the fields for you.
- A model routed to a provider that does not speak Messages cannot be counted
  this way, and the route answers `501` in the Messages error envelope. OpenAI
  Chat and OpenAI Responses targets have no counting endpoint at all; a Google
  target has `:countTokens`, but it consumes a Google-shaped request and
  reports `totalTokens`, so the gateway does not use it for a Messages-shaped
  count in this release.

The route is recorded in the request log and metrics like any other, with no
token usage — a count spends nothing.

## Authentication

API keys are managed exclusively through the **admin panel** (SQLite keystore).
Generate keys in the admin UI at `/admin`, then provide them in the format
native to each API standard (Bearer token, `x-api-key` header, etc.).

See [Gateway API Keys](configuration/#gateway-api-keys) for details.

## How It Works

The gateway uses LLM-Rosetta's converter pipeline:

```mermaid
sequenceDiagram
    participant Client
    participant Gateway
    participant Upstream

    Client->>Gateway: Request (source format)
    Gateway->>Gateway: source_converter.request_from_provider() → IR
    Gateway->>Gateway: Look up model → target provider
    Gateway->>Gateway: target_converter.request_to_provider() → target format
    Gateway->>Upstream: Forward request
    Upstream-->>Gateway: Response (target format)
    Gateway->>Gateway: target_converter.response_from_provider() → IR
    Gateway->>Gateway: source_converter.response_to_provider() → source format
    Gateway-->>Client: Response (source format)
```

For streaming, the same pipeline operates at the SSE chunk level using `stream_response_from_provider()` and `stream_response_to_provider()` with `StreamContext` for stateful conversion.

See also: [Custom transports](custom-transports/).

<!-- section-nav:start -->

## In this section

- **Deployment**
  - [Files and directories](/gateway/paths/)
  - [Upgrades and rollback](/gateway/upgrading/)
- **Configuration**
  - [Overview](/gateway/configuration/)
  - **Providers**
    - [Configuration Providers](/gateway/configuration-providers/)
    - [LLM providers](/gateway/configuration-providers-llm/)
    - [Extension installation](/gateway/configuration-providers-extensions/)
    - [Embedding, rerank and decision](/gateway/configuration-providers-other/)
  - **Routing**
    - [Configuration Routing](/gateway/configuration-routing/)
    - [Model routing](/gateway/configuration-routing-models/)
    - [Failover and verification](/gateway/configuration-routing-resilience/)
  - [Authentication](/gateway/configuration-authentication/)
  - [Connectivity](/gateway/configuration-connectivity/)
  - [Runtime](/gateway/configuration-runtime/)
  - [Configuration example](/gateway/configuration-example/)
- [Client integration](/gateway/cli-integrations/)
- **Administration**
  - **Admin panel**
    - [Overview](/gateway/admin-panel/)
    - [Console](/gateway/admin-panel-console/)
    - **Providers and shims**
      - [Admin Panel Providers](/gateway/admin-panel-providers/)
      - [Manage providers](/gateway/admin-panel-providers-manage/)
      - [Manage shims](/gateway/admin-panel-providers-shims/)
    - **Models and routing**
      - [Admin Panel Models](/gateway/admin-panel-models/)
      - [Manage models](/gateway/admin-panel-models-manage/)
      - [Manage routing](/gateway/admin-panel-models-routing/)
    - [API keys and authentication](/gateway/admin-panel-keys/)
    - [Dashboard and observability](/gateway/admin-panel-monitoring/)
    - [Settings and maintenance](/gateway/admin-panel-settings/)
  - [Tool search](/guide/tool-search/)
- **Operations**
  - [Overview](/gateway/operations/)
  - [Health and monitoring](/gateway/operations-health/)
  - [Logs and request tracing](/gateway/operations-logging/)
  - [Usage and quotas](/gateway/operations-usage/)
  - [Troubleshooting](/gateway/operations-troubleshooting/)
  - [Performance](/gateway/operations-performance/)
  - [Backup and recovery](/gateway/operations-backup/)
  - [Production deployment](/gateway/operations-production/)
- [CLI reference](/gateway/cli/)

<!-- section-nav:end -->
