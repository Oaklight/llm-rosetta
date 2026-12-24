---
title: Home
hide:
  - navigation
---

<div class="rosetta-intro" markdown>

# ![LLM-Rosetta logo](images/rosetta_stone.svg){ .rosetta-hero-logo } LLM-Rosetta

Making AI APIs interoperable.

An open-source Python library and self-hosted gateway for cross-format conversion, provider integration, and model access.

[Library quickstart](getting-started/library-quickstart.md){ .md-button .md-button--primary }
[Gateway quickstart](getting-started/gateway-quickstart.md){ .md-button }

[Download](getting-started/downloads.md){ .md-button }

</div>

![LLM-Rosetta architecture](images/architecture.svg)

## Choose how to use Rosetta

<div class="grid cards" markdown>

-   **Python library**

    Convert API payloads without making a network request. Keep your existing HTTP client or SDK.

    ```bash
    pip install llm-rosetta
    ```

    [Using the library](getting-started/library-quickstart.md)

-   **HTTP gateway**

    Connect coding agents, SDKs and other HTTP clients to configured upstream providers. The gateway handles conversion, routing and credentials.

    ```bash
    pip install llm-rosetta-gateway
    llm-rosetta-gateway init
    ```

    [Running the gateway](getting-started/gateway-quickstart.md)

</div>

## Supported APIs

| Domain | Formats |
| --- | --- |
| [Text generation](guide/api-standards.md) | OpenAI Chat Completions, Responses, Anthropic Messages, Google Generate Content and Interactions |
| [Embeddings](guide/embedding-formats.md) | OpenAI, Cohere, Jina, Voyage, Google, MiniMax |
| [Rerank](guide/rerank-formats.md) | Jina, Cohere, Voyage |
| [Decisions](guide/decision-formats.md) | SystemOne, OpenAI Decisions |

Text generation conversion includes streaming, tool calls and reasoning, subject to the capabilities of the target API. See the [provider catalogue](guide/providers/index.md) for provider-specific configuration.

<a id="control-levels"></a>

## How conversion works

Each API format has a converter to and from a shared intermediate representation (IR). Provider shims handle vendor-specific differences. The library and gateway use the same conversion code.

[Core concepts](guide/concepts.md) · [API reference](api/index.md)

---

[GitHub](https://github.com/Oaklight/llm-rosetta) · [PyPI](https://pypi.org/project/llm-rosetta/) · [Paper](https://arxiv.org/abs/2604.09360) · [Changelog](changelog.md) · MIT license
