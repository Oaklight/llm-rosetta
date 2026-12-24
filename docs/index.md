---
title: Home
author: Oaklight
hide:
  - navigation
---

<div style="display: flex; align-items: center; gap: 1.5em; margin-bottom: 0.5em;">
  <img src="images/rosetta_stone.svg" alt="Rosetta Stone" style="width: 96px; flex-shrink: 0;">
  <div>
    <h1 style="margin: 0 0 0.2em 0;">LLM-Rosetta</h1>
    <p style="margin: 0; font-size: 1.1em; opacity: 0.85;">A format-neutral translation layer for LLM APIs, as a library and a self-hosted gateway.</p>
    <p style="margin: 0.4em 0 0 0;">
      <a href="https://pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/pypi/v/llm-rosetta?label=core&color=green" alt="PyPI (core)"></a>
      <a href="https://pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/pypi/v/llm-rosetta-gateway?label=gateway&color=green" alt="PyPI (gateway)"></a>
      <a href="https://github.com/Oaklight/llm-rosetta/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT"></a>
      <a href="https://arxiv.org/abs/2604.09360"><img src="https://img.shields.io/badge/arXiv-2604.09360-b31b1b.svg" alt="arXiv"></a>
    </p>
  </div>
</div>

Accept a request in any supported LLM API format, convert it through a central
Intermediate Representation (IR), and emit it in any other supported format.
Requests, responses, streamed chunks, tool calls and reasoning blocks travel
the same path. Your upstream credentials, routes and configuration stay in
your deployment.

<p align="center">
  <img src="images/architecture.svg" alt="Clients in any API format connect through the gateway and its IR to model sources in any API format; the same converters are available as a Python library." style="width: 100%; max-width: 1000px;">
</p>

## Start Here

<div class="grid cards" markdown>

-   **Use the library**

    ---

    Convert one request, response or stream between formats.

    ```bash
    pip install llm-rosetta
    ```

    [Library Quick Start :material-arrow-right:](getting-started/library-quickstart.md){ .md-button .md-button--primary }

-   **Run the gateway**

    ---

    Serve any supported format and route it to any configured upstream.

    ```bash
    pip install llm-rosetta-gateway
    llm-rosetta-gateway init
    llm-rosetta-gateway
    ```

    [Gateway Quick Start :material-arrow-right:](getting-started/gateway-quickstart.md){ .md-button .md-button--primary }

</div>

## How It Works

Supporting N formats pairwise takes O(N²) adapters. With an IR in the middle,
each format needs one bidirectional converter to and from the IR, so any-to-any
conversion follows. Adding a format means adding a converter; adding a vendor
on an existing format means adding a shim, not another adapter.

The same core serves both entry points:

- The **library** exposes `convert()`, `ConversionPipeline` and the raw
  converters. You own the provider call.
- The **gateway** adds the HTTP proxy, routing, credentials, failover and
  admin console. It owns the provider call.

```mermaid
flowchart LR
    C[Client request<br/>any supported format] --> D[Detect source format]
    D --> T[Convert to IR]
    T --> R[Convert to upstream format]
    R --> U[Upstream model source]
    U --> B[Convert response back]
    B --> C2[Client response<br/>its own format]
```

<a id="control-levels"></a>

## Three Levels and a Toolbox

| | Toolbox | Raw converter | Pipeline | Gateway |
|---|---|---|---|---|
| **Use case** | Convert one IR value or tool | Translate one leg inside your own loop | Source → IR → target in one call | HTTP proxy for any client |
| **Entry point** | `tool_ops`, `contracts.transform` | `ChatCompletionsConverter()` | `convert()` / `ConversionPipeline` | `llm-rosetta-gateway` |
| **Provider call** | You | You | You | The gateway |
| **Routing, keys, admin** | — | — | — | Built in |

All levels share the IR and converters. The pipeline resolves both shims, so a
target shim's defaults can make its body differ from the raw converter's —
Anthropic's default `cache_control` breakpoint is one example.

## Supported Formats

| Model type | Formats | Gateway routes |
|------------|---------|----------------|
| LLM (chat) | `chat_completions`, `open_responses`, `messages`, `google_generate`, `google_interactions` | `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1beta/models/…`, `/v1beta/interactions` |
| Embeddings | `openai`, `cohere`, `jina`, `voyage`, `google_generate`, `minimax` | `/v1/embeddings` |
| Rerank | `jina`, `cohere`, `voyage` | `/v1/rerank`, `/v2/rerank` |
| Decisions | `systemone`, `openai_decisions` | `/v1/decisions`, `/v1/systemone` |

Every format converts both to and from the IR for requests and responses; chat
formats also convert streamed chunks. `acp` is an upstream-only lane that
drives a local agent CLI. See [API Standards](guide/api-standards.md) for the
format details and [Provider Compatibility](guide/compatibility.md) for the
provider matrix.

## What You Get

| | |
|---|---|
| **Bidirectional conversion** | Requests, responses and streamed chunks in both directions |
| **IR as the application payload** | Keep history and orchestration state provider-neutral |
| **Provider shims** | Declarative field, auth and URL differences without per-vendor converters |
| **Gateway and admin console** | Routing, key rotation, failover, logs, metrics and usage reports |
| **Small dependency surface** | No third-party runtime dependency on Python 3.11+; `typing_extensions` on 3.10 only |
| **Typed IR** | TypedDict annotations for every supported format |

## Common Uses

- **Multi-provider applications** — switch models without changing the
  application's data model.
- **Coding-agent backend** — one gateway for Claude Code, Codex CLI,
  Antigravity CLI, OpenCode and Kilo Code.
- **Local models** — put Ollama or LM Studio behind a cloud-SDK-compatible
  format.
- **Migration** — convert an existing request/response path without rewriting
  business logic.

## Documentation

- [Installation](getting-started/installation.md)
- [Library Quick Start](getting-started/library-quickstart.md)
- [Gateway Quick Start](getting-started/gateway-quickstart.md)
- [Core Library](guide/ir-types.md)
- [Gateway](gateway/index.md)
- [Providers and Extensions](guide/extensions.md)
- [Contributing](contributing/guide.md)
- [Changelog](changelog.md)

## Citation

If you use LLM-Rosetta in your research, please cite:

```bibtex
@article{ding2026llm,
  title={LLM-Rosetta: A Hub-and-Spoke Intermediate Representation for Cross-Provider LLM API Translation},
  author={Ding, Peng},
  journal={arXiv preprint arXiv:2604.09360},
  year={2026}
}
```

## License

MIT License
