<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="design/logo/out/rosetta-icon-github.svg">
    <source media="(prefers-color-scheme: light)" srcset="design/logo/out/rosetta-icon-docs.svg">
    <img src="design/logo/out/rosetta-icon-github.svg" alt="LLM-Rosetta" width="112">
  </picture>
</p>

<h1 align="center">LLM-Rosetta</h1>

<p align="center">
  <a href="https://pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/pypi/v/llm-rosetta?label=core&color=087D59&style=flat&labelColor=374151" alt="PyPI core"></a>
  <a href="https://pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/pypi/v/llm-rosetta-gateway?label=gateway&color=087D59&style=flat&labelColor=374151" alt="PyPI gateway"></a>
  <a href="https://hub.docker.com/r/oaklight/llm-rosetta-gateway"><img src="https://img.shields.io/badge/Docker-latest-087D59?style=flat&labelColor=374151" alt="Docker stable image"></a>
  <a href="https://github.com/Oaklight/llm-rosetta/releases/latest"><img src="https://img.shields.io/github/v/release/Oaklight/llm-rosetta?label=binaries&color=087D59&style=flat&labelColor=374151" alt="Stable release"></a>
</p>

<p align="center">
  <a href="https://test.pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fllm-rosetta%2Fjson&query=%24.info.version&label=preview%20core&color=64748B&style=flat&labelColor=374151" alt="TestPyPI core preview"></a>
  <a href="https://test.pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fllm-rosetta-gateway%2Fjson&query=%24.info.version&label=preview%20gateway&color=64748B&style=flat&labelColor=374151" alt="TestPyPI gateway preview"></a>
</p>

<p align="center">
  <a href="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml"><img src="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-374151?style=flat&labelColor=374151" alt="MIT license"></a>
  <a href="https://arxiv.org/abs/2604.09360"><img src="https://img.shields.io/badge/arXiv-2604.09360-374151?style=flat&labelColor=374151" alt="arXiv"></a>
</p>

<p align="center">
  English | <a href="README_zh.md">中文</a>
</p>

**Making AI APIs interoperable.** LLM-Rosetta is an open-source Python library
and self-hosted gateway for cross-format conversion, provider integration and
model access. A request in any supported API format is converted through a
central Intermediate Representation (IR) and emitted in any other supported
format.

- **Python library** — convert payloads without a network request. You keep
  your HTTP client or SDK.
- **Self-hosted gateway** — connect coding agents, SDKs and other HTTP clients
  to the upstream providers you configure. Credentials, routes and
  configuration stay in your deployment.

Both run the same converters.

Requests, responses, streamed chunks, tool calls and reasoning blocks all
travel the same path. Each API format needs one bidirectional converter; each
vendor is a small declarative shim, not another converter.

<p align="center">
  <img src="design/architecture/architecture.svg" alt="Clients in any API format connect through the gateway and its IR to model sources in any API format; the same converters are available as a Python library." width="100%">
</p>

## Quick Start

### Library

```bash
pip install llm-rosetta
```

```python
from llm_rosetta import convert, detect_provider

openai_request = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
}

detect_provider(openai_request)  # 'chat_completions'
anthropic_request = convert(openai_request, target_provider="messages")
```

`convert()` resolves the source and target shims and runs source → IR → target
in one call, same format included. For one leg inside your own loop, use the
converters directly:

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

ir = ChatCompletionsConverter().request_from_provider(openai_request)
anthropic_request, warnings = MessagesConverter().request_to_provider(ir)
```

Call the provider with your own client, then convert the response back with
`response_from_provider()`. Streaming is stateful: a converter keeps a
`StreamContext` across chunks.

### Gateway

```bash
pip install llm-rosetta-gateway
llm-rosetta-gateway init     # writes <ROOT>/config.jsonc
llm-rosetta-gateway          # serves http://localhost:8765
```

Add each upstream under `providers` and map the model names clients send under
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

Now send an OpenAI-format request to an Anthropic model. The gateway converts
both directions, including streaming:

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Hello!"}]}'
```

With a gateway key configured, send it in the format's native header:
`Authorization: Bearer <key>` for OpenAI-style routes, `x-api-key: <key>` for
Messages, and `x-goog-api-key: <key>` for Google. A plain bearer token is also
accepted on every route.

The console at `http://localhost:8765/admin/` manages providers, models, keys,
routing and observability:

![Admin console](https://raw.githubusercontent.com/Oaklight/llm-rosetta/docs_en/public/assets/en/gateway/images/admin-dashboard.png)

## What You Get

- **Library** — typed IR, raw converters, one-call pipelines, tool helpers and
  transforms. No provider SDK is imported at runtime.
- **Gateway** — an HTTP proxy with weighted round-robin and affinity routing,
  key rotation, failover, rate limits, request logs, metrics, usage reports and
  an admin console.
- **Extensions** — provider shims, transports and commands installed from an
  extension index. Built-in shims cover the model makers' own API-key lanes;
  aggregators, subscription lanes and community vendors live in the
  [contrib extension repository](https://github.com/Oaklight/llm-rosetta-ext-contrib).

## Supported Formats

| Model type | Formats | Gateway routes |
|------------|---------|----------------|
| LLM (chat) | `chat_completions`, `open_responses`, `messages`, `google_generate`, `google_interactions` | `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1beta/models/…`, `/v1beta/interactions` |
| Embeddings | `openai`, `cohere`, `jina`, `voyage`, `google_generate`, `minimax` | `/v1/embeddings` |
| Rerank | `jina`, `cohere`, `voyage` | `/v1/rerank`, `/v2/rerank` |
| Decisions | `systemone`, `openai_decisions` | `/v1/decisions`, `/v1/systemone` |

Every format converts both to and from the IR for requests and responses; chat
formats also convert streamed chunks. `open_responses` is the vendor-neutral
Open Responses spec; the OpenAI profile (`openai--open_responses` shim) adds
its `resp_` IDs, `store: true` and echo fields. `acp` is an upstream-only lane
that drives a local agent CLI.

Vendor differences in field names, defaults, auth and URL paths are declared
in provider shims, so converters stay generic. Most shim names are
`<vendor>--<format>`; a bare format type such as `open_responses` is
vendor-neutral and must set `base_url`.

## Features

- **Bidirectional conversion** — requests, responses and streamed chunks, with
  typed stream events and stateful stream contexts.
- **Rich content** — text, images, tool calls and results, reasoning/thinking,
  citations and token usage.
- **IR as the application payload** — keep history and orchestration state
  provider-neutral; switch providers by changing the renderer.
- **Auto-detection** — identify the source format from the request body.
- **Declarative provider shims** — field transforms, URL defaults, credential
  exchanges and quota probes without per-vendor conversion code.
- **Small dependency surface** — no third-party runtime dependency on
  Python 3.11+; Python 3.10 adds only `typing_extensions`. The gateway vendors
  its HTTP stack.

## Installation

```bash
pip install llm-rosetta            # library
pip install llm-rosetta-gateway    # gateway (installs a compatible core)
```

Requires **Python ≥ 3.10**. `pip install "llm-rosetta[gateway]"` remains a
transitional alias that installs both distributions.

### Stable and preview releases

Stable releases are published to [PyPI](https://pypi.org/project/llm-rosetta/),
[Docker Hub](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags) and the
[GitHub latest release](https://github.com/Oaklight/llm-rosetta/releases/latest),
which also carries standalone binaries. Preview builds go to TestPyPI and are
not stable releases; GitHub marks them as pre-releases.

```bash
pip install --pre \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  llm-rosetta-gateway
```

See the [downloads page](https://llm-rosetta.readthedocs.io/en/latest/getting-started/downloads/)
for every distribution channel.

Docker:

```bash
docker run -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway
```

## Documentation

- **English**: [llm-rosetta.readthedocs.io/en/latest](https://llm-rosetta.readthedocs.io/en/latest/)
- **中文**: [llm-rosetta.readthedocs.io/zh-cn/latest](https://llm-rosetta.readthedocs.io/zh-cn/latest/)
- [Library Quick Start](https://llm-rosetta.readthedocs.io/en/latest/getting-started/library-quickstart/)
- [Gateway Quick Start](https://llm-rosetta.readthedocs.io/en/latest/getting-started/gateway-quickstart/)
- [CLI Integrations](https://llm-rosetta.readthedocs.io/en/latest/gateway/cli-integrations/)

## Compliance Testing

[llm-comply](https://github.com/Oaklight/llm-comply) validates an LLM API
endpoint against the official OpenAI Chat, Open Responses, Anthropic Messages
and Google GenAI formats:

```bash
pip install llm-comply
llm-comply -u https://your-gateway/v1 -k $API_KEY -m your-model --format openai-chat
```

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

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[contributing guide](https://llm-rosetta.readthedocs.io/en/latest/contributing/guide/)
before opening a pull request. Questions are welcome in
[GitHub Issues](https://github.com/Oaklight/llm-rosetta/issues) or the
[LINUX DO](https://linux.do/) community.

## License

MIT — see [LICENSE](LICENSE). The name and logo marks are brand assets covered
separately by [TRADEMARKS.md](TRADEMARKS.md).
