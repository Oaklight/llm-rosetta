<p align="center">
  <img src="https://raw.githubusercontent.com/Oaklight/llm-rosetta/master/design/logo/out/rosetta-icon-github.svg" alt="LLM-Rosetta" width="96">
</p>

<h1 align="center">llm-rosetta</h1>

<p align="center">
  <a href="https://pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/pypi/v/llm-rosetta?color=green" alt="PyPI"></a>
  <a href="https://pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/pypi/pyversions/llm-rosetta" alt="Python"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT"></a>
</p>

<p align="center">
  <a href="https://llm-rosetta.readthedocs.io/en/latest/getting-started/library-quickstart/"><img src="https://img.shields.io/badge/docs-English-2f6fdd" alt="Docs (English)"></a>
  <a href="https://llm-rosetta.readthedocs.io/zh-cn/latest/getting-started/library-quickstart/"><img src="https://img.shields.io/badge/docs-%E4%B8%AD%E6%96%87-2f6fdd" alt="Docs (中文)"></a>
</p>

<p align="center">
  English | <a href="https://github.com/Oaklight/llm-rosetta/blob/master/packages/llm-rosetta/README_zh.md">中文</a>
</p>

The core library of LLM-Rosetta: a format-neutral Intermediate Representation
(IR) and bidirectional converters for OpenAI Chat Completions, Open Responses,
Anthropic Messages, Google generateContent and Google Interactions, plus the
embedding, rerank and decision formats.

Convert a request, a response or a stream between any two supported formats.
The converters are provider-agnostic: vendor differences are declared by small
provider shims, and conversion losses are reported as warnings.

## Install

```bash
pip install llm-rosetta
```

Requires **Python ≥ 3.10**. There is no third-party runtime dependency on
Python 3.11+; Python 3.10 adds only `typing_extensions`. This package never
imports the gateway.

## Quick Start

Pipeline: resolve the shims and convert source → IR → target in one call.

```python
from llm_rosetta import convert, detect_provider

openai_request = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
}

detect_provider(openai_request)                          # 'chat_completions'
anthropic_request = convert(openai_request, target_provider="messages")
```

Raw converters: take one leg and call the provider yourself.

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

ir = ChatCompletionsConverter().request_from_provider(openai_request)
anthropic_request, warnings = MessagesConverter().request_to_provider(ir)

# After calling the Anthropic API with your own client:
ir_response = MessagesConverter().response_from_provider(response)
```

Streaming conversion is stateful; a converter keeps a `StreamContext` across
chunks. See [Streaming](https://llm-rosetta.readthedocs.io/en/latest/guide/streaming/).

## The IR as Your Payload

The IR is typed and provider-neutral. Keep conversation history, routing state
or evaluation data in IR and render it to a provider's dialect only at the call
boundary. Switching providers changes the renderer, not your application's
data model, and supporting another format adds no format-specific branch to
your application.

`tool_ops`, the transform primitives and the capability passes operate on the
same IR without building a converter.

## Supported Formats

| Model type | Formats |
|------------|---------|
| LLM (chat) | `chat_completions`, `open_responses`, `messages`, `google_generate`, `google_interactions`, `acp` (upstream only) |
| Embeddings | `openai`, `cohere`, `jina`, `voyage`, `google_generate`, `minimax` |
| Rerank | `jina`, `cohere`, `voyage` |
| Decisions | `systemone`, `openai_decisions` |

Every format converts both to and from the IR for requests and responses; chat
formats also convert streamed chunks. `open_responses` is the vendor-neutral
Open Responses spec; the OpenAI profile (`openai--open_responses` shim) adds
its `resp_` IDs, `store: true` and echo fields.

## Provider Shims and Extensions

A provider shim declares a vendor's base format, connection defaults and
field-level transforms. Core ships the model makers' own API-key lanes and one
real vendor for each embedding, rerank and decision format. Other vendors
ship as extensions from the
[contrib repository](https://github.com/Oaklight/llm-rosetta-ext-contrib):

```bash
llm-rosetta ext install <vendor>
```

`llm-rosetta` loads installed extensions on import; call
`llm_rosetta.extensions.load_extensions()` to pick up one installed later.

## Documentation

- [Full README](https://github.com/Oaklight/llm-rosetta#readme)
- [Library Quick Start](https://llm-rosetta.readthedocs.io/en/latest/getting-started/library-quickstart/)
- [Gateway distribution](https://pypi.org/project/llm-rosetta-gateway/) — add
  the HTTP proxy, routing, keys and admin console

## License

MIT — see the [LICENSE](https://github.com/Oaklight/llm-rosetta/blob/master/LICENSE)
file for details.
