---
title: Library Quick Start
---

# Library Quick Start

Convert a request, a response or a stream between any two supported LLM API
formats. No API key, SDK or network call is needed for the conversion itself;
you call the provider with your own client.

```bash
pip install llm-rosetta
```

Requires Python ≥ 3.10. On Python 3.11+ the core has no third-party runtime
dependency; Python 3.10 adds only `typing_extensions`.

## One-Call Conversion

`convert()` detects the source format, resolves the source and target shims and
runs source → IR → target in one call.

```python
from llm_rosetta import convert

openai_request = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
}

anthropic_request = convert(openai_request, target_provider="messages")
```

Pass `baseline=True` to hand a same-format body back untouched. Use
`ConversionPipeline` when you need to keep the pipeline object, pass a shim or
read `pipeline.warnings`.

## Raw Converters

Use a converter directly when you want to translate one leg inside your own
loop.

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

openai_request = {
    "model": "gpt-4o",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ],
    "temperature": 0.7,
    "max_tokens": 100,
}

ir_request = ChatCompletionsConverter().request_from_provider(openai_request)
anthropic_request, warnings = MessagesConverter().request_to_provider(ir_request)
```

`warnings` reports conversion losses. Then call the provider with your own
client and convert the response back:

```python
response = client.messages.create(**anthropic_request)

ir_response = MessagesConverter().response_from_provider(response.model_dump())

from llm_rosetta.ir.model import extract_text_content
text = extract_text_content(ir_response["choices"][0]["message"])
```

## Auto Detection

`detect_provider()` identifies the source format from the request body:

```python
from llm_rosetta import detect_provider

provider = detect_provider(some_request)   # e.g. 'chat_completions' or 'messages'
```

The returned format name is what you pass to `convert(..., target_provider=...)`.
See [Auto Detection](../guide/auto-detection.md) for the detection rules.

## Streaming

Streaming conversion is stateful. A converter keeps a `StreamContext` across
chunks, so create one context per stream and pass it on every chunk. See
[Streaming](../guide/streaming.md).

## Use the IR as Your Payload

The IR is typed and provider-neutral. Keep conversation history, routing state
or evaluation data in IR, and render it to a provider's dialect only at the call
boundary. Switching providers changes the renderer, not your application's data
model.

`tool_ops`, the transform primitives and the capability passes operate on the
same IR without building a converter.

## Next Steps

- [Core Concepts](../guide/concepts.md) — the hub-and-spoke architecture
- [Using Converters](../guide/converters.md) — converter usage and metadata
- [Streaming](../guide/streaming.md) — chunk-by-chunk conversion
- [IR Types](../guide/ir-types.md) — the Intermediate Representation type system
- [Three Levels and a Toolbox](../index.md#control-levels) — toolbox, raw
  converter, pipeline and gateway
- [Usage](../api/observability.md#usage) — measure tokens and read a report
