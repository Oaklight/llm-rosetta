---
title: Library Quickstart
---

# Library Quickstart

Install the library with Python 3.10 or later:

```bash
pip install llm-rosetta
```

## Convert a request

The following example converts an OpenAI Chat Completions request into an Anthropic Messages request. Conversion runs locally and does not require credentials.

```python
from llm_rosetta import convert

request = {
    "model": "claude-sonnet-5-6",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100,
}

body = convert(request, target_provider="messages")
print(body)
```

The model name must be valid for the destination provider. Rosetta converts the payload; it does not select a model or send the request.

## Work with the intermediate representation

Use raw converters if you need to inspect or modify the IR between conversion steps.

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

ir = ChatCompletionsConverter().request_from_provider(request)
body, warnings = MessagesConverter().request_to_provider(ir)
```

Inspect `warnings` for conversion losses. For streaming responses, keep a separate stream context for each request.

[Using converters](../guide/converters.md) · [Streaming](../guide/streaming.md) · [IR types](../guide/ir-types.md)
