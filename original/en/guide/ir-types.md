---
title: IR Types
---

# IR Types

The IR is the shared Python dictionary structure used by converters. Work with it directly when you need to inspect, modify, or store requests and responses. Its TypedDict annotations describe the structure without adding runtime validation.

## Messages

```python
from llm_rosetta.ir.model import SystemMessage, UserMessage, AssistantMessage, ToolMessage
```

| Type | Role | Typical Content |
|------|------|----------------|
| `SystemMessage` | `"system"` | TextPart |
| `UserMessage` | `"user"` | TextPart, ImagePart, FilePart |
| `AssistantMessage` | `"assistant"` | TextPart, ToolCallPart, ReasoningPart |
| `ToolMessage` | `"tool"` | ToolResultPart |

### ToolMessage.batch_id

`ToolMessage` supports an optional `batch_id` field (`NotRequired[str]`).
When an assistant turn produces multiple tool calls, all corresponding
tool result messages can share the same `batch_id` to indicate they
belong to the same batch.  This is used during message-level conversion
to correctly group tool results.

```python
from llm_rosetta.ir.model.messages import create_tool_message

msg = create_tool_message(
    tool_call_id="call_abc123",
    result='{"temperature": "72°F"}',
    batch_id="batch_xyz",
)
```

!!! note
    The convenience function `create_tool_result_message()` (exported in
    the public API) does not forward `batch_id`.  Use
    `create_tool_message()` directly when batch grouping is needed.

## Content Parts

| Part | Description |
|------|-------------|
| `TextPart` | Plain text content |
| `ImagePart` | Image (URL or base64) |
| `FilePart` | File attachment |
| `ToolCallPart` | Function call from the model |
| `ToolResultPart` | Result of a tool execution (string or multimodal content) |
| `ReasoningPart` | Model's chain-of-thought |
| `RefusalPart` | Model's refusal to respond |
| `CitationPart` | Source citations |
| `AudioPart` | Audio content |

### ReasoningPart.signature vs. redacted_data

`ReasoningPart` has two optional fields for opaque provider data, with distinct
semantics:

- **`signature`** — a verification signature that *coexists* with visible
  reasoning text. Maps to Anthropic `thinking.signature`, Google
  `thoughtSignature`, and Google Interactions `thought.signature`.
- **`redacted_data`** — an opaque content blob *instead of* visible text
  (encrypted or redacted reasoning), round-tripped verbatim. Maps to
  Anthropic `redacted_thinking.data` and OpenAI Responses/Chat
  `encrypted_content`.

Streaming has its own dedicated field, `ReasoningDeltaEvent.encrypted_content`,
which is unaffected by this distinction.

## IRRequest

```python
ir_request: IRRequest = {
    "model": "deepseek-flash",
    "messages": [...],          # list of Message
    "system_instruction": [     # optional list[TextPart]
        {"type": "text", "text": "You are a helpful assistant."},
    ],
    "tools": [...],             # optional list of ToolDefinition
    "tool_choice": "auto",      # optional ToolChoice
    "generation": {             # optional GenerationConfig
        "temperature": 0.7,
        "max_tokens": 1000,
    },
}
```

!!! note "`system_instruction` is always `list[TextPart]`"
    Even a single system prompt string is wrapped as `[TextPart(type="text", text="...")]`.
    This canonical form ensures block-level metadata (such as `cache_hint` for Anthropic
    prompt caching) can flow through the IR pipeline without union types.

### GenerationConfig Fields

All fields are optional (`total=False`):

| Field | Type | Description | Provider Support |
|-------|------|-------------|-----------------|
| `temperature` | `float` | Sampling temperature | All providers |
| `top_p` | `float` | Nucleus sampling (0.0–1.0) | All providers |
| `top_k` | `int` | Top-k sampling | Anthropic, Google |
| `max_tokens` | `int` | Maximum tokens to generate | All providers (mapped to provider-specific names) |
| `stop_sequences` | `list[str]` | Stop sequences | All providers |
| `truncation` | `"auto" \| "disabled"` | Truncation strategy | OpenAI Responses |
| `frequency_penalty` | `float` | Frequency penalty (−2.0 to 2.0) | OpenAI, Google |
| `presence_penalty` | `float` | Presence penalty (−2.0 to 2.0) | OpenAI, Google |
| `logit_bias` | `dict[str, int]` | Logit bias | OpenAI |
| `seed` | `int` | Random seed | OpenAI, Google |
| `logprobs` | `bool` | Return log probabilities | OpenAI |
| `top_logprobs` | `int` | Number of top log probabilities | OpenAI |
| `n` | `int` | Number of response candidates | OpenAI, Google |

For reasoning/thinking configuration, see [ReasoningConfig](../guide/reasoning.md).

## IRResponse

```python
ir_response: IRResponse = {
    "id": "...",
    "model": "deepseek-flash",
    "choices": [
        {
            "message": {...},       # AssistantMessage
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
    },
}
```

## Tool Types

```python
from llm_rosetta import ToolDefinition, ToolChoice

tool: ToolDefinition = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the weather for a location",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
        },
        "required": ["location"],
    },
    "strict": True,  # optional: ask the provider to validate the arguments
}
```

A tool's identity is `(name, tool_group)`. `tool_group` is present only when
the source addressed the tool inside a named container, and it is what keeps
two otherwise identical tools apart.

`ToolChoice.allowed_tools` restricts the choice to named tools; see
[Tool Ops — Restricting the choice to named tools](../api/tool-ops.md#restricting-the-choice-to-named-tools).

## Multimodal Tool Results

`ToolResultPart.result` can be a string (text-only) or a list of content parts (multimodal):

```python
# Text-only tool result
tool_msg = create_tool_result_message(call_id, '{"temperature": "72°F"}')

# Multimodal tool result (text + image)
tool_msg = create_tool_result_message(call_id, [
    {"type": "text", "text": "Generated chart:"},
    {"type": "image", "image_data": {"data": "<base64>", "media_type": "image/png"}},
])
```

Three providers (Anthropic, OpenAI Responses, Google Generate Content) support multimodal tool results natively. OpenAI Chat uses a dual encoding strategy — `json.dumps()` in the tool message plus a synthetic user message with visual content — enabling lossless round-trip conversion.

## Helper Functions

```python
from llm_rosetta import (
    extract_text_content,
    extract_all_text,
    extract_tool_calls,
    create_tool_result_message,
)

# Extract text from TextPart content only
text = extract_text_content(message)

# Extract text from both TextPart and ReasoningPart
# (useful for thinking models like gemini-3.8-flash)
text = extract_all_text(message)

# Extract tool calls from a message
tool_calls = extract_tool_calls(message)

# Create a tool result message (string or multimodal list)
tool_msg = create_tool_result_message(tool_call_id, result)
```
