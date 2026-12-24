---
title: "API Standards"
---



LLM-Rosetta supports six HTTP text-generation API variants, as well as ACP for agent transports. The API format defines the wire structure; it is independent of the model provider.

## Overview

| ProviderType | API Standard | Endpoint | Converter Class |
|---|---|---|---|
| `chat_completions` | OpenAI Chat Completions | `POST /v1/chat/completions` | `ChatCompletionsConverter` |
| `openai--open_responses` | OpenAI Responses | `POST /v1/responses` | `OpenAIResponsesConverter` |
| `open_responses` | Open Responses | `POST /v1/responses` | `OpenResponsesConverter` |
| `messages` | Anthropic Messages | `POST /v1/messages` | `MessagesConverter` |
| `google_generate` | Google Generate Content | `POST /v1beta/models/{model}:generateContent` | `GoogleGenerateConverter` |
| `google_interactions` | Google Interactions | `POST /v1beta/interactions` | `GoogleInteractionsConverter` |

## OpenAI Chat Completions (`chat_completions`)

[Protocol fields and examples](formats/chat-completions/).

## OpenAI Responses (`openai--open_responses`)

[Protocol fields and examples](formats/openai-responses/).

## Open Responses (`open_responses`)

[Protocol fields and examples](formats/open-responses/).

## Anthropic Messages (`messages`)

[Protocol fields and examples](formats/messages/).

## Google Generate Content (`google_generate`)

[Protocol fields and examples](formats/google-generate/).

## Google Interactions (`google_interactions`)

[Protocol fields and examples](formats/google-interactions/).

## Agent Client Protocol (ACP)

[Protocol fields and examples](formats/acp/).

## Comparison

| Feature | OpenAI Chat | OpenAI Responses | Anthropic | Google Generate Content |
|---------|:-----------:|:----------------:|:---------:|:------------:|
| System instructions | Message role | `instructions` | `system` | `system_instruction` |
| Message container | `messages` | `input` items | `messages` | `contents` |
| Tool call args | JSON string | JSON string | Dict | Dict |
| Tool result delivery | `tool` message | `function_call_output` item | `tool_result` in user msg | `functionResponse` part |
| Response wrapper | `choices[]` | `output[]` | Single message | `candidates[]` |
| `max_tokens` field | `max_completion_tokens` | `max_output_tokens` | `max_tokens` (required) | `maxOutputTokens` |
| `top_k` | No | No | Yes | Yes |
| Temperature range | 0–2 | 0–2 | 0–1 | 0–2 |
| Streaming | `stream: true` | `stream: true` | `stream: true` | Separate endpoint |
| Auth header | `Authorization: Bearer` | `Authorization: Bearer` | `x-api-key` | `x-goog-api-key` |

## In LLM-Rosetta

Each API standard has a corresponding [converter](converters/) that translates between the provider format and the [IR (Intermediate Representation)](concepts/). The [gateway](../gateway/configuration/) uses the `type` field in provider config to select the right converter:

```jsonc
"providers": {
  "my-openai":    { "type": "chat_completions",      "api_key": "...", "base_url": "..." },
  "my-anthropic": { "type": "messages",         "api_key": "...", "base_url": "..." },
  "my-google":    { "type": "google_generate",            "api_key": "...", "base_url": "..." }
}
```

For programmatic use, see [API Layers](api-layers/) for the import guide.

<!-- section-nav:start -->

## In this section

- [OpenAI Chat Completions](/docs/guide/formats/chat-completions/)
- [OpenAI Responses](/docs/guide/formats/openai-responses/)
- [Open Responses](/docs/guide/formats/open-responses/)
- [Anthropic Messages](/docs/guide/formats/messages/)
- [Google Generate Content](/docs/guide/formats/google-generate/)
- [Google Interactions](/docs/guide/formats/google-interactions/)
- [Agent Client Protocol (ACP)](/docs/guide/formats/acp/)
- [Field and value mapping](/docs/guide/formats/mapping/)

<!-- section-nav:end -->
