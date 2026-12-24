---
title: "Anthropic Messages (`messages`)"
---


Anthropic's native API for Claude models. Notable for requiring `max_tokens` and supporting `top_k` and extended thinking.

**Request shape:**

```json
{
  "model": "claude-sonnet-5-6",
  "system": "You are helpful.",
  "messages": [
    {"role": "user", "content": [{"type": "text", "text": "Hello!"}]}
  ],
  "max_tokens": 4096
}
```

**Response shape:**

```json
{
  "id": "msg_123",
  "type": "message",
  "role": "assistant",
  "content": [{"type": "text", "text": "Hi there!"}],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 20, "output_tokens": 5}
}
```

**Key characteristics:**

- System instructions via top-level `"system"` field (not in messages array)
- **`max_tokens` is required** — LLM-Rosetta defaults to 4096 if not provided
- Temperature is clamped to 0.0–1.0 (OpenAI allows up to 2.0)
- `top_k` is **supported**
- Tool calls are `"tool_use"` blocks; arguments are **dicts** (not JSON strings)
- Tool results are `"tool_result"` blocks inside a user message
- Single response (no `choices[]` / `candidates[]` array)
- Extended thinking: `"thinking": {"type": "enabled", "budget_tokens": 10000}`
- Auth via `x-api-key` header (not `Authorization: Bearer`)
