---
title: "OpenAI Chat Completions (`chat_completions`)"
---


The most widely adopted LLM API standard. Uses a role-based message array and returns responses in a `choices[]` array.

**Request shape:**

```json
{
  "model": "deepseek-flash",
  "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello!"}
  ],
  "max_tokens": 1000,
  "temperature": 0.7
}
```

**Response shape:**

```json
{
  "id": "chatcmpl-123",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Hi there!"},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
}
```

**Key characteristics:**

- System instructions as a message with `"role": "system"`
- Tool call arguments are **JSON strings** (not dicts)
- Tool results are separate messages with `"role": "tool"`
- `top_k` is **not supported**
- Streaming via `"stream": true` with SSE `data: {...}` chunks
