---
title: "OpenAI Responses (`openai--open_responses`)"
---


OpenAI's newer API format (2025). Uses a flat list of typed items instead of nested messages, and supports stateful server-side conversations.

**Request shape:**

```json
{
  "model": "gpt-6.2-sol",
  "instructions": "You are helpful.",
  "input": [
    {
      "type": "message",
      "role": "user",
      "content": [{"type": "input_text", "text": "Hello!"}]
    }
  ],
  "max_output_tokens": 1000
}
```

**Response shape:**

```json
{
  "id": "resp_123",
  "status": "completed",
  "output": [
    {
      "type": "message",
      "role": "assistant",
      "content": [{"type": "output_text", "text": "Hi there!"}]
    }
  ],
  "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25}
}
```

**Key characteristics:**

- System instructions via top-level `"instructions"` field
- Flat item list: messages, `function_call`, and `function_call_output` are siblings
- Tool call arguments are **JSON strings**
- Content parts have explicit types (`input_text`, `output_text`, `input_image`, etc.)
- Reasoning config as nested object: `"reasoning": {"type": "enabled", "effort": "high"}`
- Streaming via SSE with typed events (`response.output_item.added`, `response.output_text.delta`, etc.)
