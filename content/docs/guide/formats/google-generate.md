---
title: "Google Generate Content (`google_generate`)"
---


Google's Generative AI API for Gemini models. Uses `contents[]` instead of `messages[]` and `parts[]` instead of `content`.

**Request shape:**

```json
{
  "contents": [
    {
      "role": "user",
      "parts": [{"text": "Hello!"}]
    }
  ],
  "system_instruction": {"parts": [{"text": "You are helpful."}]},
  "generationConfig": {
    "maxOutputTokens": 1000,
    "temperature": 0.7
  }
}
```

**Response shape:**

```json
{
  "candidates": [
    {
      "content": {
        "role": "model",
        "parts": [{"text": "Hi there!"}]
      },
      "finishReason": "STOP"
    }
  ],
  "usageMetadata": {
    "promptTokenCount": 20,
    "candidatesTokenCount": 5
  }
}
```

**Key characteristics:**

- System instructions via top-level `"system_instruction"` field — that is the **REST wire** form; in the Python SDK handoff the converter nests the same value in `config.system_instruction`, which is where `GenerateContentConfig` declares it
- Messages are `"contents"`, content blocks are `"parts"`
- Assistant role is `"model"` (not `"assistant"`)
- Tool calls are `functionCall` parts; arguments are **dicts**
- Tool results are `functionResponse` parts in a user turn
- Response format via separate fields: `responseMimeType` + `responseSchema`
- `top_k` is **supported**
- REST API uses **camelCase**; Python SDK uses **snake_case** — the converter handles both transparently
- Auth via `x-goog-api-key` header or query parameter
- Streaming via separate endpoint: `streamGenerateContent`
