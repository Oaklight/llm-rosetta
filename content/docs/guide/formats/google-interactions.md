---
title: "Google Interactions (`google_interactions`)"
---


Interactions represents model output, reasoning and tool calls as typed steps. Server-side conversation state can be continued using `previous_interaction_id`.

**Request:**

```json
{
  "model": "gemini-3.8-flash",
  "input": "Hello!"
}
```

**Response:**

```json
{
  "status": "completed",
  "steps": [
    {
      "type": "model_output",
      "content": [{"type": "text", "text": "Hello!"}]
    }
  ]
}
```

Streaming uses events such as `interaction.created`, `step.start`, `step.delta`, `step.stop` and `interaction.completed`. Tool declarations use a flat structure. See [converter usage](../converters/).
