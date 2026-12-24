---
title: "Google Interactions (`google_interactions`)"
---


Interactions 使用类型化的步骤表示模型输出、推理和工具调用，并支持通过 `previous_interaction_id` 延续服务端状态。

**请求：**

```json
{
  "model": "gemini-3.8-flash",
  "input": "Hello!"
}
```

**响应：**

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

流式响应使用 `interaction.created`、`step.start`、`step.delta`、`step.stop` 和 `interaction.completed` 等事件。工具定义采用扁平结构。参见 [转换指南](../converters/)。
