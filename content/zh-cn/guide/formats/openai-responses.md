---
title: "OpenAI Responses (`openai--open_responses`)"
---


OpenAI 较新的 API 格式（2025 年）。使用扁平的类型化项目列表代替嵌套消息，支持有状态的服务端对话。

**请求结构：**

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

**响应结构：**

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

**关键特征：**

- 系统指令通过顶层 `"instructions"` 字段
- 扁平项目列表：消息、`function_call` 和 `function_call_output` 同级排列
- 工具调用参数为 **JSON 字符串**
- 内容部分具有显式类型（`input_text`、`output_text`、`input_image` 等）
- 推理配置为嵌套对象：`"reasoning": {"type": "enabled", "effort": "high"}`
- 流式传输通过 SSE 类型化事件（`response.output_item.added`、`response.output_text.delta` 等）
