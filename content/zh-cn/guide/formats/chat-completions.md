---
title: "OpenAI Chat Completions (`chat_completions`)"
---


最广泛采用的 LLM API 标准。使用基于角色的消息数组，响应以 `choices[]` 数组返回。

**请求结构：**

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

**响应结构：**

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

**关键特征：**

- 系统指令作为 `"role": "system"` 消息
- 工具调用参数为 **JSON 字符串**（非字典）
- 工具结果以独立的 `"role": "tool"` 消息传递
- **不支持** `top_k`
- 流式传输通过 `"stream": true` 启用，SSE `data: {...}` 分块
