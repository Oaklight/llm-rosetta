---
title: "Anthropic Messages (`messages`)"
---


Anthropic 为 Claude 模型设计的原生 API。以必需的 `max_tokens`、支持 `top_k` 和扩展思考为特色。

**请求结构：**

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

**响应结构：**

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

**关键特征：**

- 系统指令通过顶层 `"system"` 字段（不在消息数组中）
- **`max_tokens` 必需** — LLM-Rosetta 未提供时默认使用 4096
- 温度限制在 0.0–1.0（OpenAI 允许到 2.0）
- **支持** `top_k`
- 工具调用为 `"tool_use"` 块；参数为**字典**（非 JSON 字符串）
- 工具结果为用户消息中的 `"tool_result"` 块
- 单一响应（无 `choices[]` / `candidates[]` 数组）
- 扩展思考：`"thinking": {"type": "enabled", "budget_tokens": 10000}`
- 认证通过 `x-api-key` 头部（非 `Authorization: Bearer`）
