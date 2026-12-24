---
title: "Google Generate Content (`google_generate`)"
---


Google 为 Gemini 模型设计的生成式 AI API。使用 `contents[]` 代替 `messages[]`，使用 `parts[]` 代替 `content`。

**请求结构：**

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

**响应结构：**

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

**关键特征：**

- 系统指令通过顶层 `"system_instruction"` 字段——这是 **REST wire** 形态；在交给 Python SDK 时，转换器会把同一个值嵌在 `config.system_instruction` 中，因为那才是 `GenerateContentConfig` 声明的字段
- 消息为 `"contents"`，内容块为 `"parts"`
- 助手角色为 `"model"`（非 `"assistant"`）
- 工具调用为 `functionCall` 部分；参数为**字典**
- 工具结果为用户回合中的 `functionResponse` 部分
- 响应格式通过独立字段：`responseMimeType` + `responseSchema`
- **支持** `top_k`
- REST API 使用 **camelCase**；Python SDK 使用 **snake_case** — 转换器透明处理两者
- 认证通过 `x-goog-api-key` 头部或查询参数
- 流式传输通过独立端点：`streamGenerateContent`
