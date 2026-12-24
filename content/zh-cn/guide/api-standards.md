---
title: "API 标准"
---



LLM-Rosetta 支持 4 家 LLM 提供方的 6 种 API 标准，各自有不同的请求/响应结构、认证方式和流式格式。这里列出它们的关键差异。

## 概览

| ProviderType | API 标准 | 端点 | 转换器类 |
|---|---|---|---|
| `chat_completions` | OpenAI Chat Completions | `POST /v1/chat/completions` | `ChatCompletionsConverter` |
| `openai--open_responses` | OpenAI Responses | `POST /v1/responses` | `OpenAIResponsesConverter` |
| `open_responses` | Open Responses | `POST /v1/responses` | `OpenResponsesConverter` |
| `messages` | Anthropic Messages | `POST /v1/messages` | `MessagesConverter` |
| `google_generate` | Google Generate Content | `POST /v1beta/models/{model}:generateContent` | `GoogleGenerateConverter` |
| `google_interactions` | Google Interactions | `POST /v1beta/interactions` | `GoogleInteractionsConverter` |

## OpenAI Chat Completions (`chat_completions`)

[协议字段与示例](formats/chat-completions/).

## OpenAI Responses (`openai--open_responses`)

[协议字段与示例](formats/openai-responses/).

## Open Responses (`open_responses`)

[协议字段与示例](formats/open-responses/).

## Anthropic Messages (`messages`)

[协议字段与示例](formats/messages/).

## Google Generate Content (`google_generate`)

[协议字段与示例](formats/google-generate/).

## Google Interactions (`google_interactions`)

[协议字段与示例](formats/google-interactions/).

## Agent Client Protocol (ACP)

[协议字段与示例](formats/acp/).

## 对比

| 特性 | OpenAI Chat | OpenAI Responses | Anthropic | Google Generate Content |
|-----|:-----------:|:----------------:|:---------:|:------------:|
| 系统指令 | 消息角色 | `instructions` | `system` | `system_instruction` |
| 消息容器 | `messages` | `input` 项目 | `messages` | `contents` |
| 工具调用参数 | JSON 字符串 | JSON 字符串 | 字典 | 字典 |
| 工具结果传递 | `tool` 消息 | `function_call_output` 项目 | 用户消息中 `tool_result` | `functionResponse` 部分 |
| 响应包装 | `choices[]` | `output[]` | 单一消息 | `candidates[]` |
| `max_tokens` 字段 | `max_completion_tokens` | `max_output_tokens` | `max_tokens`（必需） | `maxOutputTokens` |
| `top_k` | 否 | 否 | 是 | 是 |
| 温度范围 | 0–2 | 0–2 | 0–1 | 0–2 |
| 流式传输 | `stream: true` | `stream: true` | `stream: true` | 独立端点 |
| 认证头部 | `Authorization: Bearer` | `Authorization: Bearer` | `x-api-key` | `x-goog-api-key` |

## 在 LLM-Rosetta 中

每种 API 标准都有对应的[转换器](converters/)，负责在提供方格式和 [IR（中间表示）](concepts/)之间转换。[网关](../gateway/configuration/)通过提供方配置中的 `type` 字段选择正确的转换器：

```jsonc
"providers": {
  "my-openai":    { "type": "chat_completions",      "api_key": "...", "base_url": "..." },
  "my-anthropic": { "type": "messages",         "api_key": "...", "base_url": "..." },
  "my-google":    { "type": "google_generate",            "api_key": "...", "base_url": "..." }
}
```

编程使用详见 [API 分层](api-layers/)导入指南。

<!-- section-nav:start -->

## 本节内容

- [OpenAI Chat Completions](/zh-cn/guide/formats/chat-completions/)
- [OpenAI Responses](/zh-cn/guide/formats/openai-responses/)
- [Open Responses](/zh-cn/guide/formats/open-responses/)
- [Anthropic Messages](/zh-cn/guide/formats/messages/)
- [Google Generate Content](/zh-cn/guide/formats/google-generate/)
- [Google Interactions](/zh-cn/guide/formats/google-interactions/)
- [Agent Client Protocol (ACP)](/zh-cn/guide/formats/acp/)
- [字段与值映射](/zh-cn/guide/formats/mapping/)

<!-- section-nav:end -->
