---
title: "Open Responses (`open_responses`)"
---


[Open Responses](https://www.openresponses.org/) 是一个开源的、服务方中立的规范（Apache 2.0），扩展了 OpenAI Responses API。由 OpenAI 于 2026 年 1 月发起，在保持完全向后兼容的同时增加了正式的可扩展性规则。

该规范作为基础，OpenAI Responses API 是其一个合规 profile：`OpenResponsesConverter` 实现服务方中立的规范，`OpenAIResponsesConverter` 派生自它，额外提供 `resp_` 响应 ID 前缀、OpenAI 专有的生命周期回显字段（`billing`、`moderation` 等）以及 OpenAI 的 `store: true` 默认值。两个类都可导入；`OpenAIResponses*` ops 类保留为 `OpenResponses*` 的别名。

`open_responses` 是没有独立 shim 的基础格式：裸 `type: open_responses` 的提供方不带隐式主机，必须设置 `base_url`。服务方提供 `<vendor>--open_responses` shim（例如 `shims/builtin/openai/llm/open_responses/provider.yaml`），由它的连接信息给出主机；管理界面里 OpenRouter 的 URL 只是占位提示。

**与 OpenAI Responses profile 的区别：**

| 功能 | 说明 |
|-----|------|
| `OpenResponses-Version` 头部 | 规范版本控制机制 — 网关将此头部转发到上游 |
| Slug 前缀扩展 | `implementor:type_name` 格式的项目、工具和事件（如 `openai:web_search_call`），同格式往返时按不透明方式保留 |
| Reasoning `content` 字段 | 开源模型的原始推理链（与 `summary` 并存） |
| `allowed_tools` | 缓存友好的工具限制，以 `tool_choice` 变体表示（`{"type": "allowed_tools", ...}`） |
| `compaction` item | 加密的上下文压缩项（2026-04-24 新增）—— 同格式往返保留，转换到其他目标时丢弃 |
| 默认无状态 | 不假设服务端状态；`previous_response_id` 直接透传而非强制 |

**采用者：** OpenRouter、Hugging Face、Vercel、LM Studio、Ollama、vLLM。
