---
title: "字段与值映射"
---


以下描述 Rosetta 的转换行为，而非各 API 的完整能力。模型特定能力可能进一步限制转换。

| IR 语义 | Chat Completions | Responses | Messages | Google Generate Content |
| --- | --- | --- | --- | --- |
| 输出 token 上限 | max_completion_tokens（也读取 max_tokens） | max_output_tokens | max_tokens | max_output_tokens |
| 推理强度 | reasoning_effort | reasoning.effort | output_config.effort | thinking_config.thinking_level |
| JSON Schema | response_format.json_schema | text.format | 参见协议页 | response_schema |
| 候选数量 | n | — | — | candidate_count |

IR 推理模式为 auto、enabled、disabled；强度为 minimal、low、medium、high、xhigh、max。实际输出受目标协议和 shim 能力限制。缓存保留值 in-memory 与 wire 值 in_memory 之间进行转换。

IR finish reason 包括 stop、length、tool_calls、content_filter、refusal、error、cancelled。不同协议不一定能表达全部值。

字段存在于上游 API 不代表 Rosetta 已实现转换；例如 Google 的 logprobs 相关字段目前存在转换限制。参见[转换指南](../converters/)。
