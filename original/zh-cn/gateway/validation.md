---
title: 网关验证报告
---

# 网关验证报告

!!! note "历史验证记录"
    以下记录基于 0.14.0 之前的独立代理。该代理已被标准网关与 Argo shim 扩展替代。旧命令不再适用于当前版本；请参阅[客户端接入](cli-integrations.md)。


本页汇总了 LLM-Rosetta 网关（通过 [argo-proxy](https://github.com/Oaklight/argo-proxy)）与真实 CLI 工具、SDK 测试套件和跨格式路由的端到端验证结果。

!!! warning "本页内容可能已过时"
    最后验证版本为 llm-rosetta **v0.5.0**（2026-04-12）。当前最新版本为 **v0.11.1**——自本次验证以来已有大量功能变更。下方的路由矩阵和集成结果在方向上仍然准确，但具体行为可能有所不同。计划进行重新验证。

!!! info "原始测试环境"
    使用 llm-rosetta v0.5.0 和 argo-proxy v3.0.0b7

## 跨格式路由矩阵

argo-proxy 将 Claude 模型路由到原生 Anthropic 上游，其他模型（GPT、Gemini）路由到 OpenAI Chat 上游。网关始终执行完整的 IR 转换——即使客户端格式与上游格式相同，请求也会经过完整的 Source → IR → Target 管线。认证凭证格式（`Authorization: Bearer`、`x-api-key`、`x-goog-api-key`）会自动转换。

### 文本生成（9/9 Yes）

| 客户端（API 格式） | Claude 模型 | GPT 模型 | Gemini 模型 |
|-------------------|:----------:|:--------:|:----------:|
| **Claude Code**（Anthropic） | Yes messages→IR→messages | Yes messages→IR→chat_completions | Yes messages→IR→chat_completions |
| **Codex CLI**（OpenAI Responses） | Yes responses→IR→messages | Yes responses→IR→chat_completions | Yes responses→IR→chat_completions |
| **Gemini CLI**（Google Generate Content） | Yes google_generate→IR→messages | Yes google_generate→IR→chat_completions | Yes google_generate→IR→chat_completions |

### 图像理解（9/9 Yes）

| 客户端（图像方式） | Claude 模型 | GPT 模型 | Gemini 模型 |
|-------------------|:----------:|:--------:|:----------:|
| **Codex CLI**（`-i` 参数） | Yes | Yes | Yes |
| **Claude Code**（Read 工具） | Yes | Yes¹ | Yes |
| **Gemini CLI**（read_file 工具） | Yes | Yes | Yes |

¹ 需要 GPT-5.4+；GPT-4.1-nano 可能无法正确解读 Read 工具返回的图像结果。

可复现命令和详细测试步骤参见 [CLI 跨格式测试](validation-cli.md)。Schema 级别的 API 合规性测试参见[合规性测试](validation-comply.md)。

---

## 集成测试汇总（22/22 Yes）

| 测试套件 | 测试数 | 结果 |
|---------|:-----:|:----:|
| Google GenAI SDK | 5 | **5/5** Yes |
| Google Generate Content REST | 6 | **6/6** Yes |
| OpenAI Chat SDK | 5 | **5/5** Yes |
| OpenAI Responses SDK | 3 | **3/3** Yes |
| Anthropic REST | 3 | **3/3** Yes |
| **合计** | **22** | **22/22** Yes |

SDK 测试详情和 curl 验证参见 [SDK 与集成测试](validation-sdk.md)。

---

## 验证期间发现并修复的 Bug

| Issue | 描述 | 修复 |
|-------|------|------|
| [#56](https://github.com/Oaklight/llm-rosetta/issues/56) | OpenAI Responses 流式：缺少 `id`/`object`/`model` 字段 | 在转换器中修复 |
| [#57](https://github.com/Oaklight/llm-rosetta/issues/57) | OpenAI Chat 流式：`tool_calls` 缺少 `index` 字段 | 在转换器中修复 |
| [#58](https://github.com/Oaklight/llm-rosetta/issues/58) | `stream_options` 泄漏到 Responses API 请求中 | 从 `ir_stream_config_to_p()` 中移除 |
| [#59](https://github.com/Oaklight/llm-rosetta/issues/59) | Google 转换器忽略 REST 格式请求中的 tools | 添加顶层字段回退 |
| [#61](https://github.com/Oaklight/llm-rosetta/issues/61) | Google camelCase `functionDeclarations` 未解析 | 支持双大小写；提取所有声明 |
| [#62](https://github.com/Oaklight/llm-rosetta/issues/62) | Google 流式工具调用被拆分为两个 chunk | 延迟 `tool_call_start`，在 delta 时发送 |
| — | Anthropic `input_schema` 无参数工具缺少 `type` | 默认为 `{"type": "object"}` |

---

## 已知限制

- **Claude Code + 非 Claude 模型**：Claude Code 通过 Read 工具传递图像数据。部分模型（如 GPT-4.1-nano）可能无法正确解读工具结果中的 base64 图像。建议使用 GPT-5.4+ 以获得可靠的图像理解。
- **Gemini CLI 无头模式**：非交互式（`-p`）模式下 Gemini CLI 没有 `--image` 参数。可通过内置 `read_file` 工具读取工作区内的图片文件。
- **认证透传**：网关透传上游的认证错误。上游返回 401 表示 API 密钥对目标提供方无效，不是网关问题。
