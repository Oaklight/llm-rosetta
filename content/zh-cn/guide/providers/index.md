---
title: "提供方参考"
---



各提供方的详细指南，涵盖 shim 配置、转换规则、认证方式和已知限制。

## 模型 API

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [OpenAI](openai/) | `openai--chat_completions` | `chat_completions` | Chat Completions API |
| [Anthropic](anthropic/) | `anthropic--messages` | `messages` | Messages API |
| [Google](google/) | `google--google_generate` | `google_generate` | generateContent API |
| [DeepSeek](deepseek/) | `deepseek--chat_completions` | `chat_completions` | OpenAI 兼容 |
| [Moonshot](moonshot/) | `moonshot` | `chat_completions` | OpenAI 兼容 |
| [Qwen](qwen/) | `qwen` | `chat_completions` | OpenAI 兼容 |
| [xAI](xai/) | `xai` | `chat_completions` | OpenAI 兼容 |
| [Zhipu](zhipu/) | `zhipu` | `chat_completions` | OpenAI 兼容 |
| [Volcengine](volcengine/) | `volcengine--chat_completions` | `chat_completions` | 字段转换 |
| [MiniMax](minimax/) | `minimax--chat_completions` | `chat_completions` | OpenAI 兼容 |
| [Z.ai](zai/) | `zai--*` | 多种 | GLM 国际站；Chat、Messages、embedding、rerank |
| [Cohere](cohere/) | `cohere--*` | 多种 | 原生 embedding 与 rerank；chat 走兼容端点 |

## 推理平台

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [OpenRouter](openrouter/) | `openrouter--chat_completions` | `chat_completions` | 多模型路由 |
| [Groq](groq/) | `groq--chat_completions` | `chat_completions` | OpenAI 兼容，LPU 推理 |
| [NVIDIA NIM](nvidia/) | `nvidia--chat_completions` | `chat_completions` | OpenAI 兼容；仅限原型验证 |
| [SiliconFlow](siliconflow/) | `siliconflow--*` | 多种 | 带类型的目录；chat、embedding、rerank |
| [ModelScope](modelscope/) | `modelscope--chat_completions` | `chat_completions` | OpenAI 兼容；需阿里云账号 |

## 订阅与 CLI

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [Kilo](kilo/) | `kilo--chat_completions` | `chat_completions` | 付费线路在 `kilo` 扩展；免费池在 `kilo_free` |
| [OpenCode](opencode/) | `opencode--*` | 多种 | Go 订阅 / Zen 余额 |
| [Open Design](opendesign/) | `opendesign--*` | 多种 | 独立包；模型网关 |
| [ChatGPT](openai_chatgpt/) | `chatgpt--open_responses` | `open_responses` | ChatGPT 套餐通道；登录而非 API key |
| [Antigravity](antigravity/) | `antigravity--acp` | `acp` | Google Antigravity 套餐，经本机 `agy` CLI 驱动 |
| [Claude（官方 CLI）](claude-cli/) | `claude--messages` | `messages` | Claude 订阅，经本机 `claude` CLI 驱动 |
| [免费端点](free/) | `kilo_free--*`、`llm7--*`、`opencode_zen_free--*`、`ovhcloud--*` | `chat_completions` | 独立包；无需账号 |

## 科研与机构接入

这些集成面向具备相应访问资格的机构用户，不代表公开可用服务。

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [Argo](argo/) | `argo--*` | 多种 | 独立包；阿贡内部网关 |
| [AskSage](asksage/) | `asksage--*` | 多种 | 独立包；多格式聚合器 |
| [ALCF](alcf/) | `alcf_<cluster>--chat_completions` | `chat_completions` | 独立包；Globus OAuth, token_command |

扩展包的来源与服务方分类独立。社区扩展与 Argonne 相关扩展分别维护；参见[扩展管理](../extensions/)及 [Shim 目录](../shims-catalogue/)。
