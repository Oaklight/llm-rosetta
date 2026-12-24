---
title: 提供方参考
---

# 提供方参考

各提供方的详细指南，涵盖 shim 配置、转换规则、认证方式和已知限制。

## 模型 API

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [OpenAI](openai.md) | `openai--chat_completions` | `chat_completions` | Chat Completions API |
| [Anthropic](anthropic.md) | `anthropic--messages` | `messages` | Messages API |
| [Google](google.md) | `google--google_generate` | `google_generate` | generateContent API |
| [DeepSeek](deepseek.md) | `deepseek--chat_completions` | `chat_completions` | OpenAI 兼容 |
| [Moonshot](moonshot.md) | `moonshot` | `chat_completions` | OpenAI 兼容 |
| [Qwen](qwen.md) | `qwen` | `chat_completions` | OpenAI 兼容 |
| [xAI](xai.md) | `xai` | `chat_completions` | OpenAI 兼容 |
| [Zhipu](zhipu.md) | `zhipu` | `chat_completions` | OpenAI 兼容 |
| [Volcengine](volcengine.md) | `volcengine--chat_completions` | `chat_completions` | 字段转换 |
| [MiniMax](minimax.md) | `minimax--chat_completions` | `chat_completions` | OpenAI 兼容 |
| [Z.ai](zai.md) | `zai--*` | 多种 | GLM 国际站；Chat、Messages、embedding、rerank |
| [Cohere](cohere.md) | `cohere--*` | 多种 | 原生 embedding 与 rerank；chat 走兼容端点 |

## 推理平台

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [OpenRouter](openrouter.md) | `openrouter--chat_completions` | `chat_completions` | 多模型路由 |
| [Groq](groq.md) | `groq--chat_completions` | `chat_completions` | OpenAI 兼容，LPU 推理 |
| [NVIDIA NIM](nvidia.md) | `nvidia--chat_completions` | `chat_completions` | OpenAI 兼容；仅限原型验证 |
| [SiliconFlow](siliconflow.md) | `siliconflow--*` | 多种 | 带类型的目录；chat、embedding、rerank |
| [ModelScope](modelscope.md) | `modelscope--chat_completions` | `chat_completions` | OpenAI 兼容；需阿里云账号 |

## 订阅与 CLI

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [Kilo](kilo.md) | `kilo--chat_completions` | `chat_completions` | 付费线路在 `kilo` 扩展；免费池在 `kilo_free` |
| [OpenCode](opencode.md) | `opencode--*` | 多种 | Go 订阅 / Zen 余额 |
| [Open Design](opendesign.md) | `opendesign--*` | 多种 | 独立包；模型网关 |
| [ChatGPT](openai_chatgpt.md) | `chatgpt--open_responses` | `open_responses` | ChatGPT 套餐通道；登录而非 API key |
| [Antigravity](antigravity.md) | `antigravity--acp` | `acp` | Google Antigravity 套餐，经本机 `agy` CLI 驱动 |
| [Claude（官方 CLI）](claude-cli.md) | `claude--messages` | `messages` | Claude 订阅，经本机 `claude` CLI 驱动 |
| [免费端点](free.md) | `kilo_free--*`、`llm7--*`、`opencode_zen_free--*`、`ovhcloud--*` | `chat_completions` | 独立包；无需账号 |

## 科研与机构接入

这些集成面向具备相应访问资格的机构用户，不代表公开可用服务。

| 提供方 | Shim | 基础类型 | 备注 |
|:-------|:-----|:---------|:-----|
| [Argo](argo.md) | `argo--*` | 多种 | 独立包；阿贡内部网关 |
| [AskSage](asksage.md) | `asksage--*` | 多种 | 独立包；多格式聚合器 |
| [ALCF](alcf.md) | `alcf_<cluster>--chat_completions` | `chat_completions` | 独立包；Globus OAuth, token_command |

扩展包的来源与服务方分类独立。社区扩展与 Argonne 相关扩展分别维护；参见[扩展管理](../extensions.md)及 [Shim 目录](../shims-catalogue.md)。
