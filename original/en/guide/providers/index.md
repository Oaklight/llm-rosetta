---
title: Provider Reference
---

# Provider Reference

Per-provider guides covering shim configuration, transforms, authentication, and known limitations.

## Model APIs

| Provider | Shim | Base Type | Notes |
|:---------|:-----|:----------|:------|
| [OpenAI](openai.md) | `openai--chat_completions` | `chat_completions` | Chat Completions API |
| [Anthropic](anthropic.md) | `anthropic--messages` | `messages` | Messages API |
| [Google](google.md) | `google--google_generate` | `google_generate` | generateContent API |
| [DeepSeek](deepseek.md) | `deepseek--chat_completions` | `chat_completions` | OpenAI-compatible |
| [Moonshot](moonshot.md) | `moonshot` | `chat_completions` | OpenAI-compatible |
| [Qwen](qwen.md) | `qwen` | `chat_completions` | OpenAI-compatible |
| [xAI](xai.md) | `xai` | `chat_completions` | OpenAI-compatible |
| [Zhipu](zhipu.md) | `zhipu` | `chat_completions` | OpenAI-compatible |
| [Volcengine](volcengine.md) | `volcengine--chat_completions` | `chat_completions` | Field transforms |
| [MiniMax](minimax.md) | `minimax--chat_completions` | `chat_completions` | OpenAI-compatible |
| [Z.ai](zai.md) | `zai--*` | multiple | GLM international platform; Chat, Messages, embeddings, rerank |
| [Cohere](cohere.md) | `cohere--*` | multiple | Native embeddings and rerank; chat through the compatibility endpoint |

## Inference platforms

| Provider | Shim | Base Type | Notes |
|:---------|:-----|:----------|:------|
| [OpenRouter](openrouter.md) | `openrouter--chat_completions` | `chat_completions` | Multi-model router |
| [Groq](groq.md) | `groq--chat_completions` | `chat_completions` | OpenAI-compatible, LPU inference |
| [NVIDIA NIM](nvidia.md) | `nvidia--chat_completions` | `chat_completions` | OpenAI-compatible; prototyping licence |
| [SiliconFlow](siliconflow.md) | `siliconflow--*` | multiple | Typed catalogue; chat, embeddings, rerank |
| [ModelScope](modelscope.md) | `modelscope--chat_completions` | `chat_completions` | OpenAI-compatible; Alibaba Cloud account |

## Subscriptions and CLI

| Provider | Shim | Base Type | Notes |
|:---------|:-----|:----------|:------|
| [Kilo](kilo.md) | `kilo--chat_completions` | `chat_completions` | Paid lane in the `kilo` extension; free pool in `kilo_free` |
| [OpenCode](opencode.md) | `opencode--*` | multiple | Go subscription / Zen balance |
| [Open Design](opendesign.md) | `opendesign--*` | multiple | Standalone package; model gateway |
| [ChatGPT](openai_chatgpt.md) | `chatgpt--open_responses` | `open_responses` | ChatGPT plan route; sign-in instead of an API key |
| [Antigravity](antigravity.md) | `antigravity--acp` | `acp` | Google Antigravity plan, driven through the local `agy` CLI |
| [Claude (official CLI)](claude-cli.md) | `claude--messages` | `messages` | Claude subscription, driven through the local `claude` CLI |
| [Free Endpoints](free.md) | `kilo_free--*`, `llm7--*`, `opencode_zen_free--*`, `ovhcloud--*` | `chat_completions` | Standalone package; no account needed |

## Research and institutional access

These integrations require appropriate institutional access or authorization; they are not generally available public services.

| Provider | Shim | Base Type | Notes |
|:---------|:-----|:----------|:------|
| [Argo](argo.md) | `argo--*` | multiple | Standalone package; Argonne internal gateway |
| [AskSage](asksage.md) | `asksage--*` | multiple | Standalone package; multi-format aggregator |
| [ALCF](alcf.md) | `alcf_<cluster>--chat_completions` | `chat_completions` | Standalone package; Globus OAuth, token_command |

Extension distribution is separate from provider classification. Community and Argonne-related extensions are maintained separately; see [extension management](../extensions.md) and the [shim catalogue](../shims-catalogue.md).
