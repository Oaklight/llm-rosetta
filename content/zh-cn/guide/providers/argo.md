---
title: "Argo"
---


自 0.14.0 起，Argo 通过 shim 扩展接入 LLM-Rosetta Gateway，无需独立代理。

Argo 是美国阿贡国家实验室的内部 API 网关，通过统一端点提供对多种 LLM 模型的访问。它通过三个 shim 端点提供支持。

!!! warning "不是内置的"
    三个 Argo shim 位于独立的
    [llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne)
    包中。使用下面的名称前请先声明它：

    ```jsonc
    { "extensions": { "install": ["argonne:argo"] } }
    ```

    该包注册相同的规范名称，因此提供方配置无需改动。**网关 → Shims → 可安装**
    已将该包作为卡片提供。参见[独立 Shim 包](../shims/#standalone-shim-packages)。

## 端点

| Shim 名称 | 基础类型 | 默认 Base URL | API Key 环境变量 |
|:---|:---|:---|:---|
| `argo--chat_completions` | `chat_completions` | `https://apps.inside.anl.gov/argoapi/v1` | `ARGO_API_KEY` |
| `argo--open_responses` | `open_responses` | `https://apps.inside.anl.gov/argoapi/v1` | `ARGO_API_KEY` |
| `argo--messages` | `messages` | `https://apps.inside.anl.gov/argoapi` | `ARGO_API_KEY` |

!!! info "模型 ID 字段"
    三个 Argo shim 均声明 `connection.model_id_field: internal_id`，即模型标识符在请求体中以 `internal_id` 字段发送，而非标准的 `model` 字段。

## 推理支持

**Chat Completions (`argo--chat_completions`)：**

| 字段 | 值 |
|:---|:---|
| Effort 字段 | `reasoning_effort` |
| Effort 范围 | 完整 IR 阶梯（`minimal` → `max`） |

**Anthropic (`argo--messages`)：**

| 字段 | 值 |
|:---|:---|
| Effort 字段 | `output_config.effort` |
| Effort 范围 | `low` → `max` |
| Budget 比率 | 0.8 |
| 思考默认值 | `auto` |
| 未签名块 | `preserve` |
| 可见性模式 | `auto`/`concise`/`detailed` → `summarized`、`none` → `omitted` |

**思考模式：**

| IR 模式 | Argo Anthropic 值 |
|:---|:---|
| `auto` | `adaptive` |
| `enabled` | `enabled` |
| `disabled` | `disabled` |

### 模型覆盖

| 模型 | 思考模式 | Budget 比率 |
|:---|:---|:---:|
| `claudehaiku45` | 仅 `enabled`、`disabled` | 0.8 |
| `claudesonnet4` | 仅 `enabled`、`disabled` | 0.8 |
| `claudeopus47` | 仅 `adaptive`（enabled → adaptive） | — |
| `claudeopus48` | 仅 `adaptive`（enabled → adaptive） | — |

## 能力标志

| 标志 | `argo--chat_completions` | `argo--open_responses` | `argo--messages` |
|:---|:---:|:---:|:---:|
| 自定义工具 | Supported | Supported | — |
| 最大工具描述长度 | 1024 字符 | 1024 字符 | — |

## 转换规则

**`argo--chat_completions`：**

| 类型 | 转换 | 用途 |
|:---|:---|:---|
| Post-IR | `rename max_tokens → max_completion_tokens` | 适配 Argo 的字段命名 |
| Post-IR | `downgrade developer → system` | 将 developer 角色转换为 system 角色 |
| Post-IR | `default null content → ""` | 防止空内容错误 |
| Post-IR | `strip temperature`（claudeopus47\*） | 为 Opus 4.7 模型移除 temperature |
| Post-IR | `flatten system content arrays`（gemini\*） | 为 Gemini 模型展平系统内容数组 |
| IR | `hoist_late_system_messages()` | 将靠后的系统消息移至对话开头 |
| IR | `truncate_images(50)`（gpt/o\*） | 限制 GPT/o 系列每次请求最多 50 张图片 |
| IR | `unwind_parallel_tool_calls()`（gemini\*） | 为 Gemini 模型串行化并行工具调用 |

**`argo--messages`：**

| 类型 | 转换 | 用途 |
|:---|:---|:---|
| Pre-IR | `normalize_openai_response()` | 将 OpenAI 格式的响应转换为 Anthropic 格式（处理 Argo 不一致的响应格式） |
| IR | `hoist_late_system_messages()` | 将靠后的系统消息移至对话开头 |
| IR | `auto_cache_breakpoints()` | 插入缓存断点以支持 prompt 缓存 |

**`argo--open_responses`：**

| 类型 | 转换 | 用途 |
|:---|:---|:---|
| Post-IR | `strip temperature`（gpto\*、gpt5\*） | 为拒绝 temperature 的 GPT/o 系列模型移除 temperature |

## 网关配置

上面的 `extensions.install` 声明确实必需 —— 没有它，下列提供方条目会因 shim 不在内置集合中而加载失败。


=== "Chat Completions"

    ```jsonc
    {
      "providers": {
        "argo": {
          "shim": "argo--chat_completions",
          "api_key": "${ARGO_API_KEY}"
        }
      }
    }
    ```

=== "Anthropic"

    ```jsonc
    {
      "providers": {
        "argo-anthropic": {
          "shim": "argo--messages",
          "api_key": "${ARGO_API_KEY}"
        }
      }
    }
    ```

=== "Responses"

    ```jsonc
    {
      "providers": {
        "argo-responses": {
          "shim": "argo--open_responses",
          "api_key": "${ARGO_API_KEY}"
        }
      }
    }
    ```

## 备注

- Argo 作为多个上游提供方（OpenAI、Anthropic、Google）的代理。Shim 透明地处理提供方特定的行为差异，包括响应格式标准化和模型特定的字段调整。
- Anthropic 端点上的 `unsigned_blocks: preserve` 设置保留响应中未签名的推理块，这是因为 Argo 的代理层不会对思考块进行签名。
- 三个 shim 均导出 `model_list_transform`，用于标准化模型列表的响应格式。
