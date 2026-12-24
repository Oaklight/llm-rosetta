---
title: 首页
author: Oaklight
hide:
  - navigation
---

<div style="display: flex; align-items: center; gap: 1.5em; margin-bottom: 0.5em;">
  <img src="images/rosetta_stone.svg" alt="Rosetta Stone" style="width: 96px; flex-shrink: 0;">
  <div>
    <h1 style="margin: 0 0 0.2em 0;">LLM-Rosetta</h1>
    <p style="margin: 0; font-size: 1.1em; opacity: 0.85;">面向 LLM API 的格式中立转换层，既可作库使用，也可自托管网关。</p>
    <p style="margin: 0.4em 0 0 0;">
      <a href="https://pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/pypi/v/llm-rosetta?label=core&color=green" alt="PyPI (core)"></a>
      <a href="https://pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/pypi/v/llm-rosetta-gateway?label=gateway&color=green" alt="PyPI (gateway)"></a>
      <a href="https://github.com/Oaklight/llm-rosetta/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT"></a>
      <a href="https://arxiv.org/abs/2604.09360"><img src="https://img.shields.io/badge/arXiv-2604.09360-b31b1b.svg" alt="arXiv"></a>
    </p>
  </div>
</div>

接受任意受支持 LLM API 格式的请求，通过中心化中间表示（IR）转换后，以任意其他
受支持格式发出。请求、响应、流式 chunk、工具调用和推理块都走同一条路径。上游
凭据、路由和配置都留在你自己的部署里。

<p align="center">
  <img src="images/architecture.svg" alt="任意 API 格式的客户端通过网关及其 IR 连接到任意 API 格式的模型来源；同一套转换器也可作为 Python 库使用。" style="width: 100%; max-width: 1000px;">
</p>

## 从这里开始

<div class="grid cards" markdown>

-   **使用库**

    ---

    在格式之间转换单个请求、响应或流。

    ```bash
    pip install llm-rosetta
    ```

    [库快速开始 :material-arrow-right:](getting-started/library-quickstart.md){ .md-button .md-button--primary }

-   **运行网关**

    ---

    提供任意受支持格式，并路由到任意已配置的上游。

    ```bash
    pip install llm-rosetta-gateway
    llm-rosetta-gateway init
    llm-rosetta-gateway
    ```

    [网关快速开始 :material-arrow-right:](getting-started/gateway-quickstart.md){ .md-button .md-button--primary }

</div>

## 工作原理

如果两两支持 N 种格式，就需要 O(N²) 个适配器。在中间放一个 IR 后，每种格式只需
一个与 IR 互转的双向转换器，任意格式之间的转换随之成立。新增一种格式是新增一个
转换器；在已有格式上新增一个厂商是新增一份 shim，而不是另一套适配器。

同一套核心服务两个入口：

- **库** 提供 `convert()`、`ConversionPipeline` 和原始转换器，提供方调用由你完成。
- **网关** 增加 HTTP 代理、路由、凭据、故障转移和管理面板，提供方调用由网关完成。

```mermaid
flowchart LR
    C[客户端请求<br/>任意受支持格式] --> D[检测源格式]
    D --> T[转换为 IR]
    T --> R[转换为上游格式]
    R --> U[上游模型来源]
    U --> B[转换回响应]
    B --> C2[客户端响应<br/>客户端自己的格式]
```

<a id="control-levels"></a>

## 三种控制粒度与一个工具箱

| | 工具箱 | 原始转换器 | 管线 | 网关 |
|---|---|---|---|---|
| **适用场景** | 转换单个 IR 值或工具 | 在自己的循环里转换单条链路 | 一次调用完成 source → IR → target | 面向任意客户端的 HTTP 代理 |
| **入口** | `tool_ops`、`contracts.transform` | `ChatCompletionsConverter()` | `convert()` / `ConversionPipeline` | `llm-rosetta-gateway` |
| **调用提供方** | 你 | 你 | 你 | 网关 |
| **路由、密钥、管理面板** | — | — | — | 内置 |

各层级共用同一套 IR 和转换器。管线会解析两侧的 shim，因此目标 shim 的默认值可能
让输出与原始转换器不同——Anthropic 默认的 `cache_control` 断点就是一例。

## 支持的格式

| 模型类型 | 格式 | 网关路由 |
|---------|------|---------|
| LLM（对话） | `chat_completions`、`open_responses`、`messages`、`google_generate`、`google_interactions` | `/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/v1beta/models/…`、`/v1beta/interactions` |
| Embeddings | `openai`、`cohere`、`jina`、`voyage`、`google_generate`、`minimax` | `/v1/embeddings` |
| Rerank | `jina`、`cohere`、`voyage` | `/v1/rerank`、`/v2/rerank` |
| Decisions | `systemone`、`openai_decisions` | `/v1/decisions`、`/v1/systemone` |

每种格式都能在请求和响应方向与 IR 互转；对话格式还支持流式 chunk 转换。`acp`
是仅作上游的通道，用于驱动本地代理 CLI。格式细节见 [API 标准](guide/api-standards.md)，
提供方矩阵见 [提供方兼容性](guide/compatibility.md)。

## 你得到什么

| | |
|---|---|
| **双向转换** | 请求、响应和流式 chunk 双向转换 |
| **IR 就是应用载荷** | 历史和编排状态保存在厂商中立的形式里 |
| **提供方 shim** | 声明字段、认证和 URL 差异，无需按厂商编写转换器 |
| **网关和管理面板** | 路由、密钥轮换、故障转移、日志、指标和用量报告 |
| **依赖面小** | Python 3.11+ 无第三方运行时依赖；3.10 仅增加 `typing_extensions` |
| **类型化 IR** | 每种受支持格式都有 TypedDict 注解 |

## 常见用途

- **多提供方应用** — 切换模型时不用改应用的数据模型。
- **编码代理后端** — 一个网关同时服务 Claude Code、Codex CLI、Antigravity CLI、
  OpenCode 和 Kilo Code。
- **本地模型** — 把 Ollama 或 LM Studio 放在兼容云 SDK 的格式后面。
- **迁移** — 转换已有的请求/响应路径，不重写业务逻辑。

## 文档

- [安装](getting-started/installation.md)
- [库快速开始](getting-started/library-quickstart.md)
- [网关快速开始](getting-started/gateway-quickstart.md)
- [核心库](guide/ir-types.md)
- [网关](gateway/index.md)
- [提供方与扩展](guide/extensions.md)
- [贡献指南](contributing/guide.md)
- [更新日志](changelog.md)

## 引用

如果你在研究中使用了 LLM-Rosetta，请引用：

```bibtex
@article{ding2026llm,
  title={LLM-Rosetta: A Hub-and-Spoke Intermediate Representation for Cross-Provider LLM API Translation},
  author={Ding, Peng},
  journal={arXiv preprint arXiv:2604.09360},
  year={2026}
}
```

## 许可证

MIT 许可证
