---
title: 首页
hide:
  - navigation
---

<div class="rosetta-intro" markdown>

# ![LLM-Rosetta logo](images/rosetta_stone.svg){ .rosetta-hero-logo } LLM-Rosetta

让 AI API 实现互操作。

开源 Python 转换库与自托管网关，支持跨格式转换、服务方集成与模型接入。

[库快速入门](getting-started/library-quickstart.md){ .md-button .md-button--primary }
[网关快速入门](getting-started/gateway-quickstart.md){ .md-button }

[下载](getting-started/downloads.md){ .md-button }

</div>

![LLM-Rosetta 架构](images/architecture.svg)

## 两种使用方式

<div class="grid cards" markdown>

-   **Python 库**

    在本地转换 API 数据，无需发起网络请求。继续使用已有的 HTTP 客户端或 SDK。

    ```bash
    pip install llm-rosetta
    ```

    [使用转换库](getting-started/library-quickstart.md)

-   **HTTP 网关**

    将编程代理、SDK 和其他 HTTP 客户端接入已配置的上游服务。网关负责格式转换、路由和凭证管理。

    ```bash
    pip install llm-rosetta-gateway
    llm-rosetta-gateway init
    ```

    [运行网关](getting-started/gateway-quickstart.md)

</div>

## 支持的 API

| 类型 | 格式 |
| --- | --- |
| [文本生成](guide/api-standards.md) | OpenAI Chat Completions、Responses、Anthropic Messages、Google Generate Content 和 Interactions |
| [向量嵌入](guide/embedding-formats.md) | OpenAI、Cohere、Jina、Voyage、Google、MiniMax |
| [重排序](guide/rerank-formats.md) | Jina、Cohere、Voyage |
| [决策](guide/decision-formats.md) | SystemOne、OpenAI Decisions |

文本生成接口支持流式响应、工具调用和推理内容转换，具体行为取决于目标 API 的能力。各服务方的配置见[服务方目录](guide/providers/index.md)。

<a id="control-levels"></a>

## 转换原理

每种 API 格式通过转换器与统一的中间表示（IR）双向转换。Shim 处理服务方特有的接口差异。转换库和网关共用同一套转换代码。

[核心概念](guide/concepts.md) · [API 参考](api/index.md)

---

[GitHub](https://github.com/Oaklight/llm-rosetta) · [PyPI](https://pypi.org/project/llm-rosetta/) · [论文](https://arxiv.org/abs/2604.09360) · [更新日志](changelog.md) · MIT 许可证
