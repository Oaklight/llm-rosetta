<p align="center">
  <img src="https://raw.githubusercontent.com/Oaklight/llm-rosetta/master/design/logo/out/rosetta-icon-github.svg" alt="LLM-Rosetta" width="96">
</p>

<h1 align="center">llm-rosetta</h1>

<p align="center">
  <a href="https://pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/pypi/v/llm-rosetta?label=stable&color=087D59&style=flat&labelColor=374151" alt="PyPI stable"></a>
  <a href="https://test.pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fllm-rosetta%2Fjson&query=%24.info.version&label=preview&color=64748B&style=flat&labelColor=374151" alt="TestPyPI preview"></a>
</p>

<p align="center">
  <a href="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml"><img src="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-374151?style=flat&labelColor=374151" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://github.com/Oaklight/llm-rosetta/blob/master/packages/llm-rosetta/README_en.md">English</a> | 中文
</p>

LLM-Rosetta 的核心库：格式中立的中间表示（IR），以及 OpenAI Chat Completions、
Open Responses、Anthropic Messages、Google generateContent 和 Google
Interactions 的双向转换器，另含 embedding、rerank 和 decision 格式。

在任意两种受支持格式之间转换请求、响应或流。转换器与厂商无关：厂商差异由小型
提供方 shim 声明，转换损失会以 warning 报告。

## 安装

```bash
pip install llm-rosetta
```

需要 **Python ≥ 3.10**。Python 3.11+ 没有第三方运行时依赖；Python 3.10 只增加
`typing_extensions`。本包从不导入网关。

## 快速开始

管线：解析 shim，一次调用完成 source → IR → target。

```python
from llm_rosetta import convert, detect_provider

openai_request = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
}

detect_provider(openai_request)  # 'chat_completions'
anthropic_request = convert(openai_request, target_provider="messages")
```

原始转换器：只取一条链路，提供方调用由你完成。

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

ir = ChatCompletionsConverter().request_from_provider(openai_request)
anthropic_request, warnings = MessagesConverter().request_to_provider(ir)

# 用你自己的客户端调用 Anthropic API 之后：
ir_response = MessagesConverter().response_from_provider(response)
```

流式转换是有状态的；转换器跨 chunk 持有一个 `StreamContext`。见
[流式处理](https://llm-rosetta.readthedocs.io/zh-cn/latest/guide/streaming/)。

## 把 IR 作为应用载荷

IR 有类型且厂商中立。把对话历史、路由状态或评测数据保存在 IR 里，只在调用边界
渲染成提供方的方言。切换提供方只需更换渲染器，应用的数据模型不变；新增一种格式
也不会给应用增加格式相关的分支。

`tool_ops`、变换原语和能力 pass 都作用在同一套 IR 上，无需构建转换器。

## 支持的格式

| 模型类型 | 格式 |
|---------|------|
| LLM（对话） | `chat_completions`、`open_responses`、`messages`、`google_generate`、`google_interactions`、`acp`（仅上游） |
| Embeddings | `openai`、`cohere`、`jina`、`voyage`、`google_generate`、`minimax` |
| Rerank | `jina`、`cohere`、`voyage` |
| Decisions | `systemone`、`openai_decisions` |

每种格式都能在请求和响应方向与 IR 互转；对话格式还支持流式 chunk 转换。
`open_responses` 是厂商中立的 Open Responses 规范；OpenAI 配置
（`openai--open_responses` shim）补充其 `resp_` ID、`store: true` 和回显字段。

## 提供方 Shim 与扩展

提供方 shim 声明厂商的基础格式、连接默认值和字段级变换。核心随附模型厂商自己的
API 密钥通道，以及每种 embedding、rerank 和 decision 格式的一个真实厂商。其他
厂商以扩展形式发布在
[contrib 仓库](https://github.com/Oaklight/llm-rosetta-ext-contrib)：

```bash
llm-rosetta ext install <vendor>
```

`llm-rosetta` 在导入时加载已安装的扩展；如果要加载之后才安装的扩展，调用
`llm_rosetta.extensions.load_extensions()`。

## 文档

- [完整 README](https://github.com/Oaklight/llm-rosetta#readme)
- [库快速开始](https://llm-rosetta.readthedocs.io/zh-cn/latest/getting-started/library-quickstart/)
- [网关发行包](https://pypi.org/project/llm-rosetta-gateway/) —— 增加 HTTP
  代理、路由、密钥和管理面板

## 许可证

MIT —— 详见 [LICENSE](https://github.com/Oaklight/llm-rosetta/blob/master/LICENSE)。
