---
title: 库快速开始
---

# 库快速开始

在任意两种受支持的 LLM API 格式之间转换请求、响应或流。转换本身不需要 API key、
SDK 或网络调用；提供方调用由你自己的客户端完成。

```bash
pip install llm-rosetta
```

需要 Python ≥ 3.10。Python 3.11+ 上核心没有第三方运行时依赖；Python 3.10 只增加
`typing_extensions`。

## 一次调用完成转换

`convert()` 检测源格式、解析源与目标的 shim，一次调用完成 source → IR → target。

```python
from llm_rosetta import convert

openai_request = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
}

anthropic_request = convert(openai_request, target_provider="messages")
```

传 `baseline=True` 可以把同格式的 body 原样返回。需要保留管线对象、传入 shim 或
读取 `pipeline.warnings` 时，使用 `ConversionPipeline`。

## 原始转换器

只想在自己的循环里转换单条链路时，直接使用转换器。

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

openai_request = {
    "model": "gpt-4o",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ],
    "temperature": 0.7,
    "max_tokens": 100,
}

ir_request = ChatCompletionsConverter().request_from_provider(openai_request)
anthropic_request, warnings = MessagesConverter().request_to_provider(ir_request)
```

`warnings` 报告转换损失。然后用你自己的客户端调用提供方，再把响应转回来：

```python
response = client.messages.create(**anthropic_request)

ir_response = MessagesConverter().response_from_provider(response.model_dump())

from llm_rosetta.ir.model import extract_text_content
text = extract_text_content(ir_response["choices"][0]["message"])
```

## 自动检测

`detect_provider()` 从请求体识别源格式：

```python
from llm_rosetta import detect_provider

provider = detect_provider(some_request)   # 例如 'chat_completions' 或 'messages'
```

返回的格式名就是传给 `convert(..., target_provider=...)` 的值。检测规则见
[自动检测](../guide/auto-detection.md)。

## 流式处理

流式转换是有状态的。转换器跨 chunk 持有一个 `StreamContext`，所以每条流创建一个
上下文，并在每个 chunk 上传入同一个上下文。见[流式处理](../guide/streaming.md)。

## 把 IR 作为应用载荷

IR 有类型且厂商中立。把对话历史、路由状态或评测数据保存在 IR 里，只在调用边界
渲染成提供方的方言。切换提供方只需更换渲染器，应用的数据模型不变。

`tool_ops`、变换原语和能力 pass 都作用在同一套 IR 上，无需构建转换器。

## 下一步

- [核心概念](../guide/concepts.md) — 中枢辐射架构
- [使用转换器](../guide/converters.md) — 转换器用法和元数据保留
- [流式处理](../guide/streaming.md) — 逐块转换
- [IR 类型](../guide/ir-types.md) — 中间表示类型系统
- [三种控制粒度与一个工具箱](../index.md#control-levels) — 工具箱、原始转换器、管线和网关
- [用量](../api/observability.md#usage) — 计量 token 并读取报告
