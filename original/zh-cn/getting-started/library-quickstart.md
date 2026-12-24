---
title: 库快速入门
---

# 库快速入门

使用 Python 3.10 或更高版本安装转换库：

```bash
pip install llm-rosetta
```

## 转换请求

下面将 OpenAI Chat Completions 请求转换为 Anthropic Messages 请求。转换在本地完成，无需 API 凭证。

```python
from llm_rosetta import convert

request = {
    "model": "claude-sonnet-5-6",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100,
}

body = convert(request, target_provider="messages")
print(body)
```

模型名称必须是目标服务方支持的名称。Rosetta 转换请求数据，但不负责选择模型或发送请求。

## 使用中间表示

如果需要在转换过程中检查或修改 IR，可以直接使用转换器。

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

ir = ChatCompletionsConverter().request_from_provider(request)
body, warnings = MessagesConverter().request_to_provider(ir)
```

通过 `warnings` 检查转换中的信息损失。转换流式响应时，每个请求需要独立的流式上下文。

[使用转换器](../guide/converters.md) · [流式转换](../guide/streaming.md) · [IR 类型](../guide/ir-types.md)
