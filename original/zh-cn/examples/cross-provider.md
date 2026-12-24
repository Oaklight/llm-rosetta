---
title: 跨提供方对话
---

# 跨提供方对话

此示例展示了在两个不同 LLM 提供方之间交替进行多轮对话，使用 LLM-Rosetta 实现消息的无缝转换。

## 概念

```mermaid
sequenceDiagram
    participant U as User
    participant H as IR History
    participant A as Provider A
    participant B as Provider B
    U->>A: Turn 1 request
    A->>H: IR response → append
    U->>H: Turn 2 (new message)
    H->>B: IR → Provider B request
    B->>H: IR response → append
    U->>H: Turn 3 (new message)
    H->>A: IR → Provider A request
    A->>H: IR response → append
```

对话历史以 IR 格式维护。每次 API 调用前，完整历史被转换为目标提供方的格式。

## 示例：DeepSeek ↔ Anthropic

安装可选 SDK：`pip install openai anthropic`，并设置 `DEEPSEEK_API_KEY` 和 `ANTHROPIC_API_KEY`。

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter
from llm_rosetta.ir.model import extract_text_content, IRRequest
import os
from openai import OpenAI
from anthropic import Anthropic

deepseek_client = OpenAI(base_url="https://api.deepseek.com", api_key=os.environ["DEEPSEEK_API_KEY"])
anthropic_client = Anthropic()

chat_conv = ChatCompletionsConverter()
anthropic_conv = MessagesConverter()

# 以 IR 格式维护历史
ir_messages = []

def chat(user_text: str, use_provider: str = "deepseek"):
    # 添加用户消息到 IR 历史
    ir_messages.append({
        "role": "user",
        "content": [{"type": "text", "text": user_text}],
    })

    # 构建 IR 请求
    ir_request: IRRequest = {
        "model": "deepseek-flash" if use_provider == "deepseek" else "claude-sonnet-5-6",
        "messages": ir_messages,
        "generation": {"temperature": 0.7, "max_tokens": 1000},
    }

    # 转换为提供方格式并调用 API
    if use_provider == "deepseek":
        req, _ = chat_conv.request_to_provider(ir_request)
        response = deepseek_client.chat.completions.create(**req)
        ir_resp = chat_conv.response_from_provider(response.model_dump())
    else:
        req, _ = anthropic_conv.request_to_provider(ir_request)
        response = anthropic_client.messages.create(**req)
        ir_resp = anthropic_conv.response_from_provider(response.model_dump())

    # 将助手响应追加到历史
    assistant_msg = ir_resp["choices"][0]["message"]
    ir_messages.append(assistant_msg)

    return extract_text_content(assistant_msg)

# 在提供方之间交替
print(chat("你好！", "deepseek"))
print(chat("请告诉我更多。", "anthropic"))
print(chat("谢谢！", "deepseek"))
```
