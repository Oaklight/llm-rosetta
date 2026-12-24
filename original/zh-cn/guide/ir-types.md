---
title: IR 类型
---

# IR 类型

IR 是转换器之间共享的 Python 字典结构。需要检查、修改或保存请求与响应时，可以直接操作 IR。类型注解基于 TypedDict，不提供运行时校验。

## 消息

```python
from llm_rosetta.ir.model import SystemMessage, UserMessage, AssistantMessage, ToolMessage
```

| 类型 | 角色 | 典型内容 |
|------|------|----------|
| `SystemMessage` | `"system"` | TextPart |
| `UserMessage` | `"user"` | TextPart、ImagePart、FilePart |
| `AssistantMessage` | `"assistant"` | TextPart、ToolCallPart、ReasoningPart |
| `ToolMessage` | `"tool"` | ToolResultPart |

### ToolMessage.batch_id

`ToolMessage` 支持一个可选的 `batch_id` 字段（`NotRequired[str]`）。
当一次 assistant 轮次产生多个工具调用时，所有对应的工具结果消息
可以共享同一个 `batch_id`，表示它们属于同一批次。这在消息级转换
中用于正确分组工具结果。

```python
from llm_rosetta.ir.model.messages import create_tool_message

msg = create_tool_message(
    tool_call_id="call_abc123",
    result='{"temperature": "72°F"}',
    batch_id="batch_xyz",
)
```

!!! note
    公开 API 导出的便捷函数 `create_tool_result_message()` 不会
    转发 `batch_id`。需要批次分组时，请直接使用 `create_tool_message()`。

## 内容部分

| 部分 | 描述 |
|------|------|
| `TextPart` | 纯文本内容 |
| `ImagePart` | 图片（URL 或 base64） |
| `FilePart` | 文件附件 |
| `ToolCallPart` | 模型发起的函数调用 |
| `ToolResultPart` | 工具执行结果（字符串或多模态内容） |
| `ReasoningPart` | 模型的思维链 |
| `RefusalPart` | 模型的拒绝回复 |
| `CitationPart` | 来源引用 |
| `AudioPart` | 音频内容 |

### ReasoningPart.signature 与 redacted_data

`ReasoningPart` 有两个用于不透明 provider 数据的可选字段，语义不同：

- **`signature`** —— 与可见推理文本**共存**的验证签名。对应 Anthropic
  `thinking.signature`、Google `thoughtSignature`、Google Interactions
  `thought.signature`。
- **`redacted_data`** —— **代替**可见文本的不透明内容块（加密或被编辑的
  推理内容），原样往返。对应 Anthropic `redacted_thinking.data` 以及
  OpenAI Responses/Chat 的 `encrypted_content`。

流式处理有自己专用的字段 `ReasoningDeltaEvent.encrypted_content`，不受此区分影响。

## IRRequest

```python
ir_request: IRRequest = {
    "model": "deepseek-flash",
    "messages": [...],          # Message 列表
    "system_instruction": [     # 可选的 list[TextPart]
        {"type": "text", "text": "You are a helpful assistant."},
    ],
    "tools": [...],             # 可选的 ToolDefinition 列表
    "tool_choice": "auto",      # 可选的 ToolChoice
    "generation": {             # 可选的 GenerationConfig
        "temperature": 0.7,
        "max_tokens": 1000,
    },
}
```

!!! note "`system_instruction` 始终为 `list[TextPart]`"
    即使是单个 system prompt 字符串也会被包装为 `[TextPart(type="text", text="...")]`。
    这种规范形式确保 block 级元数据（如 Anthropic prompt caching 的 `cache_hint`）
    可以在 IR 管线中流转，无需使用 union 类型。

### GenerationConfig 字段

所有字段均为可选（`total=False`）：

| 字段 | 类型 | 描述 | 提供方支持 |
|------|------|------|-----------|
| `temperature` | `float` | 采样温度 | 所有提供方 |
| `top_p` | `float` | Nucleus 采样（0.0–1.0） | 所有提供方 |
| `top_k` | `int` | Top-k 采样 | Anthropic、Google |
| `max_tokens` | `int` | 最大生成 token 数 | 所有提供方（映射到各提供方特定名称） |
| `stop_sequences` | `list[str]` | 停止序列 | 所有提供方 |
| `truncation` | `"auto" \| "disabled"` | 截断策略 | OpenAI Responses |
| `frequency_penalty` | `float` | 频率惩罚（−2.0 到 2.0） | OpenAI、Google |
| `presence_penalty` | `float` | 存在惩罚（−2.0 到 2.0） | OpenAI、Google |
| `logit_bias` | `dict[str, int]` | Logit 偏置 | OpenAI |
| `seed` | `int` | 随机种子 | OpenAI、Google |
| `logprobs` | `bool` | 返回 log 概率 | OpenAI |
| `top_logprobs` | `int` | 返回的 top log 概率数量 | OpenAI |
| `n` | `int` | 生成候选数量 | OpenAI、Google |

推理/思考配置详见 [ReasoningConfig](../guide/reasoning.md)。

## IRResponse

```python
ir_response: IRResponse = {
    "id": "...",
    "model": "deepseek-flash",
    "choices": [
        {
            "message": {...},       # AssistantMessage
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
    },
}
```

## 工具类型

```python
from llm_rosetta import ToolDefinition, ToolChoice

tool: ToolDefinition = {
    "type": "function",
    "name": "get_weather",
    "description": "获取指定位置的天气",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
        },
        "required": ["location"],
    },
    "strict": True,  # 可选：要求提供方校验参数
}
```

工具的身份是 `(name, tool_group)`。只有当来源把工具放在具名容器里时才有
`tool_group`，它正是把两个其他方面完全相同的工具区分开的东西。

`ToolChoice.allowed_tools` 把选择限定到具名工具，见
[工具操作——把选择限定到具名工具](../api/tool-ops.md#restricting-the-choice-to-named-tools)。

## 多模态工具结果

`ToolResultPart.result` 可以是字符串（纯文本）或内容部分列表（多模态）：

```python
# 纯文本工具结果
tool_msg = create_tool_result_message(call_id, '{"temperature": "72°F"}')

# 多模态工具结果（文本 + 图片）
tool_msg = create_tool_result_message(call_id, [
    {"type": "text", "text": "生成的图表："},
    {"type": "image", "image_data": {"data": "<base64>", "media_type": "image/png"}},
])
```

三个提供方（Anthropic、OpenAI Responses、Google Generate Content）原生支持多模态工具结果。OpenAI Chat 使用双重编码策略——工具消息中 `json.dumps()` 加上携带可视内容的合成用户消息——实现无损往返转换。

## 辅助函数

```python
from llm_rosetta import (
    extract_text_content,
    extract_all_text,
    extract_tool_calls,
    create_tool_result_message,
)

# 仅从 TextPart 内容中提取文本
text = extract_text_content(message)

# 从 TextPart 和 ReasoningPart 中提取文本
# （适用于思考模型如 gemini-3.8-flash）
text = extract_all_text(message)

# 从消息中提取工具调用
tool_calls = extract_tool_calls(message)

# 创建工具结果消息（字符串或多模态列表）
tool_msg = create_tool_result_message(tool_call_id, result)
```
