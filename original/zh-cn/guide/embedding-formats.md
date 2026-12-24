---
title: Embedding API 格式
---

# Embedding API 格式

Embedding API 把文本转成稠密向量，用于语义搜索、聚类和分类。虽然 OpenAI 的格式算是**事实标准**，但 Google Generate Content 和 Cohere 的差异还是不小。

LLM-Rosetta 识别出 **6 个格式族**，覆盖主流 embedding 提供方。每种格式有专用 converter，通过 IR 做跨提供方转换。

## 库级用法

```python
from llm_rosetta.converters.embeddings.openai import OpenAIEmbeddingConverter
from llm_rosetta.converters.embeddings.jina import JinaEmbeddingConverter

openai_conv = OpenAIEmbeddingConverter()
jina_conv = JinaEmbeddingConverter()

# OpenAI embedding 请求
openai_request = {
    "model": "text-embedding-3-small",
    "input": ["Hello world", "Goodbye world"],
}

# OpenAI → IR → Jina
ir_request = openai_conv.request_from_provider(openai_request)
jina_request, warnings = jina_conv.request_to_provider(ir_request)
```


## 概览

| 格式族 | 输入字段 | 任务类型字段 | 维度字段 | 响应向量 | 编码格式 |
|-------|---------|------------|---------|---------|---------|
| OpenAI | `input` | — | `dimensions` | `data[].embedding` | `float`, `base64` |
| Google Generate Content | `content`（Content/Parts） | `taskType` | `outputDimensionality` | `embedding.values` | 仅 `float` |
| Cohere | `texts` | `input_type` | `output_dimension` | `embeddings.{type}[][]` | `float`, `base64`, `int8`, `uint8`, `binary`, `ubinary` |
| Voyage | `input` | `input_type` | `output_dimension` | `data[].embedding` | `float`, `base64`, `int8`, `uint8`, `binary`, `ubinary` |
| Jina | `input` | `task` | `dimensions` | `data[].embedding` | `float`, `base64`, `binary`, `ubinary` |
| MiniMax | `texts` | `type`（必需） | —（忽略） | `vectors` | 仅 `float` |

## Provider 族谱

| 格式族 | 使用者 |
|-------|-------|
| **OpenAI** | OpenAI, Azure OpenAI, DeepSeek, Together AI, Fireworks 及大多数 OpenAI 兼容平台 |
| **Google Generate Content** | Google Gemini, Vertex AI |
| **Cohere** | Cohere（v2 API） |
| **Voyage** | Voyage AI |
| **Jina** | Jina AI |
| **MiniMax** | MiniMax（国内 `api.minimaxi.com`，国际 `api.minimax.io`） |

## 请求格式

### OpenAI（事实标准）

```json
{
  "model": "text-embedding-3-small",
  "input": ["hello world", "another text"],
  "encoding_format": "float",
  "dimensions": 512,
  "user": "user-1234"
}
```

### Google Generate Content

单文本 — `embedContent`：

```json
{
  "content": {"parts": [{"text": "hello world"}]},
  "taskType": "RETRIEVAL_DOCUMENT",
  "title": "Document Title"
}
```

批量 — `batchEmbedContents`：

```json
{
  "requests": [
    {"model": "models/text-embedding-004", "content": {"parts": [{"text": "text 1"}]}, "taskType": "RETRIEVAL_QUERY"},
    {"model": "models/text-embedding-004", "content": {"parts": [{"text": "text 2"}]}, "taskType": "RETRIEVAL_QUERY"}
  ]
}
```

### Cohere

```json
{
  "model": "embed-v4.0",
  "texts": ["hello world", "another text"],
  "input_type": "search_document",
  "embedding_types": ["float"],
  "truncate": "END",
  "output_dimension": 1024
}
```

### Voyage

```json
{
  "model": "voyage-4-large",
  "input": ["hello world", "another text"],
  "input_type": "document",
  "output_dtype": "float",
  "encoding_format": null,
  "output_dimension": 1024,
  "truncation": true
}
```

### Jina

```json
{
  "model": "jina-embeddings-v5-omni-small",
  "input": ["hello world", "another text"],
  "task": "retrieval.passage",
  "embedding_type": "float",
  "dimensions": 512,
  "normalized": true
}
```

### MiniMax

```json
{
  "model": "embo-01",
  "texts": ["hello world", "another text"],
  "type": "db"
}
```

`type` 是必填字段，取值为 `db`（文档）或 `query`；OpenAI 形状的请求体（`input`）会被拒绝，返回 `base_resp.status_code 2013`。

### 关键请求差异

| 字段 | OpenAI | Google | Cohere | Voyage | Jina | MiniMax |
|------|--------|--------|--------|--------|------|---------|
| 输入 | `input: string[]` | `content: {parts}` | `texts: string[]` | `input: string[]` | `input: string[]` | `texts: string[]` |
| 任务类型 | — | `taskType` | `input_type`（必需） | `input_type` | `task` | `type`（必需） |
| 维度 | `dimensions` | `outputDimensionality` | `output_dimension` | `output_dimension` | `dimensions` | —（忽略） |
| 截断 | — | `autoTruncate`（bool） | `truncate`（枚举） | `truncation`（bool） | `truncate`（bool） | — |

## 响应格式

### OpenAI 格式

使用者：OpenAI, Azure OpenAI, DeepSeek, Together AI 及大多数 OpenAI 兼容平台

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "embedding": [0.0023, -0.009, ...], "index": 0},
    {"object": "embedding", "embedding": [0.0051,  0.012, ...], "index": 1}
  ],
  "model": "text-embedding-3-small",
  "usage": {"prompt_tokens": 8, "total_tokens": 8}
}
```

### Google Generate Content 格式

单文本响应：

```json
{
  "embedding": {"values": [0.123, -0.456, ...]},
  "usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 5}
}
```

批量响应：

```json
{
  "embeddings": [
    {"values": [0.123, -0.456, ...]},
    {"values": [0.789, -0.012, ...]}
  ]
}
```

**特点：**

- 没有 `object`/`data`/`index` 包装 —— 向量直接在 `embedding.values` 中
- 模型名在 URL 路径中，不在响应体中
- 用量在 `usageMetadata` 中（`promptTokenCount`、`totalTokenCount`）；批量响应没有 `usageMetadata`
- 仅支持 float 输出，不支持编码格式控制

### Cohere 格式

```json
{
  "id": "da6e531f-54c6-4a73-bf92-f60566d8d753",
  "embeddings": {
    "float": [[0.016, -0.008, ...], [0.031, 0.045, ...]]
  },
  "texts": ["hello world", "another text"],
  "meta": {
    "billed_units": {"input_tokens": 10.0},
    "tokens": {"input_tokens": 10.0, "output_tokens": 0.0}
  }
}
```

**特点：**

- 向量在 `embeddings.{type}[][]` 中 —— 按 embedding 类型分组的 **dict-of-lists**
- 可以在一次请求中同时请求多种 embedding 类型（如 `["float", "int8"]`）
- 没有逐向量的 `index` 字段 —— 顺序与输入一致
- 有唯一的 `id` 字段和 `texts` 回显

### Voyage 格式

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "embedding": [-0.0167, 0.0269, ...], "index": 0}
  ],
  "model": "voyage-4-large",
  "usage": {"total_tokens": 8}
}
```

**特点：**

- 与 OpenAI 兼容的响应结构
- 将 `output_dtype`（数据类型）与 `encoding_format`（序列化格式）分离 —— 两个正交维度
- 用量仅报告 `total_tokens`（无 `prompt_tokens`）

### Jina 格式

```json
{
  "model": "jina-embeddings-v5-omni-small",
  "object": "list",
  "usage": {"total_tokens": 15, "prompt_tokens": 10},
  "data": [
    {"object": "embedding", "embedding": [0.123, -0.456, ...], "index": 0}
  ]
}
```

**特点：**

- 与 OpenAI 兼容的响应结构
- 支持多模态输入（图像、视频、音频、PDF）—— 尚未纳入 IR
- 支持多向量（ColBERT）输出（`return_multivector`）—— 尚未纳入 IR
- 有独特的 `late_chunking` 和 `normalized` 选项

### MiniMax 格式

```json
{
  "vectors": [[0.018, 0.011, ...], [0.004, -0.021, ...]],
  "total_tokens": 8,
  "base_resp": {"status_code": 0, "status_msg": "success"}
}
```

**特点：**

- 向量在 `vectors[][]` 中 —— 没有 `object`/`data`/`index` 包装，也不回显模型名
- token 计数在顶层（`total_tokens`），不在 `usage` 对象下
- **错误以 HTTP 200 返回**：判定在 `base_resp.status_code` 中（`0` 为成功，`2013` 为参数错误）。网关读取该字段，返回 `502` 且 `error.type` 为 `"upstream_error"`，而不是把空结果当成功返回。

## 任务类型归一化

各 provider 对相同语义概念使用不同名称。IR 将它们归一化：

| IR 规范值 | OpenAI | Google | Cohere | Voyage | Jina | MiniMax |
|----------|--------|--------|--------|--------|------|---------|
| `retrieval_query` | — | `RETRIEVAL_QUERY` | `search_query` | `query` | `retrieval.query` | `query` |
| `retrieval_document` | — | `RETRIEVAL_DOCUMENT` | `search_document` | `document` | `retrieval.passage` | `db` |
| `semantic_similarity` | — | `SEMANTIC_SIMILARITY` | — | — | `text-matching` | — |
| `classification` | — | `CLASSIFICATION` | `classification` | — | `classification` | — |
| `clustering` | — | `CLUSTERING` | `clustering` | — | `clustering` | — |
| `question_answering` | — | `QUESTION_ANSWERING` | — | — | — | — |
| `fact_verification` | — | `FACT_VERIFICATION` | — | — | — | — |
| `code_retrieval_query` | — | `CODE_RETRIEVAL_QUERY` | — | — | `code.query` | — |
| `code_retrieval_document` | — | — | — | — | `code.passage` | — |

!!! note
    OpenAI 没有任务类型的概念 —— 从/向 OpenAI 格式转换时，该字段直接省略。

!!! note
    MiniMax 只有两种任务类型，且 `type` 必填。IR 中其余任务类型在 MiniMax 没有对应值，发送时用 `db`（服务方对存储文本的默认值）。

## 编码格式归一化

| IR 规范值 | OpenAI | Google | Cohere | Voyage | Jina | MiniMax |
|----------|--------|--------|--------|--------|------|---------|
| `float` | `float` | （固定） | `float` | `float` | `float` | （固定） |
| `base64` | `base64` | — | `base64` | `base64` | `base64` | — |
| `int8` | — | — | `int8` | `int8` | — | — |
| `uint8` | — | — | `uint8` | `uint8` | — | — |
| `binary` | — | — | `binary` | `binary` | `binary` | — |
| `ubinary` | — | — | `ubinary` | `ubinary` | `ubinary` | — |

!!! note
    Voyage 将 `output_dtype`（值的数据类型）与 `encoding_format`（序列化格式）分离。IR 将这两个维度合并为单一的 `encoding_format` 轴。Cohere 支持在一次请求中同时请求多种 embedding 类型，这属于 provider 特有行为，通过 `provider_extensions` 处理。

## IR 映射

LLM-Rosetta 将六种格式归一化到统一的 IR：

| Provider 字段 | IR 字段 | 说明 |
|--------------|--------|------|
| `input` / `texts` / `content.parts` | `input` | 归一化为 `list[str]` |
| `taskType` / `input_type` / `task` / `type` | `task_type` | 见任务类型归一化表 |
| `dimensions` / `outputDimensionality` / `output_dimension` | `dimensions` | 整数 |
| `encoding_format` / `embedding_types` / `output_dtype` / `embedding_type` | `encoding_format` | IR 枚举中的单个值 |
| `truncation` / `truncate` / `autoTruncate` | `truncation` | 简化为布尔值 |
| `data[].embedding` / `embedding.values` / `embeddings.{type}[][]` / `vectors` | `data[].embedding` | OpenAI 风格的列表 |

### 用量归一化

| Provider | `total_tokens` 来源 | `prompt_tokens` 来源 | 丢弃的字段 |
|----------|-------------------|---------------------|-----------|
| OpenAI | `usage.total_tokens` | `usage.prompt_tokens` | — |
| Google | `usageMetadata.totalTokenCount` | `usageMetadata.promptTokenCount` | 批量响应没有 `usageMetadata` |
| Cohere | `meta.tokens.input_tokens`（推导） | `meta.tokens.input_tokens` | `meta.billed_units.*` |
| Voyage | `usage.total_tokens` | — | — |
| Jina | `usage.total_tokens` | `usage.prompt_tokens` | `image_tokens`, `audio_tokens`, `video_tokens` |
| MiniMax | `total_tokens`（顶层） | `total_tokens`（顶层） | `base_resp` |

## 跨 Provider 转换

以 IR 为枢纽，任意格式之间可以互相转换：

```mermaid
flowchart LR
    A[OpenAI request] --> IR((IR))
    IR --> B[Google request]
    IR --> C[Cohere request]
    IR --> D[Voyage request]
    IR --> E[Jina request]
    IR --> F[MiniMax request]
```

信息损失边界：

- **Any → Google**：`encoding_format` 被丢弃（Google 仅支持 float）
- **Any → OpenAI**：`task_type` 被丢弃（OpenAI 没有任务类型概念）
- **Cohere 多格式 → IR**：仅选择一种 embedding 类型；其他需要 `provider_extensions`
- **Any → MiniMax**：`encoding_format` 与 `dimensions` 被丢弃（MiniMax 只返回 float，向量固定 1536 维）；在 `db`/`query` 之外的任务类型发送为 `db`
- **用量**：Cohere 的 `billed_units` 和 Jina 的多模态 token 细分不保留在 IR 中

## 尚未纳入 IR 的特性

以下 provider 特有功能不在当前 IR 范围内，可通过 `provider_extensions` 透传：

- **多模态输入**：Cohere 图像, Jina 视频/音频/PDF
- **多向量 / ColBERT**：Jina `return_multivector`（逐 token 嵌入）
- **延迟分块**：Jina `late_chunking`（跨块上下文保留）
- **归一化控制**：Jina `normalized`（L2 归一化输出向量）
- **文档标题**：Google `title`（提升 `RETRIEVAL_DOCUMENT` 检索质量）
- **Cohere 多格式**：同时请求 `["float", "int8"]`
