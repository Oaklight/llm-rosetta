---
title: 批处理 API
---

# 批处理 API

批处理把一组请求作为一个任务提交，稍后再取回结果。它是任务范式，不是聊天的一种变体：
其中没有任何流式，逐条转换就是普通的聊天转换。网关接受三家厂商的批处理接口，使用
客户端自己的格式，并按解析出的提供方声明，用三种方式之一来服务：中继、跨方言代理或
模拟。

## 库 API { #library }

编解码器属于 core 发行版，离线、无状态、不访问网络。逐条转换就是该格式的普通转换器；
这些函数只负责容器的打包与解包：

```python
from llm_rosetta.batch import (
    batch_results_to_ir, batch_to_ir, ir_to_batch, ir_to_batch_results,
)

items = list(batch_to_ir("messages", container))          # 请求容器 → IR
lines = ir_to_batch("open_responses", items)              # IR → JSONL 行
results = list(batch_results_to_ir("google_generate", body))  # 结果 → IR
body = ir_to_batch_results("chat_completions", results)   # IR → 结果行
```

| 名称 | 方向 |
| --- | --- |
| `batch_to_ir(format, container, *, dialect=None, model="")` | 请求容器 → `BatchItem` |
| `ir_to_batch(format, items, *, dialect=None, endpoint=None)` | `BatchItem` → 请求容器 |
| `batch_results_to_ir(format, container, *, dialect=None)` | 结果容器 → `BatchResultItem` |
| `ir_to_batch_results(format, results, *, dialect=None)` | `BatchResultItem` → 结果容器 |
| `job_from_provider(format, body)` | 方言的任务对象 → IR `BatchJob` |
| `render_job_state(format, state)` / `render_job_counts(format, counts)` | 归一化信封 → 方言自己的措辞 |
| `batch_spec_and_codec(format, *, dialect=None)` | 某格式的批处理记录与编解码模块 |

读取函数都是生成器，遇到无法成为条目的行会产出 `BatchReadError`，因此大文件里的一行
坏数据不会中断整个读取。`dialect` 用于选择 Gemini 的文件变体（`gemini_file`）；指定
其他格式的方言会被拒绝。`google_interactions` 的每个入口都抛出
`UnsupportedBatchFormat`，因为“没有记录”就是它的记录。任务类型（`BatchJob`、
`BatchItem`、`BatchResultItem`、`BatchItemError`、`BatchItemCounts`、`BatchJobState`、
`BatchMode`）位于 IR（`llm_rosetta.ir.model`）。


## 方言与格式 { #dialects-and-formats }

每种格式至多有一个原生批处理方言，记录在它的批处理记录上。没有记录的格式没有批处理
接口。

| 格式 | 方言 | 请求容器 | 结果关联 |
| --- | --- | --- | --- |
| `chat_completions`、`open_responses` | `openai_file` | 通过 Files API 上传的 JSONL 文件 | `custom_id` |
| `messages` | `anthropic_inline` | 一个内联的 `requests` 数组 | `custom_id` |
| `google_generate` | `gemini_inline`（默认）或 `gemini_file` | 内联的 `batch.input_config.requests`，或上传的 JSONL 文件 | 位置 |
| `google_interactions` | 无 | — | — |

`openai_file` 按端点参数化：批处理行里写明 `/v1/chat/completions` 或 `/v1/responses`。
Gemini 是唯一结果容器不带键的方言，因此按序号关联；其他方言一律按客户端提供的
`custom_id` 关联，从不按行序。

## 客户端接口 { #client-surfaces }

网关原样暴露厂商接口，客户端 SDK 像对厂商本身一样与它对话。

| 接口 | 路由 |
| --- | --- |
| OpenAI | `POST /v1/files`（`purpose=batch`）、`GET /v1/files`、`GET /v1/files/{id}`、`GET /v1/files/{id}/content`、`DELETE /v1/files/{id}`；`POST /v1/batches`、`GET /v1/batches`、`GET /v1/batches/{id}`、`POST /v1/batches/{id}/cancel` |
| Anthropic | `POST /v1/messages/batches`、`GET /v1/messages/batches`、`GET /v1/messages/batches/{id}`、`POST /v1/messages/batches/{id}/cancel`、`GET /v1/messages/batches/{id}/results` |
| Google | `POST /v1beta/models/{model}:batchGenerateContent`；`GET /v1beta/batches/{id}`、`POST /v1beta/batches/{id}:cancel`、`GET /v1beta/batches`（Google 客户端使用 `/v1` 时同样提供） |

提供方的选择按接口而不是按批处理 id。OpenAI 接口汇集所有 shim 声明了原生批处理方言的
`chat_completions` 与 `open_responses` 提供方；Anthropic 接口汇集 `messages` 提供方，
Google 接口汇集 `google_generate` 提供方。只有一个候选时隐式使用它，而且每次请求都
重新解析，不按 id 记忆。没有候选时以该接口自己的错误信封返回 `400`（“没有已配置的
提供方声明该格式的原生批处理接口”）；多于一个时同样返回 `400`，并要求用
`?provider=<name>` 指定。Gemini 的创建调用还带模型路径段，因此先按 `models` 解析，
与聊天路由一致。模拟通道永远不是中继候选。

## 批处理的三种运行方式 { #three-ways }

### 同方言：中继 { #relay }

解析出的提供方讲客户端自己的方言时，网关原样中继这次调用。没有转换，也没有任务表：
上游的任务 id **就是**客户端的任务 id。鉴权、密钥轮换、连接重试、请求日志、指标与
用量统计都与聊天路径一致，请求日志的 profile 记录 `batch_mode: relay` 与上游任务 id。

### 跨方言：代理 { #proxy }

批处理里的模型路由到另一种方言的提供方时，网关保存一份映射——客户端批处理 id →
提供方、上游批处理 id、客户端与上游格式、端点、过期时间——并在两个方向上转换：

- 创建：客户端容器读成 IR 条目，写成上游方言的容器后提交；
- 轮询：上游状态词汇映射到归一化状态，再用客户端自己的措辞渲染；
- 结果：每个上游条目先转回 IR，再转成客户端方言，并保留客户端自己的 `custom_id`。

一个批处理里的条目若指向不同提供方的模型，会以 `400` 拒绝而不是拆分：混在一起会让
计数、过期与计费都无法解释。映射在网关重启后仍然有效；同一客户端密钥与同一 body 的
重复创建不会提交第二个上游任务。上游任务过期时，以客户端方言自己的过期错误行呈现。

### 没有批处理 API：模拟 { #emulation }

声明 `batch: {dialect: emulated}` 的提供方没有批处理 API；网关自己运行这个批处理，
把每个条目送进普通的聊天流水线。条目可以是跨格式的：每一条都像普通请求一样转换。
任务以行集形式存放在任务存储里，因此会出现在**后台任务**页的 *Requests* 视图
（`batch.*` 命名空间），重启后从逐条记录恢复而不是从头再来，单条遇到 `429`/`5xx`
时按退避重试且不阻塞其余条目，窗口结束时把未完成的条目标为过期。取消会排空队列并把
剩余条目标为已取消。

## 客户端看到什么 { #what-the-client-sees }

客户端读到的一切都保持它自己的方言：任务对象、状态词、计数、输出与错误容器、逐条错误
行以及过期时间。部分完成沿用该方言自己的终态词；部分性由计数与逐条结果承载，因为并非
每个方言都发布“部分完成”状态。

模拟任务会明确标示，因为这是计费事实：OpenAI 形状的任务携带
`metadata: {"mode": "emulated"}`，Messages 或 Gemini 形状的任务携带顶层 `mode` 字段。
原生任务（中继或跨方言）没有这个标记。

## 在 shim 中声明批处理接口 { #batch-declaration }

批处理能力是提供方的事实，从不从 wire family 推断：一个 OpenAI 形状的厂商并不自动是
批处理厂商。在 shim 的 `provider.yaml` 里声明：

```yaml
batch:
  dialect: openai_file      # anthropic_inline、gemini_inline、gemini_file 或 emulated
  supports_files: true      # 上游的 Files API 可用于上传
  # create_path / retrieve_path / cancel_path / results_path 可覆盖方言的文档路径
```

加载器强制的规则：

- 方言必须是该 shim 自己的 `(model_type, format)` 批处理记录所提供的，通道不能误用
  其他格式的容器；
- `emulated` 只作为这项声明被接受——它不是一种编解码器；
- 未声明的 shim 即为 **none**：它的批处理调用返回该 wire family 的 `400` 信封，绝不
  静默降级为模拟。声明从 shim 读取，没有按提供方的配置覆盖。

见[提供方 Shim](shims.md#batch-declaration)。

## 模拟批处理的设置 { #emulated-batch-settings }

模拟是按提供方选择的，并且消耗交互池——每个条目都是普通请求——因此默认值刻意很低：

```jsonc
{
  "emulated_batch": {
    "max_items": 500,        // 一个模拟批处理最多携带的条目数
    "max_bytes": 5000000,    // 一个模拟批处理最多携带的请求字节数
    "window_seconds": 86400, // 超过此时长，未完成条目标为过期
    "attempts": 3,           // 每个条目在生成失败行之前的尝试次数
    "concurrency": 4,        // 每个提供方的并发请求数
    "workers": 2             // 同时运行的模拟批处理数
  }
}
```

!!! warning "模拟有不同的成本模型"
    模拟批处理**没有批处理折扣**，也**没有独立的批处理限流池**。每个条目消耗正常
    配额与正常的交互池。任务上的 `mode` 标记就是告诉客户端它付了全价的信号。只有
    明确需要时，才把上面的上限调到能容纳 50,000 个条目。

配置节的说明见[批处理设置](../gateway/configuration.md#batch)。

## 限制 { #limits }

厂商限制适用于中继或代理的批处理，网关会在转发前检查它能检查的部分：

| 方言 | 条目数 | 容器大小 | 窗口 | 结果保留 |
| --- | --- | --- | --- | --- |
| `openai_file` | 50,000 | 200 MiB | 24 h | 30 天（可选 1 小时 – 30 天） |
| `anthropic_inline` | 100,000 | 256 MiB | 24 h | 29 天 |
| `gemini_inline` | — | 内联 20 MiB | 目标 24 h | 在任务上（`dest.inlinedResponses`） |
| `gemini_file` | — | 厂商文件上限 | 目标 24 h | 任务所指的文件 |

有两个网关设置在厂商看到上传之前就设了界：`server.max_body_size`（默认 50 MB）作用于
所有路由，批处理的文件上传另有 256 MiB 上限。上传会先缓冲——前 4 MiB 留在内存，之后转入
临时文件——再从该缓冲交给上游，因此网关内存不随文件大小增长：要接受超过 50 MB 默认上限
的文件，把 `server.max_body_size` 调到文件大小以上。内联创建路由（`/v1/messages/batches`
与 Gemini 的 `:batchGenerateContent`）仍整块读取 body，因为跨方言创建需要解析并转换
整个容器，保持 64 MiB 上限。超过任一上限的批处理会得到 `413`，而不是半截中继的上传。
**下载**方向同样是流式的。

## 批处理不是什么 { #not }

- **不是流式。** 没有方言在批处理内接受 `stream: true`，SSE 层未改动。
- **不是 Vertex AI `batchPredictionJobs`。** BigQuery/GCS 源与目标属于另一种产品，
  资源模型不同。
- **不是自动回退。** 未声明的提供方回答 `unsupported`；模拟是一项声明，不是降级。
- **不混合。** 一个任务从不混用原生与模拟条目。
- **不放路由信息。** 网关从不把路由或转换元数据写进 `custom_id`。
