---
title: "转换管线"
---


转换管线将来源格式解码为 IR，再编码为目标格式。流式转换还需要维护各端的状态。

## 转换器结构

LLM-Rosetta 使用轴辐式（hub-and-spoke）架构，每个转换器负责特定 API 格式与共享 IR（Intermediate Representation）之间的双向转换。

![conversion-pipeline](/assets/zh-cn/images/conversion-pipeline.svg)

每个 chat 转换器位于 `packages/llm-rosetta/src/llm_rosetta/converters/llm/<name>/` 下；embedding、rerank 与 decision 转换器分别位于 `converters/embeddings/`、`converters/rerank/` 与 `converters/decisions/`。所有转换器都继承 `BaseConverter`。基类使用**组合模式**——子类通过类属性声明各关注点的 ops 类：

```text
converters/llm/<name>/
  converter.py      # 主转换器类（继承 BaseConverter）
  content_ops.py    # 内容块转换（文本、图片、refusal 等）
  message_ops.py    # 消息级转换（角色、多轮对话）
  tool_ops.py       # 工具定义、工具调用、工具结果
  config_ops.py     # 请求配置（temperature、top_p、流式选项）
  _constants.py     # 格式特定的常量
```

### 新代码放哪里

为已有格式添加新功能（如新的内容类型、新的字段）时，应在该转换器**对应的 ops 模块**中实现，而非写在独立的临时代码中。

尽可能复用 `converters/base/` 中的共享逻辑——基础模块提供了通用构建块：

| 基础模块 | 用途 |
|---------|------|
| `content.py` | 内容块辅助函数（文本、图片、refusal） |
| `messages.py` | 消息级工具函数 |
| `tools.py` | 工具定义和调用辅助函数 |
| `reasoning.py` | Reasoning/thinking 字段处理 |
| `schema.py` | JSON Schema 规范化 |
| `passthrough.py` | Provider 特定透传项 |
| `context.py` | `ConversionContext`（承载 shim、选项、状态） |

如果发现跨转换器重复逻辑，应考虑提取到基础模块中。

## 响应的两条腿

每个 dialect 都要回答一次 turn 两次：一次是完整的响应 body，一次是一串 stream 事件。
两者的 wire 形状并不相同——Anthropic 的 body 是 `content: [...]`，而它的 stream 是
`message_start` → `content_block_start` / `delta` / `stop` → `message_delta` →
`message_stop`——但它们承载同一份内容，而每一条必须在两边都成立的规则，过去都要写两遍。

`ir.primitives.expand_response()` 把一个 IR 响应转成"它的流会发出的事件序列"。于是
非流式 writer 可以是这个原语之上的**折叠**：逐事件驱动转换器自己的 stream writer，
再从它产出的东西里读出 body，而不是把同样的 item 再造一遍。今天唯一折叠的 dialect 是
`open_responses`——它原来的 body writer 自己构建每一个 output item，与构建同样 item 的
stream writer 并排，折叠去掉了这份重复。

其余四个 dialect 不折叠，理由是量出来的，不是风格偏好：

| Dialect | 它的 body writer 为什么不折叠 |
| --- | --- |
| `chat_completions` | body 用空格连接多个 text part、用换行连接多个 reasoning part；而流的内容块边界是空操作，折叠无法复现这两种连接。`logprobs` 和整条消息的 `annotations` 数组根本没有对应事件。 |
| `messages` | body 写整块的 `citations: null`、`cache_control` 和 `redacted_thinking`；流对其中一些事实换一种形状承载，另一些则完全不承载。body 还保持每个 IR part 一个 block，流可以做到，但 tail 还得把其余部分补回来。 |
| `google_generate` | body 写 image、file 和 audio part，而 `expand_response` 对它们没有事件。折叠会在无声中丢掉它们——这是本设计绝不能引入的一种丢失。 |
| `google_interactions` | body 带 `object` 和 ISO 格式的 `created` / `updated`，流一样都不带；refusal part 会映射成 API 没有定义的 step type。 |

原语的覆盖范围被钉住：当 IR 声明了一个既没有被赋予事件、又不在不可表示清单里的 part
类型时，`tests/test_expand.py` 会失败，因此未来的折叠无法在无人察觉的情况下丢掉一种
part 类型。跨腿 harness（`tests/converters/test_leg_agreement.py`）对每个 dialect 用 IR
的词汇比较两条腿——这正是折叠本来要达到的不变量。

### 另一个方向：把流折叠回响应体

`ir.primitives.fold_response_events()` 是这个原语的逆运算。它不是 writer；它是网关在
上游拒绝 `stream: false`（shim 的 `connection.stream_required`）时需要的东西：请求必须以
流式发出，而只要一次完整响应的客户端必须拿到一个。流处理器本来就把每个 chunk 转成 IR
事件，所以折叠这些事件就是答案，`ConversionPipeline.convert_stream_events()` 再把结果
交给普通的响应腿——自定义工具还原、工具改名还原、源 shim 的变换与源 writer 都是 JSON
路径上同一份代码，两者不可能给出不同答案。

往返就是那条性质：对跨腿表格里的每个 case，`fold(expand(turn))` 都等于 `turn`（用
harness 自己的 turn view 比较）。它拿不回来的是事件本身没有的东西——即上表逐个 dialect
列出的那些事实——所以折叠结果与流式回复一致，而不是服务方 JSON API 会返回的 body。

要让这条性质在单选项以外的情形也成立，先补了三件事：

- 一个块属于某个 choice。多于一个 choice 时，`content_block_start` 与
  `content_block_end` 带上 `choice_index`：折叠在 block_start 到达时就开部件，早于任何
  delta 说明它归谁，而过去每个块都开在默认的那个 choice 上。
- 拒绝语可能只在 finish 上出现。Chat 读取器把 `delta.refusal` 累加到 context，再把文本
  放进 `finish.provider_metadata.refusal_text`；而响应体把拒绝写成内容部件，所以没有块
  开过它时，折叠自己补出这个部件。Responses 的 writer 本来就会从同一份 metadata 合成这个
  部件（#1314，给没记下块的源方言），所以该轮自己写过部件时它跳过合成 —— 否则两处都声称
  同一个事实，字会出现在线上两次。这个记号记在「写过的字」上，而不是「开过的块」上：开了
  却一直空的拒绝块什么也没写，把它当成已写会让整轮一个拒绝都没有。
- 响应级回显字段是调用方补上的例外，见上一段。

其中一类事实调用方可以补上，这条桥就这么做。Chat 兼容的流会在每个 chunk 上重复它的
响应级回显字段——`service_tier`、`system_fingerprint`——因此 `FormatSpec` 用
`stream_echo_fields` 按格式声明它们，网关取每个字段第一次出现的值，
`fold_response_events(response=…)` 再放回去。没有这类字段的 dialect（Responses、
Messages）拿到的是空信封；流从未陈述过的字段保持缺失，而不是变成猜测。正因为如此，
折叠不会让 Chat 客户端拿到的比它取代的 Chat-only 合并器更少。

所有 dialect 共用同一套拼装。Chat Completions 这条桥最早出现，它重新合并该方言自己的
chunk（`proxy/stream_merge.py`）；与折叠实测比较，差异只有 writer 本来就会补上的字段
（`refusal: null`、`annotations: []`、`logprobs: null`）以及重新序列化后的参数空格，因此
删掉它，而不是留作回答同一个问题的第二种做法。面对只返回流式的上游的 Chat 客户端，现在
拿到的就是 Chat 上游本来会返回的那份响应体。

## Round-Trip 兼容性

所有转换路径必须保持 **round-trip 兼容性**。每个变更都必须针对以下场景进行测试：

- **A → IR → A**（同格式 round-trip）：转换为 IR 再转回相同格式，必须产生有效且语义等价的结果。不允许静默丢弃字段。
- **A → IR → B**（跨格式）：从一种格式转换为另一种格式，必须为目标格式产生有效输出，即使源格式存在没有直接对应的字段。
- **A → IR → B → IR → A**（完整 round-trip）：经过两次转换再转回的消息必须保持可用。这是网关的实际执行路径——请求在入站时转换，响应在出站时转换。

添加或修改转换器逻辑时，至少要编写覆盖前两个场景的测试。网关的跨格式路由依赖于所有转换器在 IR 语义上的一致性——一个转换器的 IR 输出出错，会导致其他所有转换器的级联失败。
