---
title: "配置与能力"
---


## 推理配置 { #reasoning-configuration }

从 v0.6.8 起，shim 可以通过 `provider.yaml` 中的 `reasoning` 段声明推理能力配置。运行时由 `apply_reasoning_config()` 读取该配置，替代了之前硬编码在各转换器中的 effort 降级逻辑。

### ReasoningCapability 字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `disabled` | `"omit"` \| `"thinking_disabled"` \| `"thinking_budget_zero"` | `mode: disabled` 时的序列化策略：`omit` 不发送任何参数，`thinking_disabled` 发送 `{"thinking": {"type": "disabled"}}`，`thinking_budget_zero` 发送 `{"thinking_config": {"thinking_budget": 0}}` |
| `effort_field` | `"reasoning_effort"` \| `"reasoning.effort"` \| `"output_config.effort"` \| `"thinking_level"` \| `"none"` | effort 值在提供方请求中的序列化位置；`"none"` 表示提供方不支持 effort |
| `max_effort` | `EffortLevel` \| `null` | 最高允许的归一化 effort 级别；超过此值的 effort 会被截断到该级别 |
| `thinking_type` | `"enabled"` \| `"adaptive"` \| `null` | 强制 `thinking.type` 为该值；`null` 表示不覆盖 |
| `effort_map` | `dict[str, str]` | 从归一化 IR effort 到提供方特定 effort 字符串的映射 |

### 配置示例

=== "Anthropic"

    ```yaml
    # provider.yaml
    reasoning:
      disabled: thinking_disabled
      effort_field: output_config.effort
      effort_map:
        minimal: low
        low: low
        medium: medium
        high: high
        xhigh: xhigh
        max: max
    ```

=== "OpenAI"

    ```yaml
    # provider.yaml
    reasoning:
      disabled: omit
      effort_field: reasoning_effort
      max_effort: high
      effort_map:
        minimal: minimal
        low: low
        medium: medium
        high: high
        xhigh: high
        max: high
    ```

### 按模型覆盖（`model_overrides`）

当同一提供方下不同模型有不同推理能力时，使用 `model_overrides` 声明按模型的配置。每个覆盖项继承提供方级默认值，按**上游模型 ID**（别名解析后）为键：

```yaml
name: argo--messages
model_type: llm
format: messages
reasoning:
  thinking_type: enabled       # 大多数模型的默认值
  effort_map: { ... }
  model_overrides:
    claudeopus47:
      thinking_type: adaptive  # Vertex AI 要求 adaptive
```

网关在别名解析后确定上游模型 ID（如 `argo:claude-opus-4.7` → `claudeopus47`），并应用匹配的覆盖配置。

### 运行机制

当网关代理处理请求时：

1. `_inject_shim_reasoning()` 从目标提供方的 shim 中提取 `ReasoningCapability`，注入转换上下文的 `ctx.options["reasoning_cap"]`。如果上游模型有 `model_overrides` 条目，则使用该覆盖配置
2. 各转换器的 `request_to_provider` 将 `reasoning_cap` 传给 `ir_reasoning_config_to_p`
3. `ir_reasoning_config_to_p` 委托给 `apply_reasoning_config()`，按 shim 配置执行：
    - 输入归一化（`none` → disabled）
    - disabled 序列化（按 `cap.disabled` 策略）
    - effort 截断（按 `cap.max_effort`）
    - effort 映射（按 `cap.effort_map`）
    - `thinking_type` 覆盖（如强制 `enabled` → `adaptive`，用于 Vertex AI 模型）
    - 结构化传透（mode、budget_tokens 等提供方特定字段）

没有声明 `reasoning` 段的 shim 使用基础转换器类型的内置默认配置。

!!! note "安全机制：`thinking_type: enabled` 但缺少 `budget_tokens`"
    Anthropic 要求 `thinking.type = "enabled"` 时必须提供 `budget_tokens`。如果 `thinking_type: enabled` 覆盖生效但请求中没有 `budget_tokens`，helper 会自动回退到 `"adaptive"` 以避免产出不合法的请求。
## 能力标志

除推理配置外，shim 还可以声明影响转换器行为的提供方级能力标志：

| 字段 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `tools.custom_tools` | `bool` | `False` | 提供方 API 是否原生支持 `{type: "custom"}` 工具定义。`False` 时，自定义工具降级为函数包装并合成 JSON schema。 |
| `hoist_system_messages` | `bool` | `True` | 将对话中间的 system/developer 消息改写为 user 角色 `[System: ...]` 信封，保持 prompt cache 前缀稳定。 |
| `tools.multimodal_result` | `bool \| None` | `None` | 提供方是否原生支持工具结果中的多模态内容（图片、文件）。`None` 使用转换器的类级默认值。`True` 强制原生透传；`False` 强制双重编码（文本回退 + 合成 user 消息）。 |
| `tools.tool_call_parser` | `string \| None` | `None` | 响应侧的文本工具调用救援方言（`hermes`、`mistral`、`llama3_json`、`qwen3_xml`、`kimi_k2`、`xml_invoke`、`json_fence`）。仅当请求声明了工具且该轮没有结构化调用时运行；未知值在加载时被拒绝。 |
| `tools.tool_call_renderer` | `string \| None` | `None` | 请求侧的渲染方言，用于历史工具调用（以及该方言所需的工具结果）。id 与 `tools.tool_call_parser` 相同且彼此独立；未知值在加载时被拒绝。 |

`provider.yaml` 示例：

```yaml
name: my-provider
model_type: llm
format: chat_completions
tools:
  custom_tools: true
  multimodal_result: false
hoist_system_messages: true
```

这些标志在转换时注入 `ConversionContext.options`，转换器无需知道当前使用的是哪个 shim 即可查询。

### 文本工具调用的救援与渲染 { #tool-call-dialects }

有些聊天模板没有结构化的工具调用字段：模型把调用写进了文本。shim 可以用
`tools.tool_call_parser` 选择在响应侧把这段文本解析回工具调用，并可以独立地用
`tools.tool_call_renderer` 选择在请求侧把历史调用按同一方言写回。加载器和发布的
schema 会拒绝下表中不存在的方言 id：

| 方言 | 线上形式 | 请求侧的工具结果标记 |
|------|----------|----------------------|
| `hermes` | `tool_call` JSON 行 | `<tool_response>` user 消息 |
| `mistral` | `TOOL_CALLS` JSON 数组行 | `[TOOL_RESULTS]` user 消息 |
| `llama3_json` | `python_tag` JSON 行 | 保留为普通 `role: "tool"` 消息 |
| `qwen3_xml` | Qwen3 XML function 块 | `<tool_response>` user 消息 |
| `kimi_k2` | Kimi K2 tool-calls 段 | `## Return of NAME` user 消息 |
| `xml_invoke` | XML invoke 块 | `<function_results>` user 消息 |
| `json_fence` | 围栏 JSON 对象 | 保留为普通 `role: "tool"` 消息 |

一次 `get_weather` 调用（参数 `{"city": "Paris"}`）的精确形式：

```text
hermes      <tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>
mistral     [TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]
llama3_json <|python_tag|>{"name": "get_weather", "arguments": {"city": "Paris"}}
qwen3_xml   <tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>
kimi_k2     <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|><|tool_calls_section_end|>
xml_invoke  <function_calls><invoke name="get_weather"><parameter name="city">Paris</parameter></invoke></function_calls>
json_fence  ```json
            {"name": "get_weather", "arguments": {"city": "Paris"}}
            ```
```

两条路径共用这些规则：

- **按 shim 显式开启且彼此独立。** `tool_call_parser` 只影响响应读取；
  `tool_call_renderer` 只影响请求 IR。声明其中一个不会启用另一个，也不会从模型名
  推断。
- **响应侧门禁。** 仅当请求声明了工具、该轮没有结构化调用、标记独占一行或一个块、
  调用完整，且工具名在请求声明的工具中时才会救援。只是提到标记的文字、行内示例、
  不完整的标记和未声明的名称都保留为文本；检测到但无法解析的标记会报告为转换警告。
  救出的调用获得确定性的 `rescued_<digest>` id。非流式与流式路径共用解析器；能感知
  行的流缓冲会重组跨 chunk 拆开的标记。
- **请求侧规则。** 渲染在目标工具名映射之后运行，因此标记里的名称就是请求声明的
  工具名。采用写时复制：输入 IR 不会被修改，工具定义、system 指令、非工具文本和
  提供方元数据保持原样。历史调用以独占行的标记追加到 assistant 文本。对于有文本
  结果容器的方言，每个工具结果在结果原位变为 `user` 消息；`llama3_json` 与
  `json_fence` 则把工具结果保留为普通 `role: "tool"` 消息。
- **往返限制。** 除两个 XML 方言外，JSON 参数在所有方言中都能精确往返：
  `qwen3_xml` 与 `xml_invoke` 把参数值作为文本携带，所以非字符串参数会被转成字符串，
  并以字符串返回；包含 `</parameter>` 的值无法被按行隔离的解析器找回。畸形或有歧义
  的块保留为文本。
- **未知 id 会被拒绝。** `ProviderShim` 校验与 YAML 加载器会拒绝未知的
  `tool_call_parser` 或 `tool_call_renderer`；两者都省略的 shim 不改变请求和响应。

```yaml
name: my-provider
model_type: llm
format: chat_completions
tools:
  custom_tools: true
  tool_call_parser: hermes     # 响应：把写进文本的调用救回来
  tool_call_renderer: hermes   # 请求：把历史调用渲染成文本
```

### 声明批处理接口 { #batch-declaration }

批处理能力是提供方的事实，从不从 wire family 推断。shim 在 `provider.yaml` 中声明：

```yaml
batch:
  dialect: openai_file      # anthropic_inline、gemini_inline、gemini_file 或 emulated
  supports_files: true      # 上游的 Files API 可用于上传
  # create_path: ...        # 可选：覆盖方言的文档路径
  # retrieve_path: ...
  # cancel_path: ...
  # results_path: ...
```

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `dialect` | `str` | 该 shim 自己的 `(model_type, format)` 批处理记录所提供的编解码器 id，或 `emulated` |
| `supports_files` | `bool` | 上游的 Files API 是否可用于上传（默认 `false`） |
| `create_path` / `retrieve_path` / `cancel_path` / `results_path` | `str \| None` | 路径覆盖，用于厂商在其他位置提供该接口的情况 |

加载器按该格式自己的批处理记录校验 `dialect`，因此通道不能误用其他格式的容器；
`emulated` 是一项声明而不是编解码器，也是选择网关模拟的唯一方式。什么都没声明的
shim 即为 **none**：它的批处理调用返回该 wire family 的 `400` 信封，绝不降级为模拟。
没有按提供方的配置覆盖——声明就在 shim 上。见[批处理 API](batch/)。
## 请求约束 { #request-constraints }

一个请求字段与上游之间可能成立三种关系，而在 #1460 之前只有一种有归属：

| 上游的态度 | 声明位置 | 例子 |
| --- | --- | --- |
| **拒绝**该字段 | transform（`strip_fields`、`drop_refused_fields`） | ChatGPT plan 路由丢弃 `temperature` |
| **要求**该字段，且自己没有默认值 | 转换器上的 `request_constraints`，shim 可按路径覆盖 | Messages API 要求 `max_tokens` |
| **限制**取值范围 | `request_constraints` 的 `ranges` | zhipu 的 `temperature` 上限是 1.0，不是 2.0 |

方言层面的要求放在转换器上（`MessagesConverter.request_constraints`），因为
每一种使用该格式的 shim——包括在本仓库之外发布的 shim——都需要同一个值。服务方
为自己的上游说话，因此 shim 的 `request:` 段按路径覆盖方言的声明：

```yaml
request:
  # IR 路径 → 客户端未给值时写入的值
  defaults:
    generation.max_tokens: 2048   # 该服务方的上限低于方言的 4096
  # IR 路径 → 该上游接受的取值范围
  ranges:
    generation.temperature: { min: 0.0, max: 1.0, on_out_of_range: clamp }
```

- 键是 **IR 路径**（`generation.max_tokens`），不是 wire 字段名：约束在方言写出
  请求之前施加于 IR，因此一条声明覆盖所有对话格式，转换警告也以该路径为主题。
- 显式 `null` 视为"客户端没有给出值"，适用于 IR 生成配置的每一个字段。它在
  默认值填充之前被移除，因此 `null` 永远不会到达写入端（#1459）。
- `on_out_of_range` 可取 `clamp`（写入最近的边界）、`drop`（删除字段，让上游
  默认值生效）或 `reject`（让转换失败）。三种都会上报——否则 clamp 是不可见的。
  该键在 `provider.yaml` 中**必填**：缺少策略的范围会加载失败，否则默认策略会在
  声明没有写明的情况下改动客户端发来的值。（以代码构造的 `Range` 仍默认
  `clamp`。）
- 不指向真实 IR 字段的路径会在 shim 加载时被拒绝：静默不生效的声明比直接失败
  更糟。
- 声明缺失或为空时保留方言的值，因此没有 `request:` 段的 shim 产出的 body 与
  之前完全相同。

约束由目标转换器施加在它即将写出的请求上：直接使用时是方言自己的声明，经转换管线
时是方言与 shim 合并后的声明。管线持有的 IR 保留源请求的原样，因此注入的默认值记在
请求日志的 `injected` 字段里，而不会被读成客户端自己给的值。

zhipu 是第一个声明范围的 shim：该车道只接受 `temperature` ≤ 1.0（OpenAI 允许 2.0）、
`top_p` 在 `[0.01, 1.0]` 之间，超出范围的值会被夹到边界并上报，而不是发给一个会拒绝它、
或按与客户端所要求不同的值来理解的上游。
