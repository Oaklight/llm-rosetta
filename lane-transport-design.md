# Lane transport 的设计：统一解析器与可选能力

状态：设计记录 + 已实现（2026-12-08；targeted tests 见文末“验证”）。代码实现见 `packages/llm-rosetta-gateway` 的
`transport/resolver.py`、`contracts/transport.py` 和请求路径。本文记录取舍，不替代
`tests/gateway/test_layers.py` 的分层规则。

## 问题

gateway 有两条上游通道：

- `http`：`app.transport`，可被 embedder 或测试直接替换。
- 其他 lane：`app.transports[transport_key]`，由 extension 提供，按
  `<extension>:<transport>` 键控。

以前请求路径直接读这两个位置。result：

- failover 只把 `provider_info` 换成新的，`transport` 仍是失败 provider 的实例；混合
  HTTP 与 `claude_cli` / `acp` 的模型会走错通道。
- typed route、batch emulation、count_tokens、model listing 各自读 `app.transport`，
  新增非 HTTP lane 时每个路径都要单独改。
- model listing 的实现留在 admin route 里，HTTP 之外的 lane 被 route 特判拒绝；
  这是结构与职责错位，不是“non-HTTP lane 不支持”。

## 决定

### 1. 统一解析入口，不合并物理存储

保留 `app.transport` 作为 HTTP 的唯一真相，`app.transports` 只放非 HTTP lane。
新增 `TransportResolver`：

```text
for_key("http")                -> app.transport
for_key("<extension>:<lane>")  -> app.transports[key]
找不到                           -> MissingLaneTransport
```

不把 `http` 放进 `app.transports`。原因：

- `app.transport` 是可替换的单例；表里再存一份会成为第二个真相。
- 生命周期不同：HTTP 不随配置热重载重建，非 HTTP lane 会。
- 所有权不同：HTTP 是 gateway 全局槽位，其他 lane 归 extension scope。
- `build_lane_transports` 故意排除 `http`，避免重载时关闭或重建 embedder 的 HTTP
  实例。

统一的是**查找入口**，不是**存储位置**。请求路径只依赖 resolver；将来若要把物理
存储也合并，只需改 resolver 内部，不改调用方。

### 2. 所有请求路径使用 resolver

以下路径在拿到 `provider_info` 后，必须经 resolver 取 transport：

- chat / streaming / non-streaming
- failover（见下）
- typed routes（embeddings、rerank、decision）
- compact
- count_tokens
- preflight
- batch emulation（native batch relay 只接受 HTTP lane，非 HTTP lane 不经 native 路径）

`MissingLaneTransport` 是配置与运行时不匹配，不是 HTTP 连接失败。路由层把它转成
503，错误信息点名 provider 和 transport key；不会回退到 HTTP 去拨 placeholder host。

### 3. failover 重新解析新 provider 的 lane

failover 的选择结果是 `(new_route, new_pinfo, ...)`。此时必须：

```text
new_transport = resolver.for_provider(new_pinfo)
```

而不是复用触发 failover 的 `transport`。新 provider 可能属于另一个 lane；复用旧的
transport 会把请求发给错误的进程或错误的上游。非流式路径在 `_failover_response`
解析，并作为 `transport=` 传给递归的 `handle_non_streaming`；流式路径只把
`(transport, resolver)` 交给递归的 `handle_streaming`，由 `_lane_for_prepared` 对
传入的 `new_pinfo` 解析一次——同一 lookup 不做两遍。两条路径都继续传入 `resolver`，
让后续 failover 继续正确解析。

### 4. count_tokens：可选能力、Messages sibling 与估算

新增契约：

```python
class LaneTokenCounter(Protocol):
    async def count_tokens(
        self,
        provider_info: TransportProvider,
        url: str,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> UpstreamResponse: ...
```

解析顺序是固定的：

1. lane 实现可选 `count_tokens` 就调用它。HTTP lane 的实现是普通 `send`，因为上游有
   `/count_tokens` 端点。
2. lane 没有该能力、且它是 HTTP lane、provider 的 target format 是 `messages` 时，用
   `send` 转发到 Messages 的 `/count_tokens` sibling。这个 sibling 是厂商 HTTP host
   上的路由，只有 HTTP lane 拨得到。
3. lane 没有该能力、且它不是 HTTP lane 时（例如 `acme:pigeon` 的 target 即使是
   `messages`，或 ACP lane 的 target 是 `acp`），路由返回本地估算，并标
   `x-rosetta-token-count: estimate`。

- 进程 lane 可以自己实现：本地 tokenizer、CLI 的计数能力，或返回估算。
- “target 不是 messages 就 501”的格式检查只适用于 HTTP lane，而且发生在能力调用
  之前：HTTP lane 且 target 不是 `messages` 时直接 501。非 HTTP lane 永远不走这条
  501；它们按上面的能力 / 估算顺序处理。
- 没有 `count_tokens` 的非 HTTP lane 不会被转发：进程 lane 的 `send` 是整轮 turn，
  转发会把一次 completion 当成计数返回；它们直接估算。

### 5. model listing 是 transport 的可选能力

新增契约：

```python
class LaneModelCatalogue(Protocol):
    async def list_models(
        self,
        provider_info: TransportProvider,
        path: str,
        *,
        timeout: float = 10.0,
    ) -> UpstreamResponse: ...
```

- HTTP lane 用 `base_url + path` 发 GET；与 proxy 的 client 一样 `max_redirects=0`，
  302 不会被跟随。
- 其他 lane 可以读自己的目录、CLI 的模型列表，或不实现。
- admin 的“fetch models”不再特判 `transport != "http"`，而是通过
  `AdminContext.transport_for(provider)` 拿到 transport，再调用 `list_models`。
- 非 HTTP lane 没有该能力时，admin 的 fetch models 返回明确错误；`/v1/models` 的
  limits 视为“没有列表”，回退到 config 和 shim 的 `model_limits`。route 不再拥有
  “这个 lane 不能 list”的分支。
- `/v1/models` 的 token limits 也走同一能力；读不到时回退到 config 和 shim 的
  `model_limits`，不把“没有列表”误报成“没有限制”。

### 6. preflight 不跳过非 HTTP

preflight 仍对非 HTTP lane 运行。它使用当前 lane 的 transport 和 `provider_info`，
不因为 `transport != "http"` 就静默跳过。是否值得发这次请求由
`preflight_token_count` 决定，不由 lane 类型决定。

## 数据流

```mermaid
flowchart LR
  R[request] --> S[route selects provider_info]
  S --> RES[TransportResolver]
  RES -->|http| H[app.transport]
  RES -->|lane key| L[app.transports[key]]
  RES -->|missing| E[MissingLaneTransport -> 503]

  H --> P[proxy pipeline / typed / count / models]
  L --> P

  P -->|failover| S2[new provider_info]
  S2 --> RES

  P -->|count_tokens| CK{HTTP lane and target != messages?}
  CK -->|yes| E501[501]
  CK -->|no| CC{transport.count_tokens?}
  CC -->|yes| CP[lane count]
  CC -->|no, HTTP lane| CS[send to /count_tokens sibling]
  CC -->|no, other lane| CE[local estimate]

  P -->|list_models| M{transport.list_models?}
  M -->|yes| MP[lane listing]
  M -->|no| ME[transport/route error or no limits]
```

## 契约与分层

- `llm_rosetta.contracts.transport` 只新增可选 Protocol；不改变
  `UpstreamTransport` 的必选方法。
- gateway 的 `transport/resolver.py` 位于 foundation 层，只依赖
  `_base` 和 `provider_info`，不导入 app、proxy 或 admin。
- proxy 通过参数接收 resolver，不导入 app。
- admin 通过 `AdminContext.transport_for()` 获取实例，不直接导入 gateway
  internals，遵守 `tests/gateway/test_admin_import_boundary.py`。

## 非目标

- 不把 `http` 作为 lane 放进 `app.transports`。
- 不让 `MissingLaneTransport` 回退到 HTTP。
- 不在 route 层为某个具体 lane（`acp`、`claude_cli`）写特判。
- 不把非 HTTP lane 列为 native-batch 候选；它们的 batch 走逐项仿真。

## 验证

targeted tests 已通过：

- 254 passed：count_tokens / model limits / batch / lane / typed / transport
- 252 passed：failover / ACP / extension transport / MCP / admin models / typed
- 323 passed：admin boundary / MCP
- 27 passed：layers / surface / admin import boundary

未验证：完整测试套件；完全离线（无 CDN）的 Mermaid 渲染。

## 后续

- 给 `claude_cli` 实现 `count_tokens`（本地 tokenizer 或 CLI 能力）；它没有该能力时
  返回本地估算，不拨 Messages sibling，因为进程 lane 的 `send` 是整轮 turn。
- `list_models` 的这一轮已落地：`claude_cli` 经自己的 turn 读账号目录（claude 扩展
  0.3.0）。它必须等带 `LaneModelCatalogue` 的 core 发布后再进扩展索引。
