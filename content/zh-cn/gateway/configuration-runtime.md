---
title: "运行时"
---


## 请求体大小 {#request-body-size}

入站服务器默认接受最大 **50 MB** 的请求体。要转发很长的工具密集对话，或把一份文档
放进视觉请求的部署，可以调高上限：

```jsonc
{
  "server": {
    "max_body_size": 100000000
  }
}
```

值以**字节**为单位，限制的是整个请求体，在解析之前生效：超过上限的请求直接返回 `413`，
不做转换。下限是 **1 MB** —— 更小的值会被夹到下限，因为没有任何提供方的载荷会这么小，
这样的值只可能是笔误。不是数字的值是加载错误，会点名这个键，而不是悄悄退回默认值：
以为调高了上限的部署，不能继续用着旧的那一个。
## 转换前缀缓存 { #prefix-cache }

网关可以复用一段长 Anthropic Messages 对话已经转换过的前缀。开启缓存后，声明了会话
id 并延续该会话历史的请求只把新增的尾部送回转换管线，同一会话已转换的前缀在逐字节
校验后复用。该设置**默认关闭**：

```jsonc
{
  "server": {
    "prefix_cache": {
      "enabled": true,        // 默认：false
      "max_bytes": 67108864,  // 默认：64 MiB（按估算的消息数据计）
      "idle_ttl": 1800        // 默认：1800 秒
    }
  }
}
```

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `false` | 开启转换前缀缓存。`server.prefix_cache` 也可以直接写布尔值。 |
| `max_bytes` | `67108864` | 存储的字节预算（估算的消息数据）；超过预算的游标不会被缓存。 |
| `idle_ttl` | `1800` | 游标空闲多少秒后被淘汰。 |

只有源为 Messages、目标为 Chat Completions 的请求可以使用它，且请求必须声明会话 id
（网关不会从内容推导）。带 MCP 服务器、内置工具或服务端工具、工具搜索桥接、URL
图片/文档块，或带有非单条消息/单字段 shim transform 的请求都走普通完整转换，并计入
refused 或 skipped。游标按客户端 key、提供方、模型和声明的会话 id 隔离；上下文或选项
变化、历史被编辑或压缩、工具签名变化、配置重载都会丢弃游标。`debug.log_bodies`
会关闭缓存，以便仍然记录完整 IR。淘汰以及任何缓存失败都会回退到普通转换。

启用后，进程生命周期计数出现在 `GET /admin/api/metrics` 的 `prefix_cache` 下：
`hit`、`miss`、`skip`、`refused`、`error`、`evict`、`msgs_reused`、`bytes`、
`sessions`、`max_bytes` 和 `idle_ttl_s`。回放工具
（`benchmarks/conversion_cpu/replay_dumps.py`）用 `warm_up`、`seed`、
`context_change`、`compaction`、`tool_change`、`metadata_change`、
`history_rewrite` 和 `other` 分类未命中原因。已提交的证据位于
`benchmarks/conversion_cpu/S3_RESULTS.md`：包括合成负载以及从录制请求体推导出的连续
轮次，其中一组聚合运行在 396 个推导请求上得到 362 次命中、34 次未命中。这些不是线上
生产流量，采集证据时生产缓存并未开启，也没有测得过线上命中率 —— 请把它当作可在自己
流量上验证的按需实验。

## 工具搜索 { #tool-search }

使用 Open Responses 或 Anthropic Messages 方言的客户端可以要求工具搜索：一个搜索工具，
加上标记为延迟加载、按需取用的工具。网关把该构造原样转发给原生支持它的上游，也可以
代替不支持的上游执行搜索：

```jsonc
{
  "tool_search": {
    "bridge": true,            // 默认值：false
    "top_k": 10,               // 默认值：10
    "min_relative_score": 0.3  // 默认值：0.3，取值 0 到 1
  }
}
```

`bridge: false`（默认）时行为不变：声明走丢弃/报告路径，shim 也可以声明
`tools.search_mode: native` 自己承载这个构造。`bridge: true` 时，声明了工具搜索的请求
会用一个人造搜索工具代替被延迟的工具；网关在请求自己的工具（加上展开后的 MCP 成员与
intrinsic 种类）上做 BM25F 搜索，启用命中项，并用客户端的方言回答。声明了 `native`
的 shim 永远不会被桥接。见[工具搜索](../guide/tool-search/)。
## 批处理 { #batch }

批处理能力属于提供方，而不属于 wire family：一个讲 OpenAI 形状聊天 API 的厂商并不自动
是批处理厂商。shim 在 `provider.yaml` 中声明（`batch.dialect`：一个原生方言，或
`emulated`）；什么都没声明的提供方回答 `unsupported`。见[批处理 API](../guide/batch/)。

`emulated_batch` 约束并调度网关为声明了 `batch: {dialect: emulated}` 的提供方自行运行
的批处理：

```jsonc
{
  "emulated_batch": {
    "max_items": 500,
    "max_bytes": 5000000,
    "window_seconds": 86400,
    "attempts": 3,
    "concurrency": 4,
    "workers": 2
  }
}
```

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `max_items` | `500` | 一个模拟批处理最多携带的条目数 |
| `max_bytes` | `5000000` | 一个模拟批处理最多携带的请求字节数 |
| `window_seconds` | `86400` | 超过此时长，未完成条目标为过期 |
| `attempts` | `3` | 每个条目在生成失败行之前的尝试次数 |
| `concurrency` | `4` | 每个提供方的并发请求数 |
| `workers` | `2` | 同时运行的模拟批处理数 |

每个值都必须是正整数；出现未知键会阻止启动。模拟消耗交互池：没有批处理折扣，也没有
独立的限流池。默认值刻意很低——50,000 个条目的批处理必须是一次配置变更，而不是意外。
## 延迟启动 { #deferred-startup }

默认情况下，网关将阻塞性启动工作（Provider 连通性检查、模型列表拉取）推迟到后台任务。网关立即开始接受请求，同时这些任务在后台完成。启动进度在 admin 面板中可见。
## 错误转储保留

在 `server.request_log` 中配置保留上限。

```jsonc
{"server":{"request_log":{"success_max":50000,"error_dump_max":10000}}}
```

以上为默认值。

## 调试选项

```jsonc
{
  "debug": {
    "verbose": true,       // 启用 DEBUG 级别日志
    "log_bodies": true,
    "error_dumps": true,
    "log_format": "auto"
  }
}
```

也可以通过环境变量设置：`LLM_ROSETTA_VERBOSE=1`、`LLM_ROSETTA_LOG_BODIES=1`。
## 请求追踪

每个代理请求都会携带 `X-Request-ID` 请求头。若来源请求已包含该头，则保留其值；否则自动生成新的 UUID。该请求头会：

- 转发给上游服务方
- 出现在所有响应头中（包括错误响应）
- 以 `[request_id]` 前缀写入日志，实现端到端可追溯

无需任何配置——请求 ID 传播始终生效。
## 健康检查端点

网关提供三个健康检查端点：

| 端点 | HTTP 状态码 | 说明 |
|------|-----------|------|
| `/health` | 始终 200 | 网关状态：运行时长、请求总数、最近一小时错误数、各服务方健康状况 |
| `/health/live` | 始终 200 | Kubernetes 存活探针——确认进程正在运行 |
| `/health/ready` | 200 / 503 | Kubernetes 就绪探针——启动期工作尚未完成、或任意服务方降级时返回 503 |

`/health/ready` 还会用一个 `maintenance` 对象报告启动后的数据修复做了什么：
`state` 取 `not_started`、`running`、`done`，或带失败步骤名的 `partial`。
某一步修复失败**不会**让探针返回 503——每一步都可以重试，为它挡掉流量只会把
一次迟到的修复变成一次故障。详见[管理 API
参考](../api/admin/#maintenance)。

`/health` 响应示例：

```json
{
  "status": "ok",
  "uptime": 3600.5,
  "requests_total": 1234,
  "errors_last_hour": 2,
  "providers": {
    "openai-prod":    { "status": "ok" },
    "anthropic-prod": { "status": "ok" }
  }
}
```

`status` 字段取值：所有服务方正常时为 `"ok"`，一个或多个服务方异常时为 `"degraded"`。
