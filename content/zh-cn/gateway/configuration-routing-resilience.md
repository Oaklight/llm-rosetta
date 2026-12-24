---
title: "故障转移与验证"
---


## 熔断器 { #circuit-breaker }

可选的熔断器会在提供方持续失败时直接短路请求，而不是把每个请求都发到上游再失败一次。默认关闭。

```jsonc
{
  "server": {
    "circuit_breaker": {
      "enabled": true,
      "error_threshold": 5,      // 连续失败多少次后 CLOSED -> OPEN
      "cooldown_seconds": 30,    // OPEN 状态等待多久后允许探测
      "half_open_max_probes": 1  // HALF_OPEN 状态允许的并发探测数
    }
  }
}
```

每个提供方都可以用自己的 `circuit_breaker` 对象覆盖任意字段。熔断器按提供方统计连续失败：
达到 `error_threshold` 后打开，请求在本地以 `503` 与 `Retry-After` 拒绝；经过
`cooldown_seconds` 后放行少量探测，探测成功则关闭，失败则重新打开。管理台仪表盘会报告每个
已启用熔断器的状态。熔断器负责“处置”失败，健康指标仍继续“报告”失败。
## 路由环路检测

当多个网关实例链式连接时（如校园网关转发到云端网关），可能出现路由环路。网关通过跳数 header 检测：

```jsonc
{
  "server": {
    "max_hops": 4              // 默认值：4
  }
}
```

每个网关递增 `X-Rosetta-Hops` header。当计数超过 `max_hops` 时，请求被拒绝并返回 508（Loop Detected）响应。
## 软错误检测

某些上游 Provider 返回 HTTP 200 但 body 包含错误内容（如限流 HTML 页面、JSON 错误对象）。网关可通过 shim 配置的正则模式检测并重新包装为正确的错误响应：

```jsonc
// 在 provider shim YAML 中：
soft_error_patterns:
  - pattern: "rate limit exceeded"
    status: 429
  - pattern: "internal server error"
    status: 500
```

当 200 响应 body 匹配到模式时，将使用配置的状态码和正确的错误信封重新包装。
## 保真度验证

网关对**同格式路由**（如 OpenAI → OpenAI 经不同提供方）验证转换保真度，
通过比较原始请求/响应体与往返转换后的结果。

- **同格式影子对比始终运行** — 无需配置。当源和目标使用相同的 API
  格式时，网关自动对比原始和转换后的请求与响应。
- **严重级别为 critical 的差异**会自动触发错误转储，可在管理面板的
  错误转储区域查看。
- 保真度差异结果存储在请求的 profile 数据中，位于 `"fidelity"` 键下。

跨格式路由不运行保真度对比，因为源和目标格式本质不同。
