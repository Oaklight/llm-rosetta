---
title: "健康检查与监控"
---


从客户端所在网络检查网关。

```bash
curl -i http://127.0.0.1:8765/health
curl -i http://127.0.0.1:8765/health/live
curl -i http://127.0.0.1:8765/health/ready
```

存活检查用于进程监控，就绪检查用于流量接入。网关健康不代表所有上游模型和凭据均可用；还应通过实际客户端协议和模型别名发送小型请求。

配置了 ACP 通道时，`/health` 还会携带 `acp_capacity`：跨 ACP 提供方合计的 `providers`、`processes {limit, active}` 与 `sessions {limit, active, live}`。它不暴露任何提供方名称、命令、路径、会话 id 或凭据。按提供方的 ACP 容量（含空闲 TTL 与挂起的工具轮次）可从需要认证的 `GET /admin/api/capacity` 以及 `GET /admin/api/metrics` 中的 `lane_capacity` 获取。

在[仪表盘](admin-panel-monitoring/)中观察请求量、错误率、延迟及上游错误，比较配置变更前后的趋势。
