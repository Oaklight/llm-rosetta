---
title: "Agent Client Protocol (ACP)"
---


ACP 是面向 agent 的会话协议，不是 HTTP 模型 API。Rosetta 的 `AcpConverter` 将 IR 转换为 ACP turn，包含 prompt、system、tools 和 tool_results。网关的 ACP transport 负责进程与会话管理；ACP 不作为普通 HTTP API endpoint 暴露。

网关的 ACP transport 把 agent 作为本地进程通过 stdio 运行。在管理面板中，
**Fetch Models** 通过一次不带 prompt 的一次性 `session/new` 读取 agent 自己的模型
目录：来源是会话的 `model` 配置选项，而不是 `/v1/models` URL；成功公布过的列表会缓存
五分钟。添加另一个 ACP agent 只需要一个 shim 树以及 `connection.transport: acp` 和
`connection.acp_argv`；agent 契约、必须实现的方法、模型切换语义与限制见
[Antigravity / ACP 提供方指南](../providers/antigravity/)。该通道在需要认证的
`GET /admin/api/capacity`（`lanes.acp`）上报告进程与会话容量；存在 ACP 通道时，
公开的 `GET /health` 也会以不含名称的聚合形式报告 `acp_capacity`。
