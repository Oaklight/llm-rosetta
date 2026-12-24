---
title: "Agent Client Protocol (ACP)"
---


ACP 是面向 agent 的会话协议，不是 HTTP 模型 API。Rosetta 的 `AcpConverter` 将 IR 转换为 ACP turn，包含 prompt、system、tools 和 tool_results。网关的 ACP transport 负责进程与会话管理；ACP 不作为普通 HTTP API endpoint 暴露。
