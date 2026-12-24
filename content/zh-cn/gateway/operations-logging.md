---
title: "日志与请求追踪"
---


先在[可观测性面板](admin-panel-monitoring/)中定位请求记录，关联客户端错误、模型、提供方及上游响应。容器日志：

```bash
docker compose logs --tail=200
docker compose logs -f
```

仅在排查期间启用详细日志。请求体日志可能包含提示词、工具参数和凭据，应限制访问并在排查结束后关闭。

`server.request_log.success_max` 默认 50,000，`error_dump_max` 默认 10,000。增加保留数量前检查磁盘增长。程序化查询参见[可观测性 API](../api/observability/)。
