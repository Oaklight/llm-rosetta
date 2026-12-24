---
title: "备份与恢复"
---


定位实际安装目录：

```bash
llm-rosetta-gateway paths
```

备份配置、扩展、工具及持久化数据，包括 `keys.db` 和 `gateway.db`。备份包含敏感信息；状态与缓存目录通常可重建。

复制 SQLite 数据库前停止写入，或使用 SQLite 在线备份机制。WAL 活跃时不要只复制主数据库文件。先恢复至独立安装环境，验证配置、凭据、健康检查和代表性请求。参见[文件与目录](paths/)和[回滚](upgrading/)。
