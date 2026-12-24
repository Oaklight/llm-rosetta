---
title: 网关快速开始
---

# 网关快速开始

运行一个自托管的 HTTP 代理：接受任意受支持的 LLM API 格式，转发给任意已配置的
上游，并实时完成转换。网关负责调用提供方、路由、凭据和管理面板。

## 1. 安装

```bash
pip install llm-rosetta-gateway
```

`pip install "llm-rosetta[gateway]"` 同样可用，作为同时安装两个发行包的过渡别名。
也可以使用 Docker 镜像：

```bash
docker pull oaklight/llm-rosetta-gateway:latest
```

镜像变体和 Compose 文件见[安装](installation.md)。

## 2. 创建配置

```bash
llm-rosetta-gateway init
```

该命令写入 `<ROOT>/config.jsonc`。`<ROOT>` 是网关的数据目录：Linux 上为
`$XDG_DATA_HOME/llm-rosetta`，macOS 上为 `~/Library/Application Support/llm-rosetta`，
Windows 上为 `%LOCALAPPDATA%\llm-rosetta`，容器内为 `/config`。
`llm-rosetta-gateway paths` 会打印解析结果。

编辑该文件。在 `providers` 下添加上游，在 `models` 下把客户端发送的模型名映射到
上游：

```jsonc
{
  "providers": {
    "my-openai":    { "type": "chat_completions", "api_key": "${OPENAI_API_KEY}",    "base_url": "https://api.openai.com/v1" },
    "my-anthropic": { "type": "messages",         "api_key": "${ANTHROPIC_API_KEY}", "base_url": "https://api.anthropic.com" },
    "my-google":    { "type": "google_generate",  "api_key": "${GOOGLE_API_KEY}",    "base_url": "https://generativelanguage.googleapis.com" }
  },
  "models": {
    "gpt-4o": "my-openai",
    "gpt-4o-mini": "my-openai",
    "claude-sonnet-4-20250514": "my-anthropic",
    "gemini-2.0-flash": "my-google"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8765,
    // 仅用于本地演示。在共享主机上，应放在你自己的网络控制之后，
    // 在 /admin 创建网关密钥，并在该格式的认证头里发送它。
    "open_on_no_keys": true
  }
}
```

提供方名称由你定义。`type` 可以是 API 标准或厂商 shim。像 `messages`、
`google_generate` 这样的裸格式类型是厂商中立的，必须设置 `base_url`；像
`anthropic` 这样的厂商 shim 会提供默认 URL 和凭据环境变量。

网关默认读取 `<ROOT>/config.jsonc`。传 `--config` 可以指定其他文件
（[路径与 ROOT](../gateway/paths.md)）。

## 3. 启动网关

```bash
llm-rosetta-gateway
```

它监听配置中的主机和端口，默认是 `http://localhost:8765`。使用 Docker 时，把
配置挂载到 `/config`：

```bash
docker run -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway
```

## 4. 发送请求

使用任意受支持的格式即可，网关按 `model` 字段路由：

```bash
# OpenAI 格式请求，路由到 Anthropic 模型
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

添加 `"stream": true` 启用 SSE 流式。同一个模型也可以通过 `/v1/messages`、
`/v1/responses` 和 Google 路由访问：源格式由你选择。

## 5. 打开管理面板

`http://localhost:8765/admin/` 管理提供方、模型、API 密钥、路由、扩展和可观测性
数据。共享部署应在其中创建网关密钥，并关闭 `server.open_on_no_keys`。

![管理面板](../gateway/images/admin-dashboard.png)

## 下一步

- [配置](../gateway/configuration.md) — 完整配置参考
- [CLI 参考](../gateway/cli.md) — 所有命令和选项
- [CLI 工具集成](../gateway/cli-integrations.md) — Claude Code、Codex、OpenCode、
  Kilo Code 和 Ollama
- [扩展](../guide/extensions.md) — 更多提供方和传输层
- [三种控制粒度与一个工具箱](../index.md#control-levels) — 网关在分层中的位置
