<p align="center">
  <img src="https://raw.githubusercontent.com/Oaklight/llm-rosetta/master/design/logo/out/rosetta-icon-github.svg" alt="LLM-Rosetta" width="96">
</p>

<h1 align="center">llm-rosetta-gateway</h1>

<p align="center">
  <a href="https://pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/pypi/v/llm-rosetta-gateway?label=stable&color=087D59&style=flat&labelColor=374151" alt="PyPI stable"></a>
  <a href="https://test.pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fllm-rosetta-gateway%2Fjson&query=%24.info.version&label=preview&color=64748B&style=flat&labelColor=374151" alt="TestPyPI preview"></a>
  <a href="https://hub.docker.com/r/oaklight/llm-rosetta-gateway"><img src="https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?label=image&color=087D59&style=flat&labelColor=374151" alt="Docker image"></a>
</p>

<p align="center">
  <a href="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml"><img src="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-374151?style=flat&labelColor=374151" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://github.com/Oaklight/llm-rosetta/blob/master/packages/llm-rosetta-gateway/README_en.md">English</a> | 中文
</p>

自托管的 LLM API HTTP 代理。它接受任意受支持格式的请求，按模型名选择上游，转换成
上游提供方的格式，再把响应转换回来——对话格式支持流式。

它还提供加权轮询与亲和路由、密钥轮换、故障转移、限流、请求日志、用量报告和
管理面板。每个上游、凭据和路由都留在你自己的部署里。

这是**网关发行包**。它依赖 `llm-rosetta` 提供转换核心，本身不增加第三方运行时
依赖：HTTP 服务器和客户端是仅使用标准库的内置模块。Python 3.10 还会安装核心的
`typing_extensions`；Python 3.11+ 完全没有第三方运行时依赖。

## 安装

```bash
pip install llm-rosetta-gateway
```

`pip install "llm-rosetta[gateway]"` 仍是同时安装两个发行包的过渡别名。

## 运行

```bash
llm-rosetta-gateway init     # 写入 <ROOT>/config.jsonc
llm-rosetta-gateway          # 在 http://localhost:8765 启动
```

`<ROOT>` 是网关的数据目录：Linux 上为 `$XDG_DATA_HOME/llm-rosetta`，macOS 上为
`~/Library/Application Support/llm-rosetta`，Windows 上为
`%LOCALAPPDATA%\llm-rosetta`，容器内为 `/config`。`LLM_ROSETTA_HOME` 可以整体
移动它。用 `--config` 指定其他配置文件。管理面板位于 `http://localhost:8765/admin/`。

## 配置

在 `providers` 下列出上游，在 `models` 下映射客户端发送的模型名：

```jsonc
{
  "providers": {
    "my-openai":    { "type": "chat_completions", "api_key": "${OPENAI_API_KEY}",    "base_url": "https://api.openai.com/v1" },
    "my-anthropic": { "type": "messages",         "api_key": "${ANTHROPIC_API_KEY}", "base_url": "https://api.anthropic.com" }
  },
  "models": {
    "gpt-4o": "my-openai",
    "claude-sonnet-4-5": "my-anthropic"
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

裸格式类型是厂商中立的，必须设置 `base_url`。像 `anthropic` 或 `openai` 这样的
厂商 shim 会提供默认 URL 和凭据环境变量。

## 发送请求

向 Anthropic 模型发送一个 OpenAI 格式的请求：

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Hello!"}]}'
```

配置了网关密钥后，在格式的原生认证头里发送：OpenAI 风格路由使用
`Authorization: Bearer <key>`，Messages 使用 `x-api-key: <key>`，Google 使用
`x-goog-api-key: <key>`（或 `?key=<key>`）。所有路由都接受普通 bearer token；
OpenAI 风格路由不接受 `x-api-key`。

## 路由

网关提供 Chat Completions、Open Responses、Anthropic Messages、Google
generateContent 和 Google Interactions，以及 embedding、rerank 和 decision
端点。实现这些格式之一的服务器都可以作为上游；例如 Ollama 暴露了其中三种。

## 管理面板

![管理面板](https://raw.githubusercontent.com/Oaklight/llm-rosetta/docs_zh/public/assets/zh-cn/gateway/images/admin-dashboard.png)

通过它管理提供方、模型、API 密钥、路由、扩展、日志和可观测性数据，无需手动编辑
配置文件。

## Docker

```bash
docker run -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway
```

镜像读取 `/config/config.jsonc`。发布三种变体：默认的 Alpine 二进制（约 21 MB）、
glibc 构建，以及可以运行基于 pip 的扩展的 Python 构建。它们都不携带 Node.js 或
代理 CLI；`llm-rosetta ext install-cli <id>` 会把它们安装到 `/config/tools`，
更换镜像后仍然保留。

## CLI 集成

在 Claude Code、Codex CLI、Aider、Antigravity CLI、OpenCode 和 Kilo Code
后面使用网关，也可以放在 Ollama 前面——见
[CLI 集成](https://llm-rosetta.readthedocs.io/zh-cn/latest/gateway/cli-integrations/)。

## 文档

- [完整 README](https://github.com/Oaklight/llm-rosetta#readme)
- [网关快速开始](https://llm-rosetta.readthedocs.io/zh-cn/latest/getting-started/gateway-quickstart/)
- [配置](https://llm-rosetta.readthedocs.io/zh-cn/latest/gateway/configuration/)
- [管理面板](https://llm-rosetta.readthedocs.io/zh-cn/latest/gateway/admin-panel/)
- [核心发行包](https://pypi.org/project/llm-rosetta/)

## 许可证

MIT —— 详见 [LICENSE](https://github.com/Oaklight/llm-rosetta/blob/master/LICENSE)。
