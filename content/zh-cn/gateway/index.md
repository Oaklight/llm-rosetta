---
title: "网关（Gateway）"
---



LLM-Rosetta 网关为客户端提供统一的模型接入入口。客户端使用原有 API 格式，网关根据模型配置选择上游，处理协议转换、认证和请求转发。

![网关架构](/assets/zh-cn/images/architecture.svg)

首次部署请阅读[快速开始](../getting-started/gateway-quickstart/)。随后可配置[服务方与路由](configuration/)、[接入客户端](cli-integrations/)，并通过[管理面板](admin-panel/)管理模型与密钥。

## 端点

| 路径 | 来源格式 | 说明 |
|------|---------|------|
| `POST /v1/chat/completions` | OpenAI Chat | 兼容 OpenAI SDK |
| `POST /v1/messages` | Anthropic | 兼容 Anthropic SDK |
| `POST /v1/responses` | OpenAI Responses | 兼容 OpenAI Responses SDK |
| `POST /v1/responses/compact` | OpenAI Responses | 上下文压缩，原样转发；需要 `open_responses` 上游（否则返回 `501`） |
| `POST /v1/messages/count_tokens` | Anthropic | 精确的输入 token 计数，委托给目标方自己的端点；需要 `messages` 上游（否则返回 `501`） |
| `POST /v1/embeddings` | OpenAI Embeddings | 通过 IR 跨格式转换（OpenAI、Cohere、Jina、Voyage） |
| `POST /v1/rerank` | Rerank（默认 Jina） | 通过 IR 跨格式转换（Jina、Cohere、Voyage） |
| `POST /v2/rerank` | Rerank（Cohere） | 自动检测 Cohere 格式；与 `/v1/rerank` 共用处理器 |
| `POST /v1beta/models/{model}:generateContent` | Google Generate Content | 兼容 Google REST API |
| `POST /v1beta/models/{model}:streamGenerateContent` | Google Generate Content（流式） | 兼容 Google 流式 API |
| `POST /v1beta/interactions` | Google Interactions | 兼容 Google Interactions API |
| `GET /v1/models` | OpenAI / Anthropic | 列出已配置模型，含 `api_standard` 和 `capabilities` |
| `GET /v1beta/models` | Google Generate Content | 列出已配置模型（Google SDK 格式） |
| `GET /health` | — | 健康检查 |
| `GET /admin/` | — | [管理面板](admin-panel/)（Web UI） |

来源格式由端点路径决定，不需要做自动检测。

## 流式传输

支持流式转换的文本生成路由可以使用流式响应。用法和原生 API 一样：

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-5-6",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

网关会实时转换 SSE 数据块。

## Token 计数 {: #token-counting }

`POST /v1/messages/count_tokens` 服务于在发送请求前先计数的 Anthropic 客户端（Claude Code 就是其中之一）。网关不做估算：它把请求体 —— 只把 `model` 改写为该路由的上游模型，其余字段不动 —— 转发到目标提供方自己的 `/count_tokens` 端点，再把应答原样返回（`x-rosetta-conversion: passthrough`）。

因此，只要目标实现 Messages 计数端点，计数就是精确的，与该提供方 SDK 报告的结果一致。委托而非估算带来两点限制：

- 请求体必须是合法的计数请求。Anthropic 在该端点拒绝仅用于生成的字段（`max_tokens`、`stream`），网关原样转发这个 `400`，不会替你删除字段。
- 模型被路由到不支持 Messages 的提供方时无法这样计数，该路由在 Messages 错误信封中返回 `501`。OpenAI Chat 与 OpenAI Responses 目标没有计数端点；Google 目标有 `:countTokens`，但它接受 Google 格式的请求并返回 `totalTokens`，本版本不用它服务 Messages 格式的计数。

该路由与其他路由一样记入请求日志与指标，token 用量记为空 —— 计数不消耗 token。

## 认证

API Key 通过**管理面板**（SQLite keystore）统一管理。
在 `/admin` 管理界面中生成 Key，然后按各 API 标准的原生方式传入
（Bearer token、`x-api-key` 头等）。

详见[网关 API Key](configuration/#gateway-api-keys)。

## 工作原理

网关内部走 LLM-Rosetta 的转换器管道：

```mermaid
sequenceDiagram
    participant 客户端 as Client
    participant 网关 as Gateway
    participant 上游 as Upstream

    客户端->>网关: 请求（来源格式）
    网关->>网关: source_converter.request_from_provider() → IR
    网关->>网关: 查找模型 → 目标提供方
    网关->>网关: target_converter.request_to_provider() → 目标格式
    网关->>上游: 转发请求
    上游-->>网关: 响应（目标格式）
    网关->>网关: target_converter.response_from_provider() → IR
    网关->>网关: source_converter.response_to_provider() → 来源格式
    网关-->>客户端: 响应（来源格式）
```

流式传输走同样的管道，只是在 SSE chunk 级别运作，用 `stream_response_from_provider()` 和 `stream_response_to_provider()` 配合 `StreamContext` 做有状态转换。

另见：[自定义传输](custom-transports/).

<!-- section-nav:start -->

## 本节内容

- **部署**
  - [文件与目录](/zh-cn/gateway/paths/)
  - [升级与回滚](/zh-cn/gateway/upgrading/)
- **配置**
  - [概览](/zh-cn/gateway/configuration/)
  - **服务方**
    - [Configuration Providers](/zh-cn/gateway/configuration-providers/)
    - [LLM 提供方](/zh-cn/gateway/configuration-providers-llm/)
    - [扩展安装](/zh-cn/gateway/configuration-providers-extensions/)
    - [Embedding、Rerank 与 Decision](/zh-cn/gateway/configuration-providers-other/)
  - **路由**
    - [Configuration Routing](/zh-cn/gateway/configuration-routing/)
    - [模型路由](/zh-cn/gateway/configuration-routing-models/)
    - [故障转移与验证](/zh-cn/gateway/configuration-routing-resilience/)
  - [认证与访问控制](/zh-cn/gateway/configuration-authentication/)
  - [连接配置](/zh-cn/gateway/configuration-connectivity/)
  - [运行时](/zh-cn/gateway/configuration-runtime/)
  - [配置示例](/zh-cn/gateway/configuration-example/)
- [客户端接入](/zh-cn/gateway/cli-integrations/)
- **管理**
  - **管理面板**
    - [概览](/zh-cn/gateway/admin-panel/)
    - [控制台](/zh-cn/gateway/admin-panel-console/)
    - **服务方与 Shim**
      - [Admin Panel Providers](/zh-cn/gateway/admin-panel-providers/)
      - [管理提供方](/zh-cn/gateway/admin-panel-providers-manage/)
      - [管理 Shim](/zh-cn/gateway/admin-panel-providers-shims/)
    - **模型与路由**
      - [Admin Panel Models](/zh-cn/gateway/admin-panel-models/)
      - [管理模型](/zh-cn/gateway/admin-panel-models-manage/)
      - [管理路由](/zh-cn/gateway/admin-panel-models-routing/)
    - [API Key 与认证](/zh-cn/gateway/admin-panel-keys/)
    - [仪表盘与可观测性](/zh-cn/gateway/admin-panel-monitoring/)
    - [设置与维护](/zh-cn/gateway/admin-panel-settings/)
  - [工具搜索](/zh-cn/guide/tool-search/)
- **运维**
  - [概览](/zh-cn/gateway/operations/)
  - [健康检查与监控](/zh-cn/gateway/operations-health/)
  - [日志与请求追踪](/zh-cn/gateway/operations-logging/)
  - [用量与额度](/zh-cn/gateway/operations-usage/)
  - [故障排查](/zh-cn/gateway/operations-troubleshooting/)
  - [性能调优](/zh-cn/gateway/operations-performance/)
  - [备份与恢复](/zh-cn/gateway/operations-backup/)
  - [生产部署](/zh-cn/gateway/operations-production/)
- [CLI 参考](/zh-cn/gateway/cli/)

<!-- section-nav:end -->
