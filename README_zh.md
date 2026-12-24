<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="design/logo/out/rosetta-icon-github.svg">
    <source media="(prefers-color-scheme: light)" srcset="design/logo/out/rosetta-icon-docs.svg">
    <img src="design/logo/out/rosetta-icon-github.svg" alt="LLM-Rosetta" width="112">
  </picture>
</p>

<h1 align="center">LLM-Rosetta</h1>

<p align="center">
  <a href="https://pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/pypi/v/llm-rosetta?label=core&color=087D59&style=flat&labelColor=374151" alt="PyPI core"></a>
  <a href="https://pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/pypi/v/llm-rosetta-gateway?label=gateway&color=087D59&style=flat&labelColor=374151" alt="PyPI gateway"></a>
  <a href="https://hub.docker.com/r/oaklight/llm-rosetta-gateway"><img src="https://img.shields.io/badge/Docker-latest-087D59?style=flat&labelColor=374151" alt="Docker stable image"></a>
  <a href="https://github.com/Oaklight/llm-rosetta/releases/latest"><img src="https://img.shields.io/github/v/release/Oaklight/llm-rosetta?label=binaries&color=087D59&style=flat&labelColor=374151" alt="Stable release"></a>
</p>

<p align="center">
  <a href="https://test.pypi.org/project/llm-rosetta/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fllm-rosetta%2Fjson&query=%24.info.version&label=preview%20core&color=64748B&style=flat&labelColor=374151" alt="TestPyPI core preview"></a>
  <a href="https://test.pypi.org/project/llm-rosetta-gateway/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fllm-rosetta-gateway%2Fjson&query=%24.info.version&label=preview%20gateway&color=64748B&style=flat&labelColor=374151" alt="TestPyPI gateway preview"></a>
</p>

<p align="center">
  <a href="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml"><img src="https://github.com/Oaklight/llm-rosetta/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-374151?style=flat&labelColor=374151" alt="MIT license"></a>
  <a href="https://arxiv.org/abs/2604.09360"><img src="https://img.shields.io/badge/arXiv-2604.09360-374151?style=flat&labelColor=374151" alt="arXiv"></a>
</p>

<p align="center">
  <a href="README_en.md">English</a> | 中文
</p>

**让 AI API 实现互操作。** LLM-Rosetta 是开源的 Python 库和自托管网关，用于跨格式
转换、提供方接入和模型访问。任意受支持 API 格式的请求，经中心化中间表示（IR）
转换后，可以以任意其他受支持格式发出。

- **Python 库** —— 无需网络请求即可转换载荷，继续使用你现有的 HTTP 客户端或 SDK。
- **自托管网关** —— 让编码代理、SDK 和其他 HTTP 客户端连接到你配置的上游提供方。
  凭据、路由和配置都留在你自己的部署里。

两者运行同一套转换器。

请求、响应、流式 chunk、工具调用和推理块都走同一条路径。每种 API 格式只需一个
双向转换器；每个提供方是一份很小的声明式 shim，而不是另一套转换器。

<p align="center">
  <img src="design/architecture/architecture.svg" alt="任意 API 格式的客户端通过网关及其 IR 连接到任意 API 格式的模型来源；同一套转换器也可作为 Python 库使用。" width="100%">
</p>

## 快速开始

### 库

```bash
pip install llm-rosetta
```

```python
from llm_rosetta import convert, detect_provider

openai_request = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
}

detect_provider(openai_request)  # 'chat_completions'
anthropic_request = convert(openai_request, target_provider="messages")
```

`convert()` 解析源与目标的 shim，一次调用完成 source → IR → target，同格式转换
也一样。如果只想在自己的循环里转换单条链路，可以直接使用转换器：

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter

ir = ChatCompletionsConverter().request_from_provider(openai_request)
anthropic_request, warnings = MessagesConverter().request_to_provider(ir)
```

用你自己的客户端调用提供方，再用 `response_from_provider()` 把响应转回 IR。
流式转换是有状态的：转换器跨 chunk 持有一个 `StreamContext`。

### 网关

```bash
pip install llm-rosetta-gateway
llm-rosetta-gateway init     # 写入 <ROOT>/config.jsonc
llm-rosetta-gateway          # 在 http://localhost:8765 启动
```

在 `providers` 下添加上游，在 `models` 下把客户端发送的模型名映射到上游：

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
    // 在 /admin 创建网关密钥，并在该格式的原生认证头里发送它。
    "open_on_no_keys": true
  }
}
```

现在向 Anthropic 模型发送一个 OpenAI 格式的请求。网关双向转换，包括流式：

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Hello!"}]}'
```

配置了网关密钥后，在格式的原生认证头里发送：OpenAI 风格路由使用
`Authorization: Bearer <key>`，Messages 使用 `x-api-key: <key>`，Google 使用
`x-goog-api-key: <key>`。所有路由也都接受普通的 bearer token。

`http://localhost:8765/admin/` 的控制台可以管理提供方、模型、密钥、路由和
可观测性数据：

![管理面板](https://raw.githubusercontent.com/Oaklight/llm-rosetta/docs_zh/public/assets/zh-cn/gateway/images/admin-dashboard.png)

## 你得到什么

- **库** —— 类型化 IR、原始转换器、一次调用的管线、工具辅助函数和变换。运行时
  不导入任何提供方 SDK。
- **网关** —— HTTP 代理，提供加权轮询与亲和路由、密钥轮换、故障转移、限流、
  请求日志、指标、用量报告和管理面板。
- **扩展** —— 从扩展索引安装提供方 shim、传输层和命令。内置 shim 覆盖模型
  厂商自己的 API 密钥通道；聚合商、订阅通道和社区提供方位于
  [contrib 扩展仓库](https://github.com/Oaklight/llm-rosetta-ext-contrib)。

## 支持的格式

| 模型类型 | 格式 | 网关路由 |
|---------|------|---------|
| LLM（对话） | `chat_completions`、`open_responses`、`messages`、`google_generate`、`google_interactions` | `/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/v1beta/models/…`、`/v1beta/interactions` |
| Embeddings | `openai`、`cohere`、`jina`、`voyage`、`google_generate`、`minimax` | `/v1/embeddings` |
| Rerank | `jina`、`cohere`、`voyage` | `/v1/rerank`、`/v2/rerank` |
| Decisions | `systemone`、`openai_decisions` | `/v1/decisions`、`/v1/systemone` |

每种格式都能在请求和响应方向与 IR 互转；对话格式还支持流式 chunk 转换。
`open_responses` 是厂商中立的 Open Responses 规范；OpenAI 配置
（`openai--open_responses` shim）补充其 `resp_` ID、`store: true` 和回显字段。
`acp` 是仅作上游的通道，用于驱动本地代理 CLI。

厂商在字段名、默认值、认证和 URL 路径上的差异写在提供方 shim 里，因此转换器保持
通用。多数 shim 名为 `<vendor>--<format>`；像 `open_responses` 这样的裸格式类型
是厂商中立的，必须自行设置 `base_url`。

## 特性

- **双向转换** —— 请求、响应和流式 chunk，带类型化流事件和有状态的流上下文。
- **丰富内容** —— 文本、图像、工具调用与结果、推理/思考、引用和 token 用量。
- **IR 就是应用载荷** —— 把历史和编排状态保存在厂商中立的形式里；切换提供方
  只需更换渲染器。
- **自动检测** —— 从请求体识别源格式。
- **声明式提供方 shim** —— 字段变换、URL 默认值、凭据交换和额度探测，无需
  按厂商编写转换代码。
- **依赖面小** —— Python 3.11+ 没有第三方运行时依赖；Python 3.10 只增加
  `typing_extensions`。网关内置其 HTTP 栈。

## 安装

```bash
pip install llm-rosetta            # 库
pip install llm-rosetta-gateway    # 网关（会安装兼容的核心包）
```

需要 **Python ≥ 3.10**。`pip install "llm-rosetta[gateway]"` 仍是同时安装两个
发行包的过渡别名。

### 稳定版与预览版

稳定版发布到 [PyPI](https://pypi.org/project/llm-rosetta/)、
[Docker Hub](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags) 和
[GitHub 最新发行版](https://github.com/Oaklight/llm-rosetta/releases/latest)，
后者还附带独立二进制文件。预览版发布到 TestPyPI，不是稳定版；GitHub 会把它们
标记为预发布（pre-release）。

```bash
pip install --pre \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  llm-rosetta-gateway
```

各发行渠道见[下载页](https://llm-rosetta.readthedocs.io/zh-cn/latest/getting-started/downloads/)。

Docker：

```bash
docker run -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway
```

## 文档

- **English**: [llm-rosetta.readthedocs.io/en/latest](https://llm-rosetta.readthedocs.io/en/latest/)
- **中文**: [llm-rosetta.readthedocs.io/zh-cn/latest](https://llm-rosetta.readthedocs.io/zh-cn/latest/)
- [库快速开始](https://llm-rosetta.readthedocs.io/zh-cn/latest/getting-started/library-quickstart/)
- [网关快速开始](https://llm-rosetta.readthedocs.io/zh-cn/latest/getting-started/gateway-quickstart/)
- [CLI 集成](https://llm-rosetta.readthedocs.io/zh-cn/latest/gateway/cli-integrations/)

## 合规性测试

[llm-comply](https://github.com/Oaklight/llm-comply) 按官方 OpenAI Chat、Open
Responses、Anthropic Messages 和 Google GenAI 格式验证 LLM API 端点：

```bash
pip install llm-comply
llm-comply -u https://your-gateway/v1 -k $API_KEY -m your-model --format openai-chat
```

## 引用

如果你在研究中使用了 LLM-Rosetta，请引用：

```bibtex
@article{ding2026llm,
  title={LLM-Rosetta: A Hub-and-Spoke Intermediate Representation for Cross-Provider LLM API Translation},
  author={Ding, Peng},
  journal={arXiv preprint arXiv:2604.09360},
  year={2026}
}
```

## 贡献

提交 PR 前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和
[贡献指南](https://llm-rosetta.readthedocs.io/zh-cn/latest/contributing/guide/)。
欢迎通过 [GitHub Issues](https://github.com/Oaklight/llm-rosetta/issues) 或
[LINUX DO](https://linux.do/) 社区讨论。

## 许可证

MIT —— 见 [LICENSE](LICENSE)。名称与 logo 标记属于品牌资产，另见
[TRADEMARKS.md](TRADEMARKS.md)。
