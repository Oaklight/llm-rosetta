---
title: OpenCode
---

# OpenCode

OpenCode 的付费服务是同一个凭据下的两条通道，只有 base URL 不同：

| 通道 | Base URL | 计费 | `x-opencode-session` |
|:---|:---|:---|:---|
| **Go** | `https://opencode.ai/zen/go/v1` | 月度订阅 | 必需 |
| **Zen** | `https://opencode.ai/zen/v1` | 账户余额 | 不要求 |

两条通道在同一个 base 下都提供三种 API 标准，因此 LLM-Rosetta 暴露三个 shim，
默认走 Go 通道。要用 Zen，在 provider 条目上覆盖 `base_url` 即可。

## Shims

| Shim 名称 | Base 类型 | 默认 Base URL | 凭据 |
|:---|:---|:---|:---|
| `opencode--chat_completions` | `chat_completions` | `https://opencode.ai/zen/go/v1` | `OPENCODE_API_KEY` |
| `opencode--messages` | `messages` | `https://opencode.ai/zen/go/v1` | `OPENCODE_API_KEY` |
| `opencode--open_responses` | `open_responses` | `https://opencode.ai/zen/go/v1` | `OPENCODE_API_KEY` |

三者分别解析到 base 下各自格式的路径：`/chat/completions`、`/messages`
（key 通过 `x-api-key` 发送）和 `/responses`。并非每个模型都在每个端点上——
具体哪个模型走哪个端点见 [Go 文档](https://opencode.ai/docs/go/)。

## Session 头

Go 通道会以 `400 MissingSessionID` 拒绝任何不带 `x-opencode-session` 的推理请求；
上游用它来路由，并为该会话绑定一个对 prompt cache 友好的后端。这些 shim 声明
`connection.session_header: x-opencode-session`，由网关填充：

- 默认填充一个**按会话派生**的值——对 key 选择所用的同一个 affinity identity
  （客户端 key 加消息前缀）做哈希，因此同一会话的每一轮都复用同一个 session，
  不同会话则得到不同的值；
- 若请求本身已带该头，则原样透传客户端的值——对会发送原生 session id 的客户端
  （如 Codex）很有用。

Zen 会忽略该头。

## 网关配置

Go 通道（默认）：

```jsonc
{
  "providers": {
    "opencode": { "shim": "opencode--chat_completions" }
  },
  "models": {
    "glm-5.3": "opencode"
  }
}
```

Zen 通道——同一个 shim 覆盖 `base_url`：

```jsonc
{
  "providers": {
    "opencode-zen": {
      "shim": "opencode--chat_completions",
      "base_url": "https://opencode.ai/zen/v1"
    }
  },
  "models": {
    "glm-5.3": "opencode-zen"
  }
}
```

在网关进程的环境里设置 `OPENCODE_API_KEY`——两条通道用的是同一个凭据。

## 额度

Go 订阅的窗口（5 小时 / 每周 / 每月）可以按 key 读取，显示在 provider 卡片上，
并用于跳过已耗尽的凭据。见[提供方额度](../quota.md)。

## 公共免费通道 {#public-free-lane}

keyless 的 `/zen/v1` 免费池是一个独立 shim：`opencode_zen_free--chat_completions`，
并且它作为独立包发布而不是内置在 core 里：
[llm-rosetta-ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib)。
该包同时提供 Kilo、LLM7 与 OVHcloud 的免费池。使用该名称前先声明这个包：

```jsonc
{
  "extensions": { "install": ["contrib:tag:tier:free"] },
  "providers": {
    "zen-free": { "type": "opencode_zen_free--chat_completions" }
  },
  "models": {
    "beam-free": { "provider": "zen-free" }
  }
}
```

shim 名称未变，因此原先为 `opencode_zen_free` 预设写的配置，只需把声明改成 `contrib:tag:tier:free`
即可继续使用。

不需要任何 API key：这条 lane 的“凭据”就是字面量 `public`，shim 以
`Authorization: Bearer public` 发送。上游会拒绝任何不像它自家客户端的请求，
所以该 shim 在 `connection` 块和 `transforms.py` 里复现这个形状：

- `opencode/<version>` 的 `User-Agent`，以及 `x-opencode-client` /
  `x-opencode-project` 标记；
- `x-opencode-session` 的值可以解码回最近的时间戳（`session_id_format: opencode`），
  外加每个请求独立的 `x-opencode-request`；
- 恰好一个名为 `read` 的工具声明——仅在客户端没有声明时注入。该声明明确写着自己只是
  传输占位符、模型不应调用，客户端自己的工具才是可用的；对它的调用会被移除而不是
  转发，若一轮里所有调用都被移除，`finish_reason` 会改为 `stop`，客户端不会一直等待
  一个永远不会到达的结果；
- `stream: true`（`stream_required`），非流式回复由网关重新拼装。

它的模型列表会过滤为零成本子集：lane 的 `/models` 返回整个 Zen 目录，但无密钥 lane
只服务声明的输入与输出成本都为 0 的模型，因此面板只提供这些。若列表完全不含成本字段，
则回退到 `-free` 后缀。

!!! warning "2026-11-01 实测：门禁现在拒绝所有非 OpenCode 客户端"
    这条 lane 只回答 OpenCode 客户端本身，其余一律返回
    `429 FreeUsageLimitError`。把真客户端的 body 与 headers 逐字节复现——经本地 MITM
    代理抓包得到——用 curl、Node `https`、Node `fetch`、Bun `fetch` 或浏览器指纹 TLS
    发送，在同一台机器、真客户端同一分钟内能正常回答的情况下，仍然被拒。也就是说门禁
    判定的是客户端传输栈（TLS/HTTP 指纹），shim 无法设置。

    `429 FreeUsageLimitError` 同时也是真正配额耗尽时的返回，所以单看响应无法区分两者。
    请把这条 lane 视为实验性：保留它是因为上游可能放宽门禁，而它的请求形状工作
    （模型过滤、占位工具、finish_reason 改写）无论如何都有价值。测量历史见
    [issue #884](https://github.com/Oaklight/llm-rosetta/issues/884)。

该 provider 会出现在 **Free Resource** 分组下，并带上面板的第三方声明：它是反滥用
网关而不是公共池，可能随时变化或关闭，prompt 也可能被上游记录。Go 订阅本身也通过
付费通道提供两个 *Preview Free* 模型。
