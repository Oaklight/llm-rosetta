---
title: ChatGPT（套餐）
---

# ChatGPT（套餐）

`chatgpt--open_responses` shim 对接的是 ChatGPT 的**套餐**通道：消耗
Go/Plus/Pro 套餐额度，而不是 Platform API 计费。它使用与 `openai--open_responses`
相同的 [Open Responses](../api-standards.md) 传输格式，因此请求的转换与其他 Responses
请求完全一致；不同的只是凭据从哪来、能看到哪些模型，以及这条通道拒绝什么。

!!! warning "它不是 API Key 的替代品"
    套餐通道是 OpenAI 面向本地与开源应用提供的集成方式。商业用途或远程托管的部署需要
    先加入 OpenAI 的等待名单。本页不改变 OpenAI 对你的计费方式。

## Shim

| Shim 名称 | 基础类型 | 默认 Base URL | 凭据 |
|:---|:---|:---|:---|
| `chatgpt--open_responses` | `open_responses` | `https://api.openai.com/v1` | 无 —— 通过登录取得 |

这里刻意没有 `api_key_env`：凭据由扩展自带的 `auth.py`
（[`packages/chatgpt/auth.py`](https://github.com/Oaklight/llm-rosetta-ext-contrib/blob/main/packages/chatgpt/auth.py)）
生成，与服务方清单放在一起。该服务方已在
[#1664](https://github.com/Oaklight/llm-rosetta/pull/1664) 中移出 core，并在 0.14.2
从 `openai_chatgpt` 更名为 `chatgpt`。若在声明了交换却 `consumes_key=false` 的
提供方旁配置 `api_key`，加载配置时会被拒绝 —— 两者是同一个凭据的两种来源。

## 前置条件

- 登录所用账号所在的套餐支持这条通道（Go、Plus 或 Pro）。
- 一台运行网关的主机，以及**首次登录时的一个浏览器**。登录不必发生在网关主机上 ——
  见[登录](#_3)。
- 一个持久的数据目录：凭据记录保存在 `<data_dir>/shim-auth/<provider>`，必须能跨重启保留。

## 配置

1. 安装 `chatgpt` 扩展，并添加一个类型为 `chatgpt--open_responses` 的提供方，不需要 API Key。
2. 完成登录（见下）。在拿到记录之前，该提供方会显示“需要交互式登录”，并且不会在每次
   请求时重试。
3. 拉取模型列表 —— 通道返回的是 `{models: [{slug, …}]}` 而不是 `{data: [...]}`，shim 会
   保留其中标记为 `visibility: "list"` 的条目。
4. 发送流式请求。

```jsonc
{
  "extensions": { "sources": ["contrib"], "install": ["chatgpt"] },
  "providers": {
    "chatgpt": {
      "type": "chatgpt--open_responses",
      "base_url": "https://api.openai.com/v1",
      "quota": { "probe": "chatgpt_twin" }
    }
  }
}
```

## 登录

### 在管理面板中登录

打开 **提供方 → 该提供方 → 认证**。点击 **开始浏览器登录**，网关会返回授权 URL
并在新标签页中打开；完成应用授权后，把地址栏中的完整 callback URL 粘贴回面板。
PKCE verifier、state 和 nonce 都保存在该提供方的私有状态目录中，面板只提交授权码，
因此浏览器侧不会接触任何 token。交换成功后，面板会显示账号和 token 到期时间。

已连接时再次点击 **开始浏览器登录** 就是重新登录：新的 challenge 会取代未完成的
旧 challenge，完成后覆盖已保存的记录。旁边的 **安装记录** 仍然用于安装在其他机器上
生成的记录。

### 使用 CLI

登录需要一个浏览器和一个 loopback 监听，因此它在有浏览器的一侧完成 —— 不一定是网关主机：

```bash
llm-rosetta gateway credential chatgpt --out record.json
```

该命令运行 shim 的交互式登录，并把凭据记录以 `0600` 权限写入文件。请尽快把记录交给网关
—— ID token 在收到时即刻验签，放了一夜的记录会被拒绝，只能重新登录：

- **管理台** → Providers → 该提供方 → **凭据** → **安装记录**。管理台同时显示已登录的
  账号、访问令牌的到期时间、**管理用量**（shim 声明了页面时）以及 **退出登录**。
- **API**：`PUT /admin/api/config/providers/<name>/credential`，请求体即记录本身。

安装成功后会立即重新填充运行中的提供方，无需重启。重复登录是安全的：轮换的 refresh token
会被替换，而账号身份（验签后的 `sub`）不变。

## 模型列表

该路由返回 `{models: [{slug, visibility, …}]}`，而不是 `{data: […]}`。shim 只保留
标记为 `visibility: "list"` 的条目，并保持服务端顺序。

这个列表是**登录账号的授权范围**，不是 Platform API 的完整目录。它通常比
`openai--open_responses` 可用模型少，并且随套餐或应用授权不同而变化；公开存在的模型
可能不在其中，直接指定该模型会在上游失败。套餐变化后重新拉取列表即可，新授权的模型
无需重启就会出现。

## Token 有效期与刷新

访问令牌有效期 **3600 秒**。exchange 写入记录的刷新时间是生命周期的 80%
（`earliest_refresh_at`，2880 秒，提前 12 分钟），shim 也声明了
`token_refresh_interval: 2880`，因此定时刷新会在 token 仍然有效时完成续期。这 12 分钟
用于覆盖时钟偏差、token 端点延迟和一次重试。

刷新是异步的：刷新循环会 await exchange，其中阻塞的 HTTP 放在工作线程中执行，命令则
使用异步子进程。如果请求仍遇到已过期的 token，会在一次反应式 `401` 刷新后重试一次。
面板中的 **立即刷新** 会立即取 token；当前 token 仍然新鲜时，exchange 会直接返回它，
不会轮换 refresh token。

如果套餐签发的有效期不同，可在提供方配置中用 `token_refresh_interval` 覆盖；小于
60 秒的值会被拒绝。

## 网关实际发送的内容

这条通道接受的 Responses 字段远少于格式本身允许的范围。shim 的请求变换会去掉它拒绝的
字段，而不是让请求失败，同时强制它要求的字段：

| 字段 | 处理方式 |
|:---|:---|
| `store` | 强制为 `false`（通道要求如此，无论是否发送） |
| `previous_response_id` | 去掉 —— 通道不保留服务端状态，历史必须放在 `input` 里 |
| `temperature`、`top_p`、`max_output_tokens`、`top_logprobs` | 去掉 |
| `background`、`conversation`、`max_tool_calls`、`metadata`、`moderation`、`multi_agent`、`prompt`、`prompt_cache_retention`、`safety_identifier`、`truncation`、`user` | 去掉 |
| `input` 中 role 为 `system` 或 `developer` 的条目 | 移出 `input` —— 开头的条目并入 `instructions`，中途的改写为用 `<system>…</system>` 包裹的 user 轮次 |

被去掉的字段会出现在请求日志的已应用变换列表里（`drop_refused_fields(...)`），请求本身
仍然成功。`instructions` 承载系统提示，`input` 承载完整历史，函数工具按通道期望的命名空间
发送。

**`input` 中不允许出现 system 条目。** 只要数组中任意位置（包括**第一条**）出现这类条目，
通道就用 `400 {"detail":"System messages are not allowed"}` 拒绝整个请求——这不只是对话
中途出现 system 的情况。把系统提示当作 `input` 条目而不是 `instructions` 发送的 Responses
客户端，第一个请求就会被拒；从 Chat Completions 转换来的请求，中途的 system 消息也会保留
成条目。因此 shim 执行 IR 层提升变换（`hoist_late_system_messages()`）：在别的通道上它
只是缓存前缀的优化，在这条通道上是硬性要求。

**上游必须流式，客户端不必。** 通道只返回 SSE，因此即使客户端只要一次完整响应，
网关也会强制上游 `stream: true`。非流式客户端照常得到服务：网关消费事件流，把它折叠回
这些事件所描述的那一个响应，再用客户端自己的方言写出。任何源格式都支持 —— Messages、
Responses、Chat Completions 客户端都能拿到一个完整响应体。

折叠出的响应拿不到两样东西，因为流事件里本来就没有它们：逐条的 message id 与 `status`，
以及文本部件的 `annotations`。内容、工具调用、推理和 `stop_reason` 都来自流本身，所以
折叠结果与流式回复一致，而不是 Platform API 会返回的那个 JSON 响应体。

## 限制

- **除网页搜索外没有托管工具。** 代码解释器、文件搜索、图像生成、计算机操作、托管 MCP 与
  `tool_search` 都不在声明之列，因为通道会拒绝它们；声明它们等于宣称提供不了的能力。
  `web_search` 工具可用。
- **无法控制输出长度** —— 被去掉的 `max_output_tokens` 网关无法代为执行。
- **套餐窗口**：Plus 的 5 小时窗口在多个应用间共享，每个应用另有周上限。上限在你的
  ChatGPT 设置里、不在 API 后面，所以管理台只能给出链接。
- **折叠出的非流式回复是流的那一份，不是响应体的那一份** —— 条目 id、`status` 与
  `annotations` 没有可搭载的事件（见上）。

## 错误

流开始**之后**才到达的套餐类失败会保留其机器可读的错误码 —— 网关用它终止客户端的流，
而不是笼统的“stream failed”，因为恢复方式不同：

| 错误码 | 状态 | 处理 |
|:---|:---|:---|
| `subscription_sharing_usage_limit_exceeded` | 429 | 暂停套餐请求；查看用量页 |
| `subscription_sharing_user_not_eligible` | 403 | 账号不在该通道 —— 不要重试，也不要重跑登录 |
| `subscription_sharing_usage_unavailable` | 503 | 有上限的退避；保留凭据 |
| `subscription_sharing_unsupported_capability` | 400 | 查看 `error.param`，去掉该字段或工具 |
| `subscription_sharing_route_not_supported` | 403 | 端点或方法不对 |
| `subscription_sharing_invalid_user` | 401 | 凭据失效 —— 重新登录 |
| `subscription_sharing_user_unavailable` | 503 | 有上限的退避 |
| `chatpass_v2_scope_not_authorized`、`chatpass_v2_invalid_authorization_context` | 403 | 授权或配置问题 —— 不要重试 |

在 Responses 层**之前**就被拒绝的请求会返回普通的 `{"detail": "…"}` 响应体；网关保留
该状态码、响应体与 request id，不做改写。

## 安全

- 记录以 `0600` 写在 `0700` 目录下，原子写入，并持有排他锁。每次读写都取锁，因为 refresh
  token 用一次就作废：两次并发刷新会把它轮换两次并丢掉账号。
- 令牌不会出现在管理台、请求日志或凭据列表里；管理台只显示交换摘要允许的账号与到期时间。
- **退出登录**会在服务方允许时于上游撤销授权，并立刻把令牌从网关的 key ring 中移除。手工
  删除记录目录会让网关以为自己仍然连着，直到下一次刷新失败 —— 请使用管理台或
  `DELETE …/credential`。

## 故障排查

| 现象 | 原因 | 处理 |
|:---|:---|:---|
| 启动时提示“需要交互式登录” | `<data_dir>/shim-auth/<provider>` 下没有记录 | 完成登录并安装记录 |
| 粘贴时记录被拒绝 | ID token 已过期，或属于另一个客户端 | 重新登录并尽快粘贴 |
| `subscription_sharing_user_not_eligible` | 账号不在该通道 | 换用有资格的账号；这不是瞬时错误 |
| `400 {"detail":"System messages are not allowed"}` | 请求带了 `system`/`developer` 的 `input` 条目，shim 现在会把它提升出去 | 升级到这条通道带提升变换的版本；客户端无需改动 |
| 几次请求后出现 `usage_limit_exceeded` | 套餐窗口或应用的周上限 | 暂停；打开用量页 |
| 登录后请求仍然 401 | 记录装在了别的提供方名下 | 两个提供方就是两个账号，需分别安装 |
