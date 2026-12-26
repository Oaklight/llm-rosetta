---
title: Google（Antigravity）
---

# Google（Antigravity）

`antigravity--acp` shim 通过服务方自带的 `agy` CLI 使用 Google **Antigravity**
套餐。它不调用 Google 的 Code Assist API：网关在主机上启动 `agy acp`，通过
stdio 与之讲 [Agent Client Protocol](https://agentclientprotocol.com/)，因此
Google 登录、访问 token 与 project 都由 `agy` 保管，与你亲自运行 `agy` 时完全一样。

!!! warning "在把账号指过来之前先读这一段"
    Google 的条款决定谁可以使用该套餐，并且 Google 可能封禁被判定在 Antigravity
    自家客户端之外使用的账号。驱动 `agy` 是从网关使用该套餐最不绕路的方式 —— 它
    本身就是服务方的客户端 —— 但这仍然是一个可能失去的套餐。请使用可以承受损失的账号，
    也不要把这条通道开放给你无法支持的最终用户。

## 为什么用 `agy` 而不是直接调 API

用 Antigravity 自己的 OAuth client 直接调 Code Assist，正是 Google 会封号的做法：
它看到这个请求并非来自 Antigravity 自己的客户端。驱动服务方 CLI 则让每个请求都留在
Google 认可的客户端里。因此凭据归 `agy` 所有，本 shim 不声明任何凭据。

| 路线 | 谁持有登录 | 状态 |
|:---|:---|:---|
| 用 Antigravity 的 OAuth client 调 Code Assist API | 网关 | 不提供 —— 账号会被封 |
| `agy acp`（本 shim） | `agy` | 本仓库支持的路线 |

## Shim

| Shim 名称 | 基础类型 | 传输 | 凭据 |
|:---|:---|:---|:---|
| `antigravity--acp` | `acp` | `acp`（本机进程，stdio） | 无 —— token 在 `agy` 手里 |

`acp` 是一个**仅作上游**的格式：没有客户端会用它请求网关。该类型的提供方是你
已在提供的各格式的**目标**，所以 Chat Completions、Messages、Responses 或
generateContent 请求照常转换后就到达它。

## 前置条件

- **在网关主机上**安装 `agy`，且在 `PATH` 中（或用 `connection.acp_argv` 指定
  其他命令），并已登录：

  ```bash
  agy            # 首次运行：完成 Google 登录
  agy acp        # 网关启动的就是这个命令；Ctrl-D 退出
  ```

- 一个已经拥有你要使用的 Antigravity 套餐的 Google 账号。
- 网关进程有启动子进程的权限。容器部署需要在镜像内带 `agy`，或挂载一份。

## 配置

1. 添加一个类型为 `antigravity--acp` 的提供方，不需要 API Key。
2. 在某个模型的 `providers` 列表里引用它，请求一个 `agy` 提供的模型（见
   [模型](#_2)）：

```jsonc
{
  "providers": {
    "antigravity": {
      "type": "antigravity--acp"
      // 连接参数来自 shim：transport 为 "acp"，argv 为 ["agy", "acp"]
      // 可在提供方上覆盖：
      // "transport": "acp",
      // "acp_argv": ["/usr/local/bin/agy", "acp"]
    }
  },
  "models": {
    "gemini-3.1-pro": {
      "providers": [{"name": "antigravity"}]
    }
  }
}
```

3. 发送请求。流式与非流式客户端都能被服务：网关边接收 agent 的更新边按客户端
   自己的方言写出。

## 登录与持久配置

网关给每个提供方一个位于数据目录下的独立目录，默认是
`<data_dir>/lanes/<provider>`，并用 `--gemini-dir` 指向它来启动 ACP agent 和管理面板的
登录。桌面 Linux 上 `agy` 把 token 放在整机共享的 keyring 里；无头主机或容器里没有
keyring，`agy` 会把文件形式的 token 写在该目录下。把网关的数据目录挂载到卷上，
重启网关或部署新镜像后都能复用这次登录。在提供方条目里设置 `lane.home` 可以切换到
另一个已保存的目录：

```jsonc
"antigravity": {
  "type": "antigravity--acp",
  "lane": {"home": "saved/antigravity-work"}
}
```

`lane` 是 0.14.0 起的规范配置块；`acp` 是已弃用的别名，仍可继续使用一个 minor。
同一个提供方条目只能写其中一个，两者同时出现会被拒绝。

认证卡片提供 **Start browser sign-in**：它运行
`agy acp --login --gemini-dir <home>`，打开 Google 登录页，接收粘贴的授权码，
并报告账号。无头主机无法反查账号，因此登录成功后还会在同一目录写一个不含机密的
标记文件（`.llm-rosetta-login.json`）；重启后面板仍显示 **已连接** 就是靠它。
标记里只有时间戳，没有任何 token。

## 切换 agent 版本

agent 命令指定的是**安装**，`lane.home` 指定的是**配置**。要运行另一个 `agy`
版本，把 `lane.argv` 指向它，配置目录保持不变：

```jsonc
"antigravity": {
  "type": "antigravity--acp",
  "lane": {
    "home": "saved/antigravity-work",
    "argv": ["/opt/agy-1.7/bin/agy", "acp"]
  }
}
```

旧的顶层 `acp_argv` 仍可作为别名使用。默认按可执行文件名决定是否加固：命令的
可执行文件名为 `agy`（`agy`、`agy.real`、`agy.exe`）时，网关会套用自己的配置：
`--gemini-dir`、无工具 agent、拒绝一切的 `PreToolUse` 钩子和会话闸门都保留。
因此切换版本既不会重新放开主机工具，也不会丢失登录。

改名后的下载（如 `agy-1.7`）或包装脚本无法按名字识别。用 `"harden": true`
强制对该命令套用配置——包装脚本必须把 `agy` 的参数继续传下去。设为
`"harden": false` 时命令逐字执行；如果它启动的是 `agy`，还必须显式指定
`--gemini-dir`，否则 agent 与登录无法共用配置，该条目会被拒绝。

若命令把整条 agy 调用藏进 shell 字符串（如 `["bash", "-lc", "… agy acp"]`），
其中没有字面量 `acp` 子命令，面板会拒绝为它启动登录；请改用
`["<agy>", "acp"]`，或在该配置目录里直接运行 CLI 登录。

如果命令本身已经带 `--gemini-dir`，该目录就是登录写入的配置目录。不要设置
`lane.home`，或把它设为同一路径：两个不同目录会被拒绝，而不是让 agent 与登录
各写一处。

## 模型

请求里的模型名会作为该会话的 `model` 选项交给 agent。模型名是 agent 自己的，
不是本仓库的 —— 从 agent 取（`agy` 会列出模型；ACP 会话也会以 `model` 选项
公布可选值）。当已有会话的历史延展台账记录且请求了不同的模型时，会通过
`session/set_config_option` 原地切换：切换成功会更新台账，若 agent 的返回中指明了
生效模型则采用该值。切换被拒绝只记录警告，不致命：会话保留旧模型，响应报告这个旧模型
而不是请求的模型，之后再次请求新模型时会重试切换。历史不再延展台账记录时会关闭会话，
按请求的模型重放进一个新会话；新会话上的切换被拒绝同样报告该会话自己的模型。轮次进行中
观察到 `config_option_update` 也会更新台账的模型，但已开始或挂起的轮次保持它开始时
使用的模型。

### 模型发现 { #model-discovery }

管理面板的 **Fetch Models** 可以在不发送 prompt 的情况下列出 agent 的模型。ACP
transport 在提供方已有的进程上打开一个一次性会话，读取会话完整的 `model` 配置选项
（来自 `session/new` 响应，以及已经排队的完整 `config_option_update`），然后关闭该
会话。发现过程不进入对话台账，也不注册 MCP 端点。agent 没有公布 `model` 选项，
或者公布了选项但没有任何值时，会如实报告，而不是退回会话当前模型或凭空编造厂商
列表。

成功公布过的目录按提供方缓存五分钟（`MODEL_CACHE_TTL` = 300 秒），键是本地、不含
令牌的账号/套餐指纹（凭据令牌摘要、声明的 argv、lane home，以及任何本地账号/套餐
事实或认证交换的 `account_id` / `describe` 摘要）。提供方重载或销毁、进程被丢弃、
观察到 `config_option_update`，或指纹变化时都会使缓存失效。失效前开始的发现仍会把
结果返回给当时的调用方，但标记为 `stale`，不会写回缓存。ACP 没有账号/套餐推送通知，
因此没有交换身份时，五分钟 TTL 就是新鲜度的上限。

列表失败时，抓取对话框会保留该通道自己的引导（例如 agent 以未登录为由拒绝
`session/new` 时提示在网关主机登录），并带有 `discovery_timeout`、
`agent_start_failed`、`agent_refused_session`、`model_option_missing`、
`model_option_empty` 或 `discovery_failed` 等代码。

## 传递了什么

| 请求侧 | 处理 |
|:---|:---|
| System instruction | agent 接受时作为单个字符串发送 |
| 对话 | 按顺序渲染成带标签的文本块（`[User]`、`[Assistant]`、`[Tool result]`） |
| 图片 | 作为内联图片块，跟随所属消息的文本 |
| 工具声明 | 作为回环 MCP 服务器交给 agent —— 模型可以调用它们 |
| `tool_choice`、`tool_config` | 丢弃并报告 |
| `generation`、`response_format`、`reasoning`、缓存设置 | 丢弃并报告 |
| 文件与音频部分 | 丢弃并报告 |

| 响应侧 | 处理 |
|:---|:---|
| 消息块 | 作为 text delta 流出 |
| 思考块 | 作为 reasoning delta 流出 |
| usage 更新 | 记为上下文占用，而不是单轮 token 账单 |
| 停止原因 | 映射为 IR 的 finish reason（`end_turn` → `stop`、`max_tokens` → `length` 等） |
| 工具调用 | 作为工具调用事件呈现；该轮以 `tool_calls` 停止，直到下一个请求带回结果 |

每个被丢弃的字段都会产生一条转换警告，所以请求日志会说清这条通道没能带走什么。

客户端工具把客户端留在回路里。请求声明一个会话 id 与一个或多个工具；agent 通过
网关的回环 MCP 端点调用其中一个，网关以该调用和 `stop_reason: "tool_calls"`
结束这次响应，客户端在下一个请求里带回结果。网关回答挂起的 MCP 调用，agent 继续
同一轮。声明了工具但没有会话 id 的请求会收到 `400`，因为结果无法找回对应的轮次。
已在 `agy` 1.5.14 上实测；1.5.13 通过 `call_mcp_tool` 元工具走同一条调用。

工具集合是会话的属性，不是单轮的设置。agent 在会话打开时固定它的 MCP 服务器
列表，所以只要请求声明的工具与该会话不同 —— 新增或移除工具、禁用工具、刷新
schema —— 网关就关闭会话，把整段对话重放进一个列出新工具集合的新会话。仅有顺序
不同不算变化：会话的工具摘要是规范化的，同一组定义换一个顺序仍复用会话。带工具
结果的请求如果同时也改变了工具集合，同样如此：网关放弃挂起的调用并重放历史，
而不是继续使用旧的桥接。

## 添加另一个 ACP agent { #second-agent }

添加 ACP agent 只需要一个 shim 树和一个提供方条目，不需要改网关 Python。服务方清单
声明厂商；一个叶子 `provider.yaml` 写明 shim 名、格式 `acp`、默认能力和
`connection.acp_argv`；提供方条目选择该 shim。`base_url` 只是占位，永远不会被连接。

```yaml
# <shim root>/secondagent/provider.yaml
name: secondagent
connection:
  keyless: true
```

```yaml
# <shim root>/secondagent/llm/provider.yaml
name: secondagent--acp
model_type: llm
format: acp
default_capabilities: [text]
connection:
  base_url: http://second.local   # 占位；永远不会连接
  transport: acp
  acp_argv: ["/usr/local/bin/second-acp", "acp"]
```

```jsonc
{
  "providers": { "second": { "type": "secondagent--acp" } },
  "models": { "second-model": { "providers": [{"name": "second"}] } }
}
```

提供方级的 `lane.argv`（或旧别名 `acp.argv` / 顶层 `acp_argv`）优先于 shim 的
`connection.acp_argv`。是否加固按可执行文件名判断：只有 `agy` 可执行文件会套用网关
自有的加固配置；非 `agy` 命令不会被加固，也不会写入 agy 配置。可选的连接字段包括
`acp_env`、`acp_env_unset` 和 `acp_session_meta`（在 `session/new`、
`session/load`、`session/resume` 上额外携带的 `_meta`），以及
`default_capabilities`。`tests/gateway/test_acp_second_agent.py` 中的离线契约测试
就是这样注册第二个 agent，并端到端完成一次对话请求。

## Agent 契约 { #agent-contract }

网关用 stdin/stdout/stderr 管道启动 `acp_argv`，在 stdin/stdout 上讲换行分隔的
JSON-RPC 2.0。子进程继承网关环境变量，先去掉 `acp_env_unset`，再加上 `acp_env`
（后者优先）；lane 有 home 时还会加上 `LLM_ROSETTA_ACP_HOME`。工作目录依次取提供方
的 `acp_cwd`、请求的 `cwd`，否则为系统临时目录下按提供方生成的草稿目录（加固的
`agy` 使用 `<lane>/workspace`）。

进程与会话都有上限：每个提供方槽位（默认 1，`lane.processes` 可调高）在首次请求时
惰性启动一个进程并按提供方池化；会话绑定到打开它的槽位，按最少负载分配；同一会话
或同一进程的轮次由锁串行化。进程退出或某一轮卡住时会被丢弃，下一个请求重新启动；
应用关闭时关闭所有 lane transport。启动握手（`initialize`）与轮次共用同一个
截止时间：超时未完成握手的进程会被停止，请求返回 `503`。子进程的 stderr 会按有界块
排空并以 debug 级别记录日志，因此日志很多的 agent 不会因管道写满而阻塞。会话台账保存在网关进程内存中，键为
`(提供方配置名, 客户端声明的对话 id)`，重启后不保留。默认空闲 TTL 为 1800 秒，
每个提供方最多 32 个活跃会话、最多跟踪 4096 个 prompt 块。未声明对话 id 的请求会
使用一次性会话；声明了工具但没有声明 id 的请求会在启动进程前以 `400` 拒绝。客户端
不声明文件系统或终端能力，因此 agent 的 `fs/*` 和 `terminal/*` 请求会收到 JSON-RPC
错误（`<method> is not available: agent tools are off`）；agent 如需文件或终端操作
必须在自己进程内完成。支持协议版本 1 和 2（客户端先尝试 v2，遇到 `-32022`、
`-32600` 或 `-32602` 时以 v1 形状重试）。

容量可以在不启动进程、不读取请求内容的情况下观察：`AcpTransport.capacity_snapshot()`
报告每个提供方配置的进程槽位与活跃进程、台账会话（上限、活跃、存活、空闲 TTL）、
挂起的工具轮次数，以及全局合计。需要认证的 `GET /admin/api/capacity` 在
`lanes.acp` 下返回该按提供方的快照；存在 ACP 通道时，公开的 `GET /health` 会附加
`acp_capacity`：`providers`、`processes {limit, active}` 与
`sessions {limit, active, live}`。公开块只含聚合计数 —— 不出现提供方名称、命令、
路径、会话 id 或凭据。

### 必须实现的 JSON-RPC 方法

| 方法 | 何时调用 | 必须的结果 | 缺失或损坏时 |
|------|----------|------------|--------------|
| `initialize` | 启动后的第一次调用 | `protocolVersion` 为 1 或 2；`agentInfo`、`agentCapabilities` 和 `authMethods` 可选 | 报错或不支持的版本 → `503` `could not start the ACP agent`，进程停止，不打开会话。在轮次截止前无响应 → `503`，进程停止且不会进入池中。 |
| `session/new` | 每个新会话 | 请求带 `cwd`、`mcpServers` 和可选的 shim `_meta`；契约要求返回非空 `sessionId`（`modes` 与 `configOptions` 可选），但当前轮次路径不校验缺失或为空的 id | JSON-RPC 错误 → `502`，消息匹配登录提示时返回带登录引导的 `503`。在轮次截止前无响应 → `503`，丢弃进程。 |
| `session/prompt` | 每一轮 | 请求带 `sessionId` 和 prompt 块（`text`、内联 `image`）。v1 结果带 `stopReason`（`end_turn`、`max_tokens`、`max_turn_requests`、`refusal`、`cancelled`）；v2 用 `messageId` 确认，并以 `session/update` 的 `state_update` `{"state":"idle","stopReason":...}` 结束 | JSON-RPC 错误 → 错误 chunk 和 `502`。轮次中途进程退出或超时 → 失败 chunk，忘记会话并丢弃进程。 |
| `session/close` | 一次性轮次完成、流被放弃或失败、台账淘汰 | 请求为 `{"sessionId": ...}`；接受任意结果 | method-not-found 或无响应在最多 5 秒后被忽略；已完成的文本轮次仍然成功。 |

### 可选方法

| 方法 | lane 何时调用 | 缺失时的行为 |
|------|---------------|--------------|
| `session/set_mode` | agent 工具未加固且请求没有声明工具时：会话公布了 `plan` 就用它；没有公布任何模式时探测 `plan` | 非 `agy` agent 没有公布模式并返回 `-32601` 时容忍（每进程只探测一次）；没有 `plan` 的 `agy` 以 `502` 失败；其他错误以 `502` 失败；无响应在设置截止时间以 `503` 失败并丢弃进程。加固的 `agy` 跳过该调用。 |
| `session/set_config_option` | 延展中的会话模型与请求的 `model` 不同时 | 成功则原地切换并更新台账（若 agent 的返回指明了生效模型则采用该值）。拒绝时记录警告且不致命：该轮继续使用并报告会话的旧模型，后续请求会重试切换。历史不再延展时改为重放进新会话。 |
| `session/resume` | 台账里的会话不活跃且 agent 公布支持 resume | 若公布 `session/load` 则降级到它，否则新建会话并重放完整历史。 |
| `session/load` | 不可 resume 且 agent 声明支持 load | 同样回退为新建会话并重放完整历史；`session/load` 期间重放的 update 会被排空且不转发给客户端。 |
| `session/cancel` | 超时、放弃或工具被拒时发送的通知 | 对网关无害；agent 应停止进行中的轮次。 |
| `authenticate`、`logout`、`auth/*`、`session/list`、`session/delete` | 当前轮次路径不调用（模型发现也不使用 `session/list`，而是读取 `session/new` 的配置选项） | 不影响轮次。`authMethods` 只记录日志；网关从不传递凭据 —— 登录属于网关主机上的 agent CLI。 |

### `session/update` 种类

每条通知为
`{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":...,"update":{"sessionUpdate":...}}}`。
未知种类会被忽略。

| 种类 | 行为 |
|------|------|
| `agent_message_chunk` 的文本内容 | 文本增量。其他内容类型忽略。 |
| `agent_thought_chunk` 的文本内容 | 推理/思考增量。其他内容类型忽略。 |
| `usage_update` | 上下文占用（`used`、`size`，可选 `cost`）；限流元数据会记入通道配额。`session/prompt` 结果上若有本轮的 `usage` 对象也会读取。 |
| `state_update` 且 `state: "idle"` | ACP v2 要求的轮次结束信号；读取 `stopReason`，有 `usage` 时一并记录。 |
| `tool_call` / `tool_call_update` | 若帧中工具是请求声明过的工具，按工具调用 id 记住，好让后续不带名称的输入增量继续桥接；实际的工具调用 chunk 来自 MCP `tools/call`。其他任何工具帧（文件、shell、网页搜索等）会在 `session/cancel` 和关闭会话后以错误 chunk（`502`）停止该轮；不允许任何主机工具。 |
| 其他种类（`available_commands_update`、`plan`、`current_mode_update`、`config_option_update` 等） | 不影响轮次输出；观察到 `config_option_update` 会使模型发现缓存失效，并在其中指明模型时更新台账的模型，但不会改写已开始或挂起的轮次。 |

### 通过 MCP 的客户端工具

请求声明工具时，`session/new` 会携带名为 `llm_rosetta_tools` 的回环 HTTP MCP
服务器（`{"name":"llm_rosetta_tools","type":"http","url":
"http://127.0.0.1:<port>/mcp/<token>","headers":[]}`）。agent 必须在该 URL 上通过
POST JSON-RPC 讲 MCP streamable HTTP（GET 返回 405）；该端点处理 `initialize`、
`server/discover`、`ping`、`tools/list`、`tools/call`、`resources/list`、
`prompts/list`、`logging/setLevel` 与 `notifications/cancelled`，且只提供该会话令牌
对应的工具。

agent 的 MCP 服务器列表在一个会话内固定不变：请求的工具集不同（新增、移除、禁用
或 schema 变化；顺序不计）时，网关关闭会话并重放进一个新会话。agent 调用工具时必须
发送 `session/request_permission`，提供的选项种类为
`allow_once`/`allow_always` 或 `reject_once`/`reject_always`。网关只批准桥接的工具
调用；其他权限请求都以第一个拒绝选项拒绝（没有提供拒绝选项时返回
`{"outcome":{"outcome":"cancelled"}}`），缺失裁决绝不会变成允许。`tools/call` 会挂起
agent 的轮次：API 响应以工具调用结束，agent 的 MCP 调用保持挂起，直到下一个 API
请求带回匹配的结果（或超时/关闭时放弃）。如果 agent 从未调用 MCP 端点，不会产生
工具调用 chunk。agent 自己运行的命令永远不会被允许；内置 `tool_call` 帧会在权限往返
起作用之前就停止该轮。

### agent 缺少某一部分时的行为

| 缺失或损坏的部分 | 网关行为 |
|------------------|----------|
| `initialize` 报错 | `503` `could not start the ACP agent`；进程停止，不发送 `session/new`。 |
| `initialize` 卡住 | 在轮次截止时间后返回 `503`；进程停止且不会进入池中。 |
| `session/new` 报错 | `502`；消息匹配登录提示时返回带登录引导的 `503`。 |
| `session/new` 超时 | 在轮次截止时间后返回 `503`；丢弃进程。 |
| `session/prompt` 报错 | 错误 chunk → `502`。 |
| `session/prompt` 超时 | 在轮次截止时间后产生失败 chunk；尝试 cancel 与 close，丢弃进程。 |
| `session/close` 报错或卡住 | 最多 5 秒后被忽略；已完成的轮次不会失败。 |
| 非 `agy` 的 `session/set_mode` 返回 `-32601` 且未公布模式 | 容忍；会话按启动时的模式运行（每进程探测一次）。 |
| 既无 `session/resume` 又无 `session/load` | 新建会话并重放完整历史。 |
| 未知 `session/update` 种类 | 忽略。 |
| `session/new` 返回缺失或空 `sessionId` | 轮次路径不校验；后续 `session/prompt` 会原样携带（由 agent 行为决定）。模型发现则会报错。 |
| agent 启动内置工具 | 以错误 chunk 停止该轮 → `502`；主机无副作用。 |

## 限制

- **客户端工具需要会话 id。** 客户端的结果按会话匹配回挂起的那一轮，所以声明了
  工具的一次性请求会被拒绝（`400`），而不是让调用丢失。请求带工具时请声明会话
  id（见下一条）。
- **改变工具集合要付一次重放。** agent 的 MCP 列表在一个会话内固定，所以第一个
  新增、移除或刷新工具的请求会打开新会话并重发整段对话。这是正确的，但不是免费
  的；对延迟敏感时，尽量保持一个会话的工具集合稳定。
- **agent 自带的工具始终关闭。** `agy` 在网关自有的配置中运行：不带工具的自定义
  agent、只允许网关回环 MCP 服务器的 `PreToolUse` hook、
  `toolPermission: strict`，以及拒绝每一个内置工具的 ACP 客户端。一旦内置工具
  启动，该轮返回 `502`，而不是在主机上执行。
- **客户端声明了会话，就一个会话对应一个对话。** 声明了会话 id 的请求
  （`x-claude-code-session-id`、`x-opencode-session`、任何值形如 id 的
  `x-<vendor>-session-id`，或请求体的 `metadata.user_id.session_id` /
  `prompt_cache_key`）会跨轮保留它的 agent 会话：台账记着 agent 已经看过哪些
  prompt 块，所以下一轮只发送新增的尾部。历史不再是对该记录的延展时 —— 某一轮被
  改写、上下文被压缩 —— 网关关闭会话，把整段对话重放进一个新会话。没有声明会话的
  请求仍然一个请求一个会话，因为猜出来的身份可能把一个对话的记录交给另一个对话。
- **重启后每个对话各重放一次。** 台账是易失的：它描述的是活着的 agent 会话，
  所以重启后从空开始，每个对话的第一轮都会重新发送完整历史。
- **进程与会话都有上限。** `lane.processes`（默认 1）决定该提供方运行几个 agent
  进程 —— 一个进程一次只处理它的会话中的一轮，所以这项才决定两个对话能否并行；
  `lane.max_sessions`（默认 32）与 `lane.session_ttl`（秒，默认 1800）约束这些进程
  持有多少，空闲会话由周期性清扫交还，而不是等到下一个请求到来。
- **工作目录仍是主机的。** agent 的内置工具无法运行，但会话的 `cwd` 是真实的。
  除非请求自带 `cwd`，网关会指着系统临时目录下的一个草稿目录
  （`llm-rosetta-acp/<provider>`）。
- **套餐窗口与限额由 Google 决定**，这里看不到。
- **`base_url` 只是占位。** `http://agy.local` 存在是因为传输契约与 HTTP 通道共用；
  没有任何代码会去连接它。
- **第二 agent 契约。** 添加另一个 ACP agent 只需要 shim 树和配置；必须与可选的
  JSON-RPC 方法及失败映射由 `tests/gateway/test_acp_second_agent.py` 的离线测试固定，
  并记录在本页。`initialize` 与轮次共用截止时间，子进程 stderr 会被排空，登录 `503`
  引导会指明配置的 agent —— 只有在命令是可执行文件 `agy` 时才显示 Antigravity
  终端登录提示。

## 错误

| 现象 | 含义 | 解决 |
|:---|:---|:---|
| `503` “could not open a session … Sign the agent CLI in” | agent 拒绝 `session/new`，通常是没人登录 | 在网关主机上用 `agy` 登录后重试 |
| `503` “could not start the ACP agent ['agy', 'acp']” | 命令不在 `PATH`，或启动即退出 | 为网关进程的用户安装 `agy`，或设置 `connection.acp_argv` |
| `502`，正文是 agent 自己的话 | 非登录类拒绝（agent 不认的模型、上游错误） | 读这条消息；它是 agent 给的 |
| 流中途出现错误事件（`finish_reason: error`） | 轮次开始后 agent 失败 | 请求日志里有原因 |
| 每轮都很慢 | 请求没有声明会话 id，所以每轮都开会话并重放历史 | 声明会话 id（见「限制」） |

## 安全

- 网关从不持有、读取或记录 Google token：`agy` 把它存在 keyring 里，或在无头主机上
  存在该通道的持久目录里。网关只在那个目录写一个不含机密的时间戳标记。
- agent 在网关自有、且每次会话前都会被重写的配置中运行：它的内置工具无法在主机上
  执行，客户端工具只能通过网关的回环 MCP 端点到达它。
- agent 每个提供方启动一次并跨请求复用；网关退出时停止它。一个提供方是一个进程，
  而不是每个请求一个进程。
- 子进程继承网关的环境变量。shim 的 `connection.acp_env` 或提供方的 `acp_env`
  可以新增或覆盖指定的变量，同时保留 `PATH` 与登录存储；如果 `agy` 会从环境中读取
  敏感内容，用 `lane.argv` 包一层来清理环境。
