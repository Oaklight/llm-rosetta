---
title: Changelog
---

# Changelog

All notable changes to LLM-Rosetta are documented here. This project follows [Keep a Changelog](https://keepachangelog.com/) conventions.

## [未发布]

## v0.14.5.dev1 — 2026-12-31

### 新增
- **MiniMax M Plan 配额探测**（[#2266](https://github.com/Oaklight/llm-rosetta/pull/2266)）：官方 MiniMax LLM shim 增加 M Plan 账户额度探测，使配额感知的凭据轮换和路由可以使用实测剩余额度。

### 变更
- **Zerodep 传输依赖**（[#2265](https://github.com/Oaklight/llm-rosetta/pull/2265)）：将 vendored `httpclient` 更新至 0.9.0、`mcp` 更新至 0.5.1、`sse` 更新至 0.4.3。`httpclient` 和 `mcp` 提供可选的异步 UDS 能力，但网关未启用。MCP 现在应答服务端发起的请求，同级模块导入不再修改 `sys.path`。客户端可控的 MCP fetch 继续校验公网地址并固定连接地址，拒绝 proxy 和 redirect。

### 修复
- **Open Responses 输出 token 下限**（[ed0b6ffd](https://github.com/Oaklight/llm-rosetta/commit/ed0b6ffd6cac782aafc2d47b09fb28e1f8334a01)）：低于 16 的 `max_output_tokens` 提升至 API 最低值并记录调整。gateway preflight token 计数探测也改用 16，避免上游拒绝值为 1 的请求；vendor-specific shim 可以覆盖该下限。
- **MCP 回复任务关闭清理**（[#2265](https://github.com/Oaklight/llm-rosetta/pull/2265)、[zerodep#390](https://github.com/Oaklight/zerodep/pull/390)）：`StreamableHTTPTransport.close()` 现在在旧版会话清理或 `AsyncClient.aclose()` 前回收已取消的回复任务，避免回复 POST 的生命周期超出 HTTP 客户端。回归测试固定该顺序，并在 `mcp` 0.5.0 上按预期失败。

## v0.14.4 — 2026-12-27

### 新增
- **文本工具调用救援与请求侧渲染**（[#2060](https://github.com/Oaklight/llm-rosetta/issues/2060)、[#2233](https://github.com/Oaklight/llm-rosetta/pull/2233)、[#2235](https://github.com/Oaklight/llm-rosetta/pull/2235)、[#2236](https://github.com/Oaklight/llm-rosetta/pull/2236)、[#2238](https://github.com/Oaklight/llm-rosetta/pull/2238)、[#2239](https://github.com/Oaklight/llm-rosetta/pull/2239)、[#2241](https://github.com/Oaklight/llm-rosetta/pull/2241)、[#2245](https://github.com/Oaklight/llm-rosetta/pull/2245)、[#2246](https://github.com/Oaklight/llm-rosetta/pull/2246)）：shim 可以选择 `hermes`、`mistral`、`llama3_json`、`qwen3_xml`、`kimi_k2`、`xml_invoke` 和 `json_fence` 文本方言。响应侧的 `tools.tool_call_parser` 在该轮没有结构化调用时，救援完整、独占行且工具名已声明的调用；请求侧的 `tools.tool_call_renderer`（独立于解析器）把历史 assistant 工具调用和方言所需的工具结果渲染成 prompt 标记。主体与流式路径共用解析器和安全门禁；畸形、不完整、行内或未声明的标记保留为文本并产生转换警告；加载器和发布的 schema 拒绝未知方言 id。
- **提供方分组全量获取**（[#2009](https://github.com/Oaklight/llm-rosetta/issues/2009)、[#2247](https://github.com/Oaklight/llm-rosetta/pull/2247)）：账号卡片可以并行获取每个已启用渠道的模型列表，显示每个渠道的成功或错误（失败渠道不参与合并但保持可见），把成功目录合并成可按渠道通道、可编辑别名和勾选状态审核的行，再通过 `POST /admin/api/config/provider-groups/<group>/models/apply` 仅应用审核后的子集。服务端在写入前校验所有行和渠道，保留已有模型和通道，跳过已存在的通道，拒绝已禁用的渠道，并在一无所改时返回 `409`；部分失败会先要求确认，绝不应用失败渠道。单渠道获取、手动编辑和显式共享别名流程保持不变。
- **ACP 模型发现**（[#1604](https://github.com/Oaklight/llm-rosetta/issues/1604)、[#2249](https://github.com/Oaklight/llm-rosetta/pull/2249)、[#2253](https://github.com/Oaklight/llm-rosetta/pull/2253)）：ACP transport 通过提供方已有进程上的一次不带 prompt 的一次性会话来列出模型：读取会话的 `model` 配置选项（来自 `session/new` 以及已排队的完整 `config_option_update`），随后关闭会话，不进入对话台账，也不注册 MCP。成功公布过的列表按提供方缓存五分钟，键为本地、不含令牌的账号/套餐指纹；配置/账号变化、观察到的配置更新和进程被丢弃都会使缓存失效，失效前开始的进行中发现在结果返回给调用方时标记为 `stale`，不会写回缓存。缺少或为空的模型选项以及超时都会如实报告，管理面板的 Fetch Models 路由会呈现登录引导等通道提示。
- **第二 ACP agent 契约**（[#1604](https://github.com/Oaklight/llm-rosetta/issues/1604)、[#2250](https://github.com/Oaklight/llm-rosetta/pull/2250)）：添加第二个 ACP agent 只需要一个 shim 树和 `connection.transport: acp` 加 `connection.acp_argv`，不需要改网关 Python。离线契约测试固定了必须与可选的 JSON-RPC 方法、`session/update` 处理、回环 MCP 客户端工具、进程/会话上限和失败映射。
- **ACP 容量报告与模型切换语义**（[#1604](https://github.com/Oaklight/llm-rosetta/issues/1604)、[#2255](https://github.com/Oaklight/llm-rosetta/pull/2255)）：ACP transport 通过只读的 `AcpTransport.capacity_snapshot()` 报告每个提供方的进程槽位、活跃进程、台账会话（上限、活跃、存活、空闲 TTL）与挂起的工具轮次；认证的 `GET /admin/api/capacity` 在 `lanes.acp` 下返回该快照，公开的 `GET /health` 仅在存在 ACP 通道时增加不含名称的 `acp_capacity` 聚合（`providers`、`processes`、`sessions`）。模型切换语义也已写入文档：延展中的会话原地切换，成功时更新台账（采用 agent 报告的模型），拒绝时保留并报告旧模型且后续请求重试，历史分叉或新会话切换被拒时报告会话模型，观察到 `config_option_update` 会移动台账模型，但已开始或挂起的轮次保持自己的模型。
- **转换前缀缓存与回放未命中分类**（[#1274](https://github.com/Oaklight/llm-rosetta/issues/1274)、[#2199](https://github.com/Oaklight/llm-rosetta/pull/2199)、[#2206](https://github.com/Oaklight/llm-rosetta/pull/2206)、[#2212](https://github.com/Oaklight/llm-rosetta/pull/2212)、[#2248](https://github.com/Oaklight/llm-rosetta/pull/2248)）：按需开启的 `server.prefix_cache` 转换缓存（默认关闭）在逐字节校验后复用声明会话已转换的 Messages → Chat Completions 前缀，受 `max_bytes`（默认 64 MiB）与 `idle_ttl`（默认 1800 秒）约束，并在 `/admin/api/metrics` 的 `prefix_cache` 下暴露计数。回放工具现在把未命中分类为 `warm_up`、`seed`、`context_change`、`compaction`、`tool_change`、`metadata_change`、`history_rewrite` 或 `other`。已提交的证据覆盖合成负载与推导出的连续轮次；生产环境当时未开启该缓存，因此不声称线上命中率。

### 修复
- **ACP 启动握手、stderr 与模型切换**（[#1604](https://github.com/Oaklight/llm-rosetta/issues/1604)、[#2254](https://github.com/Oaklight/llm-rosetta/pull/2254)、[#2255](https://github.com/Oaklight/llm-rosetta/pull/2255)）：`initialize` 现在与轮次共用截止时间，永不回答的进程会被停止、不进入池中并报告 `503`；子进程 stderr 按有界块排空并以 debug 级别记录；登录 `503` 文案会指明配置的 agent，只有命令为 `agy` 时才显示 Antigravity/Google 登录提示。被拒绝的模型切换不再覆盖报告或台账模型，观察到的配置选项更新会移动台账模型但不会改写已开始或挂起的轮次。
- **Argo Gemini 工具调用 id**（[#2224](https://github.com/Oaklight/llm-rosetta/issues/2224)、[#2231](https://github.com/Oaklight/llm-rosetta/pull/2231)）：缩短超长 `call_g_` id 时把前缀改写为 `call_x_`，截断后的尾部不会再被当作 Gemini thought signature 回放；`call_g_1` 这类短 id 保持不变。
- **Open Responses 推理项顺序**（[#2234](https://github.com/Oaklight/llm-rosetta/issues/2234)、[#2237](https://github.com/Oaklight/llm-rosetta/pull/2237)）：流式响应中的推理项会在下一个输出项开始前关闭，推理增量保留自己的 item id，使加密内容仍绑定到对应项。
- **前缀缓存字节预算**（[#2229](https://github.com/Oaklight/llm-rosetta/pull/2229)）：大于 `max_bytes` 的游标不再被保留，会计为一次淘汰，该请求走普通完整转换。

### 基础设施
- **Claude CLI 验证**（[#2230](https://github.com/Oaklight/llm-rosetta/issues/2230)）：针对已部署的 0.14.4.dev2 镜像进行了一次受监控的九轮运行（五次 Sonnet、四次 Opus），HTTP/上游均为 200，无超时，也没有 Claude 返回的 503（首 token 延迟中位数 1.72 秒）。这是一次短期持续检查，不是长时间浸泡测试，也没有改动任何部署设置。

## v0.14.3 — 2026-12-24

### 新增
- **外部 CLI 升级**（[#2182](https://github.com/Oaklight/llm-rosetta/pull/2182)）：当程序兼容（不低于清单的 `minimum`）但低于清单固定的版本时，扩展卡片提供「升级」。服务端分别判断兼容性与可升级性，更新的版本不会被建议降级，安装 API 不变。扩展清单里的新版本固定值无需改动网关。

### 变更
- **请求日志写入合并提交**（[#2176](https://github.com/Oaklight/llm-rosetta/pull/2176)）：并发的请求日志写入共用一次 `COMMIT`。写入只在覆盖它的提交完成后才确认；失败的写入单元通过 savepoint 单独回滚；低负载下单个写入立即提交，没有定时器。在与生产形态匹配的基准中，5 倍负载下每请求提交数从 2.1 降到 0.3，最长提交停顿从 2989 ms 降到 411 ms；请求延迟和吞吐没有变化。写入语义、行 ID 和错误转储外键均不变。
- **备份不再拖慢启动**（[#2175](https://github.com/Oaklight/llm-rosetta/pull/2175)）：无需迁移的存储在打开时不复制也不扫描。只有迁移前才做一次必需的原子 `premigrate-v<N>-<ts>.db` 副本。每日的定时备份在独立任务中、通过只读连接运行，检查的是副本而不是在线文件，成功后才轮换。没有新增配置项。

### 修复
- **预检放弃**（[#2177](https://github.com/Oaklight/llm-rosetta/pull/2177)）：客户端在预检于本地 lane 队列中等待时断开，不再继续进入真正的请求。
- **本地拒绝时的尝试事实**（[#2178](https://github.com/Oaklight/llm-rosetta/pull/2178)）：本地 lane 的拒绝不再抹掉先前的 `started` 尝试事实，也不再把暂定的进入提升为 `started`；已证明的 `not_started` 会保留。
- **TypeSafe 模型列表**（[#2179](https://github.com/Oaklight/llm-rosetta/pull/2179)）：`typesafe--systemone` shim 声明 `models_path: /v1/models`，拉取模型不再请求 `/models` 并得到 404。

### 基础设施
- **网关性能证据**（[#2180](https://github.com/Oaklight/llm-rosetta/pull/2180)）：与生产形态匹配的压测框架、被否决候选的基准工具和脱敏结果、以及 durable group commit 的匹配结果，归档在 `benchmarks/gateway_db/` 并附索引（`EVIDENCE.md`）。不含运行时代码。

## v0.14.2 — 2026-12-23

### 新增
- **出站连通性发布**：网关可通过 Cloudflare 隧道对外发布。管理面板启动和停止发布并给状态着色；`llm-rosetta gateway connectivity` 安装固定版本的 `cloudflared` 二进制，`serve --connectivity` 选择提供方。
- **本地 lane 有界准入**：本地 lane 限制并发与排队工作量，对饱和的调用方返回 `Retry-After` 并报告容量。`llm_rosetta.contracts` 新增附加的 lane 容量契约（`LaneSaturatedError`、`LaneAbandonedError`、`LaneRequestContext`、`LaneCapacityReporter`）；`SURFACE_VERSION` 不变。
- **管理面板更新提示**：品牌旁的更新标签打开关于页，列出两个包版本、检查核心/网关兼容性并标记更新；二进制安装自行更新，pip 路径不保留 wheel 缓存。
- **提供方登录面板**：shim 声明 `key_label`，提供方编辑器在密钥框上方显示登录面板；设备码带复制按钮显示，不再有粘贴框。
- **管理面板提供方与模型控件**：禁用提供方的配额从缓存读取并按需探测；拉取模型通过所选模型类型的 face shim 执行；扩展卡片可折叠并显示显示名；行操作为图标按钮，密钥从操作列编辑。
- **模型模态**（[#2136](https://github.com/Oaklight/llm-rosetta/pull/2136)）：`/v1/models` 在 capabilities 之外公布 `input_modalities`。

### 变更
- **持久化读写路径**：仪表盘与历史读取走只读连接；请求日志裁剪按批在容量上限以下执行；流的 profile、首 token 时间和用量在一条语句中写回，一次流只需两次提交而不是四次，每次插入的 `COUNT` 和 profile 回读被去掉。
- **请求日志列**只拼写一次，驱动插入、查询和读取规则。
- **每周清理**不再对请求日志写入连接执行 `VACUUM`，改为截断 WAL；运维仍可排队 `data.vacuum`。
- **管理面板搜索**按子串匹配，提供方预设不再提供 base type 下拉框。
- **内置 zerodep 模块**：core 与 gateway 的 yaml 0.4.0 → 0.4.6，gateway 的 httpclient 0.8.0 → 0.8.3。

### 修复
- **Open Responses 流式**：交错的内容块、注释和空槽路由到各自的块，内容块与消息标识在往返后保留。
- **请求日志**：被取消的流会完成其行，日志写入失败时指标用量计数照常记录，非 JSON 的 profile 值只丢弃自身键，失败的请求不计入用量统计。
- **持久化**：失败的写入单元回滚，计数上限裁剪先重新计数，SQLite 缺少 JSON 函数时 profile 合并回退到 Python。
- **Cloudflare 模型列表**（[#2140](https://github.com/Oaklight/llm-rosetta/pull/2140)）：读取 `{result: [...]}` 信封。
- **退休名称**（[#2142](https://github.com/Oaklight/llm-rosetta/pull/2142)）：`openai_chatgpt` 在已迁移厂商和退休名称中改名为 `chatgpt`。
- **视觉探测**（[#2143](https://github.com/Oaklight/llm-rosetta/pull/2143)）使用二进制 JSON 和更充分的推理证据。
- **管理面板修复**：连通性状态徽标和二进制提示随语言切换翻译；提示解析出的 `cloudflared` 二进制并为发布状态着色；配额条在重绘和刷新失败后保留；提供方列表滚动而不是压缩名称列；排序表头保留对齐类；更新标签适配默认栏宽；预设 shim 标志作为回退；模型搜索按子串匹配并按 face 过滤（[#2144](https://github.com/Oaklight/llm-rosetta/pull/2144)、[#2145](https://github.com/Oaklight/llm-rosetta/pull/2145)）；`provider_groups` 保持隐藏（[#2146](https://github.com/Oaklight/llm-rosetta/pull/2146)）。
- **加载器**：manifest schema 声明 `connection.key_label`。

### 基础设施
- **网关基准**：新增模拟上游数据库测试装置、匹配的 A/B 套件驱动和冷启动 profile，并在 README 中记录方法、复现步骤和最终 c6 结果。

## v0.14.1 — 2026-12-19

### 新增
- **监控历史汇总**（[#2133](https://github.com/Oaklight/llm-rosetta/pull/2133)）：60s、5m、1h 和 24h 的吞吐量与延迟窗口改由内存分钟桶和持久化的 `monitor_rollup` 表（迁移 v20）提供，打开更长窗口不再扫描请求日志。
- **仪表盘 token 用量与多语言图表**：仪表盘新增 token 用量图，监控窗口、活动时间范围、图例及相关标签跟随面板语言。
- **管理面板改进**：提供方网格/列表、配额条、API 密钥表、拉取模型抽屉、错误转储工具栏和后台任务表采用新布局、分页与控件。API 密钥表新增限额列、所有列居中、日期补零。
- **筛选工具栏与重置控件**：列表视图共用一套筛选工具栏和“重置”控件。重置会清除可搜索下拉框、自定义输入值和菜单搜索文本，以及已选值。
- **管理面板凭据控制**：提供方凭据开关乐观持久化并合并短时间内的多次操作，提供方编辑器可预览重命名合并并标记重复的上游别名。
- **机器可读配置命令**：`gateway config show` 返回完整文档，`gateway config apply --replace` 写入文档，`gateway credential --json` 服务机器调用方，`gateway key` 从命令行管理密钥。配置引用、schema 版本和提供方状态目录均对外暴露。
- **深色模式标志与主题方案**：提供方标志支持深色变体、对比度感知的图块和色板方案选择器。提供方编辑器移除了单独的深色标志选择框。
- **首事件截止时间与流式故障转移**：首个流事件之前的传输失败、事件前重置和响应头等待会触发重试或故障转移，涵盖 MCP 与 agent 启动阶段。
- **IR 安全检查**：CI 要求破坏性 IR 模型变更同时提升 `IR_VERSION`，网关在启动时校验核心 IR 级别。

### 变更
- **扩展作者工具拒绝将 `model_utils.py` 用作保留模块名**，包括 shim 目录树契约和 `ext check`。
- **离线与命令行配置变更会写入审计**，`gateway config show` 不再触发配置文件迁移。

### 修复
- **跨转换的工具调用历史与推理**：自定义工具历史在需要时按函数重放，重放自定义历史不再修改 IR，Gemini 工具调用签名在 Chat 转换与重放后保留，原生推理摘要和缺失的拒绝内容按来源与目标保留。
- **Open Responses 流式与客户端工具搜索**：拒绝增量路由回原块，终止流事件中的拒绝文本可恢复，流折叠按 choice 隔离，客户端执行的搜索留给调用方，函数目标搜索可往返。
- **故障转移与凭据处理**：凭据拒绝后跳过同级通道，未尝试的凭据在分组故障转移期间保持可用，凭据刷新按截止时间调度并使用绝对截止时间、清理被取消的交换，熔断器按每次提供方尝试准入和记账。
- **请求日志与路由**：故障转移时清理过期的请求日志别名，路由循环只为指向网关的提供方报告并统一主机匹配，路由前的拒绝会写入日志。
- **Docker、HOME 与扩展路径**：命名 home 路径按容器账户解析，二进制入口和直接 CLI 工具共用同一个 ROOT，相对入口在查找前规范化。
- **管理面板修复**：编辑中的对话框点击遮罩不再关闭，待定选择和一次性密钥关闭受到保护，登录后保持当前路由，可搜索筛选器重置会清除全部状态，跳转失败的错误转储会提示可能已被清理或裁剪，失败的标志拉取会缓存以避免重绘闪烁。

### 基础设施
- **CI 与发布**：lint 与 Python 3.10–3.14 测试矩阵分离，发布工作流分别接收网关和核心版本，更新探测按发行包回答。

## v0.14.0 — 2026-12-10

### 新增
- **`serve` 启动时提示新版本，`gateway update` 负责安装**：管理面板气泡背后的探测也会在 banner 之后打印一行，按本安装形态给出升级方式 —— pip 命令、发布二进制的 URL 或 `docker pull`。`gateway update` 在确认后执行 pip 安装（`--check` 只报告，`--yes` 跳过提问）；二进制或容器形态则给出各自的下载方式。稳定版只会看到正式版，候选版会看到后续候选版与正式版，开发版不提示。
- **每次安装只有一个 ROOT**（[#2071](https://github.com/Oaklight/llm-rosetta/pull/2071)）：每个用户一个 ROOT（`LLM_ROSETTA_HOME`），由 `gateway paths` 打印。
- **扩展拥有自己的安装声明**（[#1996](https://github.com/Oaklight/llm-rosetta/pull/1996)）：`extensions.sources`/`extensions.install` 取代 `shims.*`，配置 v6 会自动迁移。
- **批次编解码与网关支持**（[#1934](https://github.com/Oaklight/llm-rosetta/pull/1934)）：`llm_rosetta.batch` 把 IR 条目打包成四种方言，网关可转发、代理或模拟它们。
- **管理面板状态变更可审计**（[#1966](https://github.com/Oaklight/llm-rosetta/pull/1966)）：运维事件覆盖配置、凭据、抓取、性能分析、任务和登录失败，记录路径而非值。
- **破坏性管理操作作为后台任务运行**（[#1965](https://github.com/Oaklight/llm-rosetta/pull/1965)）：可取消的任务返回 `202`，报告进度并写入一条审计记录。
- **冷启动不再重扫整个请求日志**（[#1961](https://github.com/Oaklight/llm-rosetta/pull/1961)）：两个水位线让漂移检查和修复只扫描新行。
- **工具搜索跨提供方工作**（[#1944](https://github.com/Oaklight/llm-rosetta/pull/1944)）：`tool_search` 在同格式转换后仍然保留，并为无法渲染它的上游提供桥接。
- **每个错误码只有一个归属**（[#1955](https://github.com/Oaklight/llm-rosetta/pull/1955)）：`error_codes/` 拥有各张表，shim 按响应体模式对 `403` 分类。
- **`server.extension_install` 可关闭网关侧安装**（[#1845](https://github.com/Oaklight/llm-rosetta/pull/1845)）：安装端点返回 `403`；列出和移除仍然可用。
- **请求日志重新保留对端和原始 `X-Forwarded-For`**（[#1839](https://github.com/Oaklight/llm-rosetta/pull/1839)）：`peer_ip` 和 `forwarded_for` 与 `client_ip` 并列，并带迁移 v17。
- **管理面板可管理每个已安装扩展及其 CLI**（[#1834](https://github.com/Oaklight/llm-rosetta/pull/1834)）：已安装、可安装和来源视图提供检查、更新和移除，另有 `ext install-cli`。
- **扩展是可安装单元，无需 pip 管理**（[#1705](https://github.com/Oaklight/llm-rosetta/pull/1705)）：`ext` 从 `index.json` 安装经 SHA-256 校验的 wheel。
- **一个命令行，带作者工具**（[#1748](https://github.com/Oaklight/llm-rosetta/pull/1748)）：`llm-rosetta` 嵌套 `gateway`/`serve`，`ext new/check/migrate` 强制执行目录树约定。
- **Docker 和 musl 构建把扩展放在配置卷中**（[#1770](https://github.com/Oaklight/llm-rosetta/pull/1770)）：镜像设置扩展和工具目录，musl 固定 Nuitka 4.2.1。
- **`claude_cli` 传输驱动官方 Claude Code CLI**（[#1696](https://github.com/Oaklight/llm-rosetta/issues/1696)）：`claude--messages` 提供方通过 CLI 访问 Claude 套餐。
- **ACP lane 获得登录、会话、额度与工具支持**（[#1681](https://github.com/Oaklight/llm-rosetta/pull/1681)）：由厂商管理的 lane 可登录、持久化登录态，并在本地回答 `count_tokens`。
- **每个提供方条目拥有一个登录档案，Antigravity 有了 lane**（[#1682](https://github.com/Oaklight/llm-rosetta/pull/1682)）：条目不再共享登录，`antigravity--acp` 使用厂商 CLI。
- **网关可安装 shim 包，目录树只有一个契约**（[#1660](https://github.com/Oaklight/llm-rosetta/issues/1660)）：包声明自己的 shim 和核心版本，check/migrate 强制布局。
- **批次模型为每种格式提供记录，并有任务信封**（[#1614](https://github.com/Oaklight/llm-rosetta/pull/1614)）：每种格式声明自己的批次接口，shim 也可以声明。
- **管理面板成为适配手机的终端**（[#1269](https://github.com/Oaklight/llm-rosetta/pull/1269)）：侧栏、吸顶状态栏、共享令牌、文件方案和卡片布局适配手机。
- **提供方一次性声明其标志、分组、提示和凭据字段**（[#1557](https://github.com/Oaklight/llm-rosetta/issues/1557)）：清单携带这些内容，表单负责渲染。
- **石印工具及其条款**（[#1530](https://github.com/Oaklight/llm-rosetta/pull/1530)）：参数化标志、锐利/圆润处理、锚点、对齐、URL 加载和 `TRADEMARKS.md`。
- **Shims 页面可从 shim 添加提供方，并随附六个 shim**（[#1543](https://github.com/Oaklight/llm-rosetta/pull/1543)）：Z.ai、Cohere、Groq、NVIDIA NIM、SiliconFlow 和 ModelScope 加入。
- **密钥自带限额**（[#1554](https://github.com/Oaklight/llm-rosetta/pull/1554)）：按密钥的模型范围和 token 预算在每个接收模型的路径上强制执行。
- **OpenDesign 加入独立 shim 目录**（[#1499](https://github.com/Oaklight/llm-rosetta/issues/1499)）：`opendesign--chat_completions`、`--open_responses` 和 `--messages` 在核心之外发布。
- **提供 `count_tokens`，控制台可自我更新**（[#1404](https://github.com/Oaklight/llm-rosetta/issues/1404)）：Messages 客户端可以先计数，面板提供自己的更新。
- **管理面板管理覆盖、路由和按请求规则**（[#1322](https://github.com/Oaklight/llm-rosetta/issues/1322)）：按提供方覆盖、Routing 面板、按请求规则，已保存条目可探测。
- **瞬时错误或内容拒绝会故障转移**（[#1356](https://github.com/Oaklight/llm-rosetta/issues/1356)）：`failover_on_error` 重试另一个 lane，内容拒绝先试同级 lane。
- **请求日志标明实际服务的 lane**（[#1430](https://github.com/Oaklight/llm-rosetta/issues/1430)）：`upstream_model` 和会话字段记录提供方与上游。
- **OpenAI 的 `compute_units` 在转换后保留**（[#591](https://github.com/Oaklight/llm-rosetta/issues/591)）：usage 对象在 Chat Completions 和 Responses 之间携带计算单位。
- **生成的请求体驱动一致性往返测试**（[#1313](https://github.com/Oaklight/llm-rosetta/issues/1313)）：同格式、跨格式和流式往返，带凭据的部分每周运行。
- **提供方配额与用量计量是核心子系统**（[#1003](https://github.com/Oaklight/llm-rosetta/issues/1003)）：耗尽的窗口降级凭据，路由权衡流量，账本统计每种类型。
- **shim 声明的凭据、管理和 ChatGPT 登录**（[#1056](https://github.com/Oaklight/llm-rosetta/issues/1056)）：shim 随附 `auth.py`，ChatGPT 套餐 shim 用登录代替密钥。
- **引用、工具元数据和流式辅助**（[#1025](https://github.com/Oaklight/llm-rosetta/pull/1025)）：引用获得判别字段，工具元数据得以保留，流会刷新终止事件。
- **非聊天端点通过各自的 shim 解析**（[#1050](https://github.com/Oaklight/llm-rosetta/issues/1050)）：Google 加入 embeddings，MiniMax 新增一族，decision 类型发布。
- **网关路由与韧性**（[#664](https://github.com/Oaklight/llm-rosetta/pull/664)）：加权与亲和策略、单一选择流水线，以及可选的熔断器。
- **`llm_rosetta.api` 和 `llm_rosetta.contracts` 是宿主接口面**（[#1638](https://github.com/Oaklight/llm-rosetta/pull/1638)）：宿主只导入这两者，由 `SURFACE_VERSION` 版本化。
- **agent lane 每个对话保持一个会话**（[#1409](https://github.com/Oaklight/llm-rosetta/issues/1409)）：账本只发送尾部，抽屉分为 Basic 和 Auth。
- **路由与端点控制**（[#1375](https://github.com/Oaklight/llm-rosetta/issues/1375)）：被丢弃的 lane 连同原因保持可见，`<type>_enabled` 可禁用一个端点。
- **更小的便利功能**（[#1298](https://github.com/Oaklight/llm-rosetta/issues/1298)）：一个类型名、一个仪表盘、共享筛选栏、Zen lane 筛选、shim 提示和迁移扫描。
- **提供方与请求设置**（[#1479](https://github.com/Oaklight/llm-rosetta/issues/1479)）：不同主机上的端点、签发的 typed-route 凭据，以及 `server.max_body_size`。
- **可直接从仓库目录树构建容器**（[#1475](https://github.com/Oaklight/llm-rosetta/pull/1475)）：镜像从目录树安装，而不是从 PyPI。
- **`llm-rosetta gateway migrate` 重写 0.14.0 移除所破坏的内容**（[#1656](https://github.com/Oaklight/llm-rosetta/pull/1656)）：配置、数据库和导入路径。

### 变更
- **破坏性变更：** 配置发现只读取 `<ROOT>/config.jsonc`（[#2070](https://github.com/Oaklight/llm-rosetta/issues/2070)）：0.13.0 的三处位置在首次启动时迁入 ROOT。
- **破坏性变更：** `server.trusted_proxies` 取代 `server.rate_limit.trust_proxy`（[#1830](https://github.com/Oaklight/llm-rosetta/issues/1830)）：代理是 CIDR 列表，不再是一个布尔值。
- **破坏性变更：** 错误转储归档为每个转储保存一个 `metadata/<id>.json`（[#1544](https://github.com/Oaklight/llm-rosetta/issues/1544)）：单一的 `metadata.json` 已移除，归档从存储流式读取。
- **破坏性变更：** `ProviderShim.base` 和 `max_tool_description_length` 已改名（[#1661](https://github.com/Oaklight/llm-rosetta/pull/1661)）：shim 声明 `format:` 和 `tools.max_description_length`。
- **破坏性变更：** `embedding` 模型类型拼写为 `embeddings`（[#1267](https://github.com/Oaklight/llm-rosetta/issues/1267)）：其转换器包为 `converters/embeddings/`。
- 同格式 embedding 和 rerank 请求经由 IR 往返（[#926](https://github.com/Oaklight/llm-rosetta/issues/926)），不再跳过转换。
- 转换损失共用同一个 `ConversionWarning` 接收器（[#990](https://github.com/Oaklight/llm-rosetta/issues/990)）：上下文列表、日志调用和标准库 `warnings` 合而为一，被剥离的图片会报告损失。

### 修复
- **`llm-rosetta gateway init` 不再写入占位 provider 和模型**：三个示例条目只作为注释，文件带 `config_version`，首次加载不会重写掉注释；示例使用 `<NAME>` 而不是 `${...}`，因此全新启动不会再记录环境变量未设置的警告。
- **原生二进制会找到宿主机的 CA 证书包**：随二进制打包的 OpenSSL 编译期信任库在宿主机上可能不存在（Arch 上就没有），HTTPS 请求因此报 `CERTIFICATE_VERIFY_FAILED`；入口现在把 `SSL_CERT_FILE` 指向宿主机自带的证书包，二进制镜像也会安装 `ca-certificates`。
- **Python 3.14 和 `-glibc` 镜像可用，原生二进制接受自己的 `-c`**（[#2076](https://github.com/Oaklight/llm-rosetta/pull/2076)）：修复了 libc/libz 和 `Traversable` 导入。
- **`quota.local` 展开 `{lane_home}` 和 `{lane_state_dir}`**（[#2077](https://github.com/Oaklight/llm-rosetta/pull/2077)）：规范的 lane 占位符传入配额命令；`acp` 拼写保留为别名。
- **旧容器卷即使有迁移标记也会清理**（[#2073](https://github.com/Oaklight/llm-rosetta/pull/2073)）：`data/acp` 和 `shims-cache` 移至 `data/lanes` 和 `cache`。
- **`PUID`/`PGID` 决定容器的运行时 uid**（[#1481](https://github.com/Oaklight/llm-rosetta/issues/1481)）：两个 compose 文件都把这对值交给入口点。
- **扩展安装安全，已删除的扩展可重新安装**（[#1714](https://github.com/Oaklight/llm-rosetta/pull/1714)）：处理名称、共享依赖和不可写目录。
- **`llm-rosetta gateway migrate` 重写旧的 `manifest.json` 来源**（[#1819](https://github.com/Oaklight/llm-rosetta/pull/1819)）：来源变为扩展索引。
- **循环 `$ref` schema 不再崩溃，Antigravity schema 不再失败**（[#1977](https://github.com/Oaklight/llm-rosetta/pull/1977)）：`sanitize_schema` 安全地内联引用。
- **带斜杠的 MCP 工具名不再使 OpenAI 或 Anthropic 请求失败**（[#1426](https://github.com/Oaklight/llm-rosetta/issues/1426)）。
- **管理面板界面打磨**（[#1958](https://github.com/Oaklight/llm-rosetta/pull/1958)）：禁用菜单不透明，过期 worker 会退役，标签不换行，标志和锚点正确，扩展适配器删除死分支。
- **无障碍与布局**（[#1551](https://github.com/Oaklight/llm-rosetta/pull/1551)）：标签通过 WCAG AA，浅灰可读，键盘可达，样式表可解析。
- **ACP lane 正确性**（[#1604](https://github.com/Oaklight/llm-rosetta/issues/1604)）：未签名的 lane 无法通过 Test，用量会被报告，计划模式需要声明。
- **未知路径返回 `404` 而非 `405`，管理端属性值经过检查**（[#1676](https://github.com/Oaklight/llm-rosetta/pull/1676)）：CORS 兜底已移除，含特殊字符的转储 id 可用。
- **Shims 面板标明 shim 的提供方，来源不再采用过期的 CDN 副本**（[#1666](https://github.com/Oaklight/llm-rosetta/pull/1666)）。
- **`migrate --db --write` 保留权限位**（[#1665](https://github.com/Oaklight/llm-rosetta/pull/1665)），退役名称错误或类型会指出其文件和路径。
- **凭据与 lane 行为**（[#1615](https://github.com/Oaklight/llm-rosetta/pull/1615)）：拒绝会遍历路由，耗尽的余额会停放其 lane，传输失败会故障转移。
- **流式工具轮次与回退**（[#1606](https://github.com/Oaklight/llm-rosetta/pull/1606)）：流式工具轮次就是工具轮次，回退会报告已移动的部分。
- **模型 lane 管理**（[#1594](https://github.com/Oaklight/llm-rosetta/pull/1594)）：lane 逐个关闭，`failover_on_error` 使加载失败，删除提供方会保留其他 lane。
- **仅流式上游可服务非流式客户端，无原因的未完成轮次以 `length` 结束**（[#1600](https://github.com/Oaklight/llm-rosetta/pull/1600)）。
- **ChatGPT 套餐 lane 在 `input` 中不发送系统消息**（[#1597](https://github.com/Oaklight/llm-rosetta/issues/1597)）。
- **Shim 卡片与选择**（[#1592](https://github.com/Oaklight/llm-rosetta/pull/1592)）：卡片头部形状统一，被拒绝的 shim 不会安装。
- **错误转储导出可用并覆盖整个存储**（[#1544](https://github.com/Oaklight/llm-rosetta/issues/1544)）：列出、筛选和下载读取存储，而不是最新的 500 行。
- **密钥的模型范围在每个路径上都成立，保留处于稳态**（[#1554](https://github.com/Oaklight/llm-rosetta/pull/1554)）：未知转储为空，而不是重建。
- **助手轮次保持其部分顺序，容量拒绝计入该 lane**（[#1481](https://github.com/Oaklight/llm-rosetta/issues/1481)）。
- **Google Interactions 不声明它会拒绝的服务器工具，IR 的 `json_schema` 只有一种形状**（[#1327](https://github.com/Oaklight/llm-rosetta/issues/1327)）：schema 能经受 Google ↔ Responses 绕行。
- **模型测试报告工具调用，批量添加提示读取每种结果**（[#1436](https://github.com/Oaklight/llm-rosetta/issues/1436)）。
- **Shim 来源与安装**（[#1433](https://github.com/Oaklight/llm-rosetta/pull/1433)）：固定摘要的来源来自缓存，过期响应体或磁盘满不会掩盖它。
- **提供方和模型名称不再破坏按钮**（[#1394](https://github.com/Oaklight/llm-rosetta/issues/1394)），命令提供方不能把 `token_command` 保存为密钥。
- **SDK 漂移测试运行，启动时禁用的提供方会被审计**（[#1389](https://github.com/Oaklight/llm-rosetta/issues/1389)）。
- **管理面板会话与布局**（[#1381](https://github.com/Oaklight/llm-rosetta/issues/1381)）：“保持登录”能熬过空闲计时器，滚动条消失不会抬起侧栏。
- **模型类型与路由细节**（[#1364](https://github.com/Oaklight/llm-rosetta/issues/1364)）：裸 `google_generate` 属于 LLM，`upstream_model` 可到达 rerank。
- **转换器与网关行为**（[#1330](https://github.com/Oaklight/llm-rosetta/issues/1330)）：Chat 流携带拒绝，接受的配置能启动，测试会恢复注册表。
- **提供方兼容性**（[#1303](https://github.com/Oaklight/llm-rosetta/issues/1303)）：重命名前的提供方保留其端点，提示缓存保留按侧拼写。
- **拒绝与流分类**（[#1238](https://github.com/Oaklight/llm-rosetta/issues/1238)）：拒绝词在每一段都存活，流式失败像 JSON 一样分类。
- **批次与错误信封**：批次读取器接受运行中的 Gemini Operation，无响应体的拒绝按客户端信封回答。
- **服务器工具与推理往返**（[#963](https://github.com/Oaklight/llm-rosetta/issues/963)）：服务器工具调用存活，推理可重放，流式发出终止事件。
- **孤儿与合成结果，以及请求日志**（[#1228](https://github.com/Oaklight/llm-rosetta/issues/1228)）：孤儿结果被移除，路由前的拒绝会被记录。
- **审计与错误详情**（[#1222](https://github.com/Oaklight/llm-rosetta/issues/1222)）：Digest `Authorization` 行被整体脱敏，未知模型返回 404。
- **定时清理与任务板**（[#1320](https://github.com/Oaklight/llm-rosetta/pull/1320)）：清理跨重启每周运行，任务板把 Requests 和 Ops 分开。

### 移除
- **`python -m llm_rosetta.gateway`**（[#1707](https://github.com/Oaklight/llm-rosetta/pull/1707)）：改用 `python -m llm_rosetta serve` 或 `llm-rosetta gateway serve`；`llm-rosetta-gateway` 脚本保留。
- **`llm_rosetta.gateway` 和 `llm_rosetta.observability` 模块**（[#1708](https://github.com/Oaklight/llm-rosetta/pull/1708)）：改用 `llm_rosetta_gateway` 和 `llm_rosetta_gateway.observability`。
- **0.13.0 的兼容包、别名、转发器和门面**（[#1640](https://github.com/Oaklight/llm-rosetta/pull/1640)）：不再有转发模块，契约位于 `llm_rosetta.contracts`。
- **0.13.0 的提供方类型、裸 shim 名和按提供方命名的 `tool_ops` 别名**（[#919](https://github.com/Oaklight/llm-rosetta/issues/919)）：改用 `chat_completions`、`messages`、`google_generate` 和 `<vendor>--<format>`；改名的工具函数用 `to_chat_completions`、`to_messages` 或 `to_open_responses`（以及对应的 `from_*`）。
- **`openai`、`anthropic`、`google` 和 `profiling` 附加项**（[#1616](https://github.com/Oaklight/llm-rosetta/pull/1616)）：提供方 SDK 属于 `conformance` 附加项，不是运行时依赖。
- **核心随附的 shim 厂商**（[#1660](https://github.com/Oaklight/llm-rosetta/issues/1660)）：`argo`、`moonshot`、`openrouter`、`qwen`、`volcengine`、`xai` 和 `zhipu` 从 contrib shim 源安装。
- **密钥的 `allowed_shims` 列**（[#1554](https://github.com/Oaklight/llm-rosetta/pull/1554)）：由 `allowed_models` 和 `rate_limit` 取代。

### 基础设施
- **发布产物包含各平台二进制**：发布工作流把 Linux、macOS 和 Windows 的 Nuitka 构建（共六个资产）挂到 GitHub Release 上，启动行给出的 URL 因此可用。
- **文档：shim 的所在与迁移方式**（[#1663](https://github.com/Oaklight/llm-rosetta/pull/1663)）：放置规则、成熟度阶梯、晋升标准和来源语法已写明。
- **文档：契约路径与工具配对修复**（[#1659](https://github.com/Oaklight/llm-rosetta/pull/1659)）：API 参考命名 `llm_rosetta.contracts`，修复已记录。
- **文档：0.14 接口面**：README 和站点入口页以三级控制、IR 作为载荷模型和零依赖开篇。
- **文档：`pause` 是偏好，不是否决**（[#1437](https://github.com/Oaklight/llm-rosetta/issues/1437)）：`pause` 规则只对匹配的请求丢弃提供方。
- **更小的网关 wheel**：内置 changelog 截断到最后 N 个版本，`admin/css` 在括号平衡检查后压缩。

## v0.13.0 — 2026-09-08

### 新增

- **网关支持上下文压缩**（issue [#421](https://github.com/Oaklight/llm-rosetta/issues/421)）：新增 `POST /v1/responses/compact`。请求体与返回的不透明 `compaction` 项都没有中立表示——只有铸造它的上游才能读懂——因此该路由把它们原样转发（`x-rosetta-conversion: passthrough`）到 `open_responses` 上游；若解析出的目标说的是其他格式，则返回 `501`，而不是转发一个必被拒绝的请求体。响应中的计数会记入用量账本。
- **Google Interactions API 转换器** (Issue [#581](https://github.com/Oaklight/llm-rosetta/issues/581))：新增 `converters/google_interactions/` 模块，完整支持 Google Interactions API (`/v1beta/interactions`) 的双向格式转换。支持类型化步骤（user_input、model_output、thought、function_call、function_result）、`thinking_level` ↔ IR effort 映射、Interactions SSE 流式生命周期事件（`interaction.created/completed`、`step.start/delta/stop`）以及 MCP server 工具定义。连续的 assistant 角色步骤自动合并为单个 `AssistantMessage`。无需修改 IR 类型系统。
- **重命名 `google_genai` → `google_generate`** (PR [#641](https://github.com/Oaklight/llm-rosetta/pull/641))：generateContent 转换器的模块、类和 shim base 重命名，避免与同时覆盖两套 API 的 `google-genai` SDK 名称混淆。`GoogleGenAIConverter` 和 `from llm_rosetta.converters.google_genai` 保留为弃用别名。
- **Google Interactions gateway 路由** (PR [#647](https://github.com/Oaklight/llm-rosetta/pull/647))：注册 `POST /v1beta/interactions` 端点。`GoogleInteractionsConverter` 从顶层包导出。
- **"添加新转换器"检查清单** 写入 CLAUDE.md (PR [#647](https://github.com/Oaklight/llm-rosetta/pull/647))：11 项门控清单，覆盖模块、测试、导出、自动检测、shim、gateway 路由、文档、CI smoke test 和测试注册表更新。
- **重定位超长工具描述** (PR [#625](https://github.com/Oaklight/llm-rosetta/pull/625))：当自定义工具描述超过可配置阈值时，完整文本会被移至 late system message 以防止上游 400 错误。阈值可在 model、provider 和 shim 三个层级配置。
- **可配置 Nuitka 构建参数与优化** (PR [#639](https://github.com/Oaklight/llm-rosetta/pull/639), [#640](https://github.com/Oaklight/llm-rosetta/pull/640))：新增 `NUITKA_EXTRA_FLAGS` 变量用于二进制体积实验；将最优参数组合（LTO、去除 docstrings、nofollow 排除）设为默认值；从二进制构建中移除 pyinstrument。
- **跨格式往返测试** (PR [#649](https://github.com/Oaklight/llm-rosetta/pull/649))：20 个测试验证 Interactions ↔ OpenAI Chat / Anthropic / google_generate 的请求和响应保真度。
- **扩展 `tool_ops` 便利 API** (PR [#653](https://github.com/Oaklight/llm-rosetta/pull/653))：添加 `google_interactions` 提供方支持（此前是唯一缺失的转换器），并暴露完整的 `BaseToolOps` 生命周期——`choice_to_provider`/`choice_from_provider`、`call_to_provider`/`call_from_provider`、`result_to_provider`/`result_from_provider`、`config_to_provider`/`config_from_provider`。70 个测试覆盖全部 5 个提供方。
- **监控面板多选批量下载** (PR [#655](https://github.com/Oaklight/llm-rosetta/pull/655))：性能分析、内容捕获和错误记录表格新增复选框选择和批量操作栏。错误记录支持批量下载和批量删除，选择状态跨分页保持。
- **请求日志 ↔ 错误记录互相跳转** (PR [#655](https://github.com/Oaklight/llm-rosetta/pull/655))：4xx/5xx 请求日志条目显示跳转到错误记录的按钮；错误记录行显示跳转到请求日志的按钮。跳转时清除筛选条件、导航到正确页码并高亮目标行。"匹配日志"按钮和启动时自动回填，通过时间戳近似匹配（±0.1s）和模型别名解析链接未关联的记录。
- **API 密钥最后使用时间** (PR [#655](https://github.com/Oaklight/llm-rosetta/pull/655))：API 密钥表格新增 `last_used` 列，启动时自动迁移。认证 hook 中更新，5 分钟节流。启动时从请求日志回填，支持手动"刷新最后使用"按钮。
- **能力 badge SVG 图标** (PR [#655](https://github.com/Oaklight/llm-rosetta/pull/655))：模型表格能力 badge 改用 `cap-badge` 样式并配有内联 SVG 图标（text、vision、tools、reasoning）。模型表格列宽重新平衡（模型 19%、类型 15% 居中、能力 23%）。

### 修复

- **Google Interactions provider URL 注册表** (PR [#648](https://github.com/Oaklight/llm-rosetta/pull/648))：`google_generate` 和 `google_interactions` 的 URL 模板缺失，导致上游请求 404。
- **Google Interactions 工具调用状态** (PR [#649](https://github.com/Oaklight/llm-rosetta/pull/649))：Google generateContent 对工具调用返回 `STOP`——转换器现在检测 `function_call` 步骤并将状态覆盖为 `requires_action`。
- **Google Interactions 流式传输** (PR [#649](https://github.com/Oaklight/llm-rosetta/pull/649))：在 `SSE_FORMATTERS` 注册表中添加 `google_generate` 和 `google_interactions`；添加 IR→provider 流式处理器；当上游省略 `ContentBlockStartEvent` 时合成 `step.start`/`step.stop` 事件；将 `interaction.completed` 延迟到 `stream_end` 以包含 usage 数据。
- **Google Interactions 思考透传** (PR [#649](https://github.com/Oaklight/llm-rosetta/pull/649))：启用 `thinking_level` 时在 IR 中设置 `include_thoughts=True`，确保上游 Google API 返回思考内容。


- **安全：已删除/轮换的 API key 仍可通过鉴权** (PR [#652](https://github.com/Oaklight/llm-rosetta/pull/652))：auth hook 中有一个 `config_fallback` 字典（启动时从 `server.api_keys` 构建），在 admin 面板删除/轮换 key 时从未被清除。已撤销的 key 可以绕过 keystore 验证，通过此过期的 fallback 继续鉴权。现已完全移除 `config_fallback` 路径——SQLite keystore 是唯一的 API key 鉴权源。
- **安全：credential_visible 默认值和持久化** (PR [#654](https://github.com/Oaklight/llm-rosetta/pull/654))：默认值从 `true` 翻转为 `false`，未设置 admin 密码时强制关闭。PUT 端点和 GET 凭据查看端点增加 403 守卫。Admin UI 在无密码时禁用切换按钮。配置 API 响应中敏感字段（admin_password、api_keys）已做脱敏处理。
- **服务器时间标签** (PR [#655](https://github.com/Oaklight/llm-rosetta/pull/655))："系统时间"改为"服务器时间"以更准确反映含义。时区显示从缩写格式（CDT）改为 GMT±N 格式。

### 变更

- **API key 管理现仅支持 SQLite** (PR [#652](https://github.com/Oaklight/llm-rosetta/pull/652))：配置文件中的 `server.api_keys` 和 `server.api_key` 字段不再被解析或用于鉴权。所有 API key 管理现在完全通过 admin 面板 + SQLite keystore 进行。配置文件中已有的 key 会被静默忽略。`keystore.import_from_config()` 迁移路径已被移除。

### 内部

- **Vendor zerodep `jsonx` 模块** (PR [#652](https://github.com/Oaklight/llm-rosetta/pull/652))：用 vendored 的 `jsonx` 解析器替换 `gateway/config.py` 中手写的 `_strip_jsonc_comments` 正则。新增支持 `#` 注释、尾逗号，以及更好的错误行号定位。

## v0.12.0 — 2026-09-03

### 新增

- **Namespace 工具展开** (PR [#626](https://github.com/Oaklight/llm-rosetta/pull/626))：将 `type: "namespace"` 工具容器（Codex 使用）展开为独立的 IR 工具，附带命名空间元数据和跨命名空间去重。限定名称保持在 64 字符限制内。
- **`additional_tools` 输入项支持** (PR [#623](https://github.com/Oaklight/llm-rosetta/pull/623))：从 Codex Responses API 的 `additional_tools` 输入项中提取工具定义。Namespace 工具通过 #626 管线自动展开。
- **Custom tool 三态控制** (PR [#624](https://github.com/Oaklight/llm-rosetta/pull/624))：`supports_custom_tools` 现为 `None | bool` — `None` 遵从 shim 默认值，显式 `False` 即使 shim 声明支持也强制降级。Gateway 配置 `supports_custom_tools: false` 现在正确生效。
- **可配置 `data_dir`** (PR [#619](https://github.com/Oaklight/llm-rosetta/pull/619))：gateway 持久化存储位置可通过 `--data-dir` CLI 参数或配置文件中的 `server.data_dir` 指定。Keys DB 和请求日志 DB 默认存放于此目录。
- **Admin Logo 选择器** (PR [#630](https://github.com/Oaklight/llm-rosetta/pull/630))：紧凑图标按钮配合可搜索下拉菜单。优先显示常用 provider 图标，完整列表按需从 jsdelivr (`@lobehub/icons-static-svg`) 获取。支持自定义 URL 回退和键盘导航。
- **Admin 布局编辑器** (PR [#629](https://github.com/Oaklight/llm-rosetta/pull/629))：`design/ui/layout-editor.html` 下的拖拽开发工具，用于原型设计 provider 弹窗字段布局，支持预览模式和 HTML 导出。
- **Provider `models_path` 和 `logo` 配置字段** (PR [#617](https://github.com/Oaklight/llm-rosetta/pull/617))：在 gateway 配置和 admin UI 中支持 per-provider 模型列表端点路径覆盖和 logo URL。
- **推理能力强制检查**：当上游模型未声明推理能力时，阻止 `reasoning` tool choice。
- **Admin 图表重设计** (PR [#600](https://github.com/Oaklight/llm-rosetta/pull/600))：用阶梯图（吞吐量）+ 散点图（延迟）替换折线图，提供更准确的可视化。
- **Admin 无障碍改进** (PRs [#603](https://github.com/Oaklight/llm-rosetta/pull/603)、[#606](https://github.com/Oaklight/llm-rosetta/pull/606))：模型开关的键盘导航、焦点陷阱、ARIA 属性。

### 修复

- **Anthropic 流式工具调用绑定** (PR [#628](https://github.com/Oaklight/llm-rosetta/pull/628))：使用 `chunk["index"]` 解析 `input_json_delta` 的 tool call ID，而非最后注册的 key。修复交错并行工具调用产生错误 tool ID 的问题。
- **Admin hint 弹窗裁切** (PR [#631](https://github.com/Oaklight/llm-rosetta/pull/631))：从 CSS absolute 定位切换到 JS 驱动的 fixed 定位，智能检测上/下方向。弹窗不再被 modal 的 `overflow-y: auto` 裁切。
- **`tool_call_id` 清理**：在 provider 输出边界清理包含下游 provider 不接受字符的 ID。
- **`model_list_transform` 防御处理**：当 model 配置中缺少 `internal_id` 时的防御性处理。
- **Admin 错误转储按钮**点击无响应的问题。
- **Admin provider 列表视图**重新设计为紧凑单行布局。
- **日志导入**移至模块级别以避免重复导入。

### 变更

- **Admin provider 弹窗布局**重排：Logo + Provider Name 一行，API Key 全宽，Base URL + Models Listing Path 一行（69/31），Proxy URL + Timeout 一行（69/31）。移除 Models Path 和 Timeout 字段的提示文本。
- **Shim `ReasoningCapability` 重设计**：新增 `thinking_modes`、`effort_range` 和 `visibility_modes` 字段 (PR [#614](https://github.com/Oaklight/llm-rosetta/pull/614))。
- **Argo shim** 在模型显示名中使用 `argo:` 前缀，并在获取对话框中显示上游 provider。
- **Admin 响应式布局**统一 provider 卡片标记，新增响应式列表阶段 (PR [#612](https://github.com/Oaklight/llm-rosetta/pull/612))。

## v0.11.2 — 2026-08-30

### 新增

- **原生 `tool_search` 透传** (PR [#593](https://github.com/Oaklight/llm-rosetta/pull/593))：vendor `sparse_search`，在 shim schema 中新增 `tool_search_mode`，支持 Responses API 流式和非流式路径下的原生 `tool_search` 透传。
- **Provider 连接测试** (PR [#588](https://github.com/Oaklight/llm-rosetta/pull/588))：新增 `POST /admin/api/config/providers/<name>/test-connectivity` 端点，探测 provider 的 base URL 和各配置端点（models、embedding、rerank）的可达性。显示原始和规范化后的 URL 以帮助诊断双重前缀问题。Admin UI 的 provider 卡片新增"测试"按钮。
- **`.well-known/change-password` 重定向** (PR [#579](https://github.com/Oaklight/llm-rosetta/pull/579))：`GET /.well-known/change-password` 返回 302 重定向到 `/admin#change-password`，自动打开设置面板。启用浏览器和密码管理器集成（遵循 [web 标准](https://web.dev/articles/change-password-url)）。

### 修复

- **重复 chat finish 事件** (PR [#592](https://github.com/Oaklight/llm-rosetta/pull/592))：当上游在同一 choice index 上重复发送 `finish_reason` 时（如 OpenAI 开启 `stream_options.include_usage`）进行去重。在 `StreamContext` 中新增 per-choice finish 追踪。修复 [#589](https://github.com/Oaklight/llm-rosetta/issues/589)。
- **Embedding 路由 `upstream_model` 映射** (PR [#586](https://github.com/Oaklight/llm-rosetta/pull/586))：embedding 专用路由现在从 `model_upstream_names` 应用 `upstream_model` 名称映射，与 chat 回退路由行为一致。此前模型别名（如 `argo:text-embedding-3-small` → `v3small`）被忽略，导致上游 404。
- **Embedding/Rerank URL 双重版本前缀** (PR [#588](https://github.com/Oaklight/llm-rosetta/pull/588))：`ProviderInfo` 现在自动检测 `base_url` 尾部的版本段（如 `/v1`）是否会与 `url_template` 路径开头重复，并自动去除。修复了 `base_url: "https://api.openai.com/v1"` + `embedding_path: "/v1/embeddings"` 产生 `/v1/v1/embeddings` 的问题。
- **Logo 图标居中** (commit [f4c89e3](https://github.com/Oaklight/llm-rosetta/commit/f4c89e3))：修正 icon SVG 中石碑轮廓的居中，改用透明背景并通过 `prefers-color-scheme` media query 自动适配亮暗主题。
- **流式响应 profiler 延迟停止** (PR [#633](https://github.com/Oaklight/llm-rosetta/pull/633))：pyinstrument profiler 现在在整个流式生命周期内运行，而不是在 handler 返回 `StreamingResponse` 时提前停止。
- **启动时自动重建指标计数器** (PR [#643](https://github.com/Oaklight/llm-rosetta/pull/643))：检测非正常关机后的计数器偏差，从请求日志自动重建。
- **OpenAI Responses 输入项 `status` 字段** (PR [#650](https://github.com/Oaklight/llm-rosetta/pull/650))：为所有输入项类型添加 `"status": "completed"`。修复火山引擎（豆包模型）400 `MissingParameter` 错误。

### 变更

- **统一端点 URL 构造** (PR [#588](https://github.com/Oaklight/llm-rosetta/pull/588))：embedding 和 rerank handler 现在使用 `ProviderInfo.upstream_url()`（基于模板）而非临时 f-string 拼接，与 chat 路径架构一致。
- **Vendor 更新** (PR [#594](https://github.com/Oaklight/llm-rosetta/pull/594))：httpclient 0.4.5→0.4.6，sse 0.3.2→0.3.3。

## v0.11.1 — 2026-08-29

### 修复

- **OpenAI Responses reasoning 加密状态** (PR [#576](https://github.com/Oaklight/llm-rosetta/pull/576))：强制同格式 Responses→Responses 流式转换现在保留 `response.output_item.done` 中的 `encrypted_content` 和源 reasoning item ID。此前 IR round-trip 会丢失两者，导致需要回放完成态 reasoning 的客户端（如 `store: false` / ZDR 流程）无法正常工作。修复 [#575](https://github.com/Oaklight/llm-rosetta/issues/575)。
- **Google GenAI reasoning 配置 round-trip** (PRs [#582](https://github.com/Oaklight/llm-rosetta/pull/582), [#583](https://github.com/Oaklight/llm-rosetta/pull/583), [#584](https://github.com/Oaklight/llm-rosetta/pull/584))：从 REST `generationConfig` 中解析入站 `thinkingConfig`，将 reasoning effort 映射到 `thinkingLevel`，在所有转换器间转发 `summary`/`include_thoughts`。
- **Responses API reasoning summary 转发** (PR [#582](https://github.com/Oaklight/llm-rosetta/pull/582))：在出站 Responses API 请求中转发 `reasoning.summary`。

### 变更

- **Gateway `create_app` 可组合化** (PR [#578](https://github.com/Oaklight/llm-rosetta/pull/578))：通过 `GatewayExtensions` 重构 `create_app` 以支持扩展。
- **IR `ReasoningDeltaEvent`** 新增 `encrypted_content` 和 `provider_metadata` 字段声明，与 `ToolCallStartEvent` 保持一致。

## v0.11.0 — 2026-08-28


### 变更

- **Admin UI 配色系统重设计** (PRs [#564](https://github.com/Oaklight/llm-rosetta/pull/564), [#566](https://github.com/Oaklight/llm-rosetta/pull/566), [#571](https://github.com/Oaklight/llm-rosetta/pull/571))：将单一的明/暗主题替换为双配色方案系统 — **Minimal**（Vercel 风格纯黑白）和 **Emerald**（Neon 风格绿色主题），各有明暗两种模式（共 4 种组合）。架构从 JS 驱动的 `THEMES` 对象迁移到 CSS 复合选择器（`[data-scheme][data-mode]`）。设置面板现有独立的配色方案和模式选择器。
- **Admin UI 字体与一致性** (PR [#570](https://github.com/Oaklight/llm-rosetta/pull/570))：将字号从 10 级收敛到 7 级。提取 `.btn-disabled` 类替代内联禁用样式。统一海拔模型——移除设置区域的阴影，统一为 border-hover 模式。标准化表单输入字体（代码输入用等宽字体，下拉选择用无衬线字体）。
- **Admin UI 响应式布局** (PR [#565](https://github.com/Oaklight/llm-rosetta/pull/565))：移动端标签栏溢出滚动、表格滚动包裹、内容区最大宽度 1400px、Provider 卡片网格 280px 最小宽度支持 4 列、移动端设置面板内边距缩小。
- **Admin UI CSS 变量架构** (PR [#571](https://github.com/Oaklight/llm-rosetta/pull/571))：将配色方案的结构差异（表头排版、徽章圆角、图表柱形颜色）从 CSS 选择器覆盖迁移到自定义属性。新增配色方案现在只需在 `base.css` 中添加一个变量块。

### 修复

- **Admin UI CSS bug** (PR [#564](https://github.com/Oaklight/llm-rosetta/pull/564))：修复未定义的 `var(--hover)`、合并重复的 `.btn-danger` 定义、为暗色主题添加 `--purple`、将所有硬编码颜色替换为 CSS 变量和 `color-mix()`。
- **错误转储覆盖率** (PRs [#572](https://github.com/Oaklight/llm-rosetta/pull/572), [#573](https://github.com/Oaklight/llm-rosetta/pull/573))：为 4 个之前未覆盖的失败路径添加 `dump_error()` — 请求阶段转换错误（400）、非流式连接错误（502）、响应阶段转换错误（502）和流式中间错误块。提取 `DumpContext` 数据类简化参数传递。
- **Emoji 空状态图标** 替换为 SVG 线条图标（柱状图、相机、文件夹），匹配极简设计语言。
- **Rosetta Stone SVG favicon** — 将 emoji favicon（🔀）替换为项目的罗塞塔石碑轮廓，同时作为 `<link rel="icon">` 和服务端 `/favicon.ico` 提供。
- **Admin UI 配置路径简化** (PR [#565](https://github.com/Oaklight/llm-rosetta/pull/565)) — 仅显示文件名，完整路径在 tooltip 中。系统时钟现在显示时区缩写。
- **Admin UI Toast 居中** (PR [#565](https://github.com/Oaklight/llm-rosetta/pull/565)) — Toast 通知现在水平居中，不再固定在右下角。
- **OpenAI Responses reasoning 输入生命周期** (PR [#569](https://github.com/Oaklight/llm-rosetta/pull/569))：修复 output-only 字段（`status: "completed"`、合成 `rs_` ID）泄漏到 Responses 请求输入项的问题。来自 Chat/Anthropic/Google 的无来源证明的 reasoning 现在被省略而非分配虚假身份。有真实 Responses 来源的 reasoning 保留原始 ID 和 summary，但移除 output-only 的 status。修复 [#568](https://github.com/Oaklight/llm-rosetta/issues/568)。
- **Admin UI "Allowed Shims" 隐藏** (PR [#574](https://github.com/Oaklight/llm-rosetta/pull/574))：从 API 密钥页面移除了令人困惑的 "Allowed Shims" 列和弹窗输入框——"shim" 是内部概念。后端存储不变（默认 `["*"]`）。

### 新增

- **Admin UI 无障碍性** (PR [#565](https://github.com/Oaklight/llm-rosetta/pull/565))：ARIA 角色（`tablist`/`tab`/`tabpanel`、`radiogroup`/`radio`、`dialog`）、标签和分段控件的方向键导航、弹窗焦点陷阱。
- **Rosetta Stone 头部标志** — 管理面板头部的 SVG 石碑轮廓图标。
- **GitHub 仓库图标** — `design/logo/out/rosetta-icon-github.svg`，用于 GitHub 仓库设置。
- **Admin UI 国际化** — 新增配色方案/模式选择器的中英文标签。
- **设计演示** — `design/ui` 分支上的主题对比演示（Minimal、Emerald、Vercel、Neon、Metallic 风格）。

## v0.10.0 — 2026-08-26

### 新增

- **Nuitka 独立二进制文件** (PR [#555](https://github.com/Oaklight/llm-rosetta/pull/555)): 6 个平台的预编译单文件可执行程序 — linux-x86_64 (glibc + musl)、linux-arm64 (glibc + musl)、macOS arm64、Windows x86_64。无需 Python 运行时。包含 pyinstrument 性能分析支持。
- **基于二进制的 Docker 镜像** (PR [#555](https://github.com/Oaklight/llm-rosetta/pull/555)): 三种镜像变体 — `alpine`（musl 二进制，~21 MB，默认）、`glibc`（busybox:glibc，~25 MB）、`python`（pip 安装，~80 MB）。Alpine 变体同时标记为 `:latest` 和 `:<version>`。
- **Makefile 构建目标** (PR [#555](https://github.com/Oaklight/llm-rosetta/pull/555)): `build-binary`、`build-binary-musl`、`build-docker-alpine`、`build-docker-glibc`、`build-docker-python`，用于本地和 CI 构建。

### 变更

- **Docker 权限模型** (PR [#555](https://github.com/Oaklight/llm-rosetta/pull/555)): 移除 su-exec/PUID/PGID，改用 Docker 原生的 `USER appuser` + `--user` 参数。使用 `docker run --user $(id -u):$(id -g)` 进行自定义 UID 映射。
- **Docker 默认镜像** — `:latest` 现在指向 Alpine 二进制镜像（~21 MB），而非 Python 镜像（~80 MB）。Python 镜像仍可通过 `:<version>-python` 获取。

## v0.9.0 — 2026-08-21

### 新增

- **Rerank IR 类型与转换器族** (PR [#506](https://github.com/Oaklight/llm-rosetta/pull/506))：5 个 TypedDict IR 类型和 3 个转换器（Jina、Cohere、Voyage），覆盖所有主流 rerank API 格式族。
- **Embedding IR 类型与转换器族** (PR [#510](https://github.com/Oaklight/llm-rosetta/pull/510))：6 个 IR 类型和 4 个转换器（OpenAI、Jina、Voyage、Cohere），支持跨 provider 的 embedding 格式转换。
- **网关 Rerank 代理** (PRs [#511](https://github.com/Oaklight/llm-rosetta/pull/511), [#512](https://github.com/Oaklight/llm-rosetta/pull/512))：`/v1/rerank` 和 `/v2/rerank` 端点，通过 IR 进行跨格式转换。配置驱动路由：`rerank_providers`、`rerank_models`、`default_rerank_format`。`/v2/rerank` 自动检测 Cohere 格式。
- **网关 Embedding IR 转换模式** (PR [#517](https://github.com/Oaklight/llm-rosetta/pull/517))：将 `/v1/embeddings` 从直接透传升级为 IR 转换模式（OpenAI↔Cohere↔Jina↔Voyage）。向后兼容——没有配置 `embedding_providers` 的配置仍使用透传模式。
- **`UpstreamTimeoutError`** (PR [#513](https://github.com/Oaklight/llm-rosetta/pull/513))：区分上游超时（504）和连接错误（502）。Rerank 和 embedding 处理器在超时时返回正确的 504。
- **`x-rosetta-conversion: passthrough` 头部** — 当响应转换失败时返回，让客户端可以检测到回退了原始上游格式。
- **Rerank API 格式文档** — 双语（中/英）文档，覆盖 Jina、Cohere、Siliconflow、Voyage rerank API 格式，含 provider 族谱和 IR 映射表。
- **Embedding API 格式文档** — 双语（中/英）文档，覆盖 OpenAI、Cohere、Jina、Voyage embedding API 格式。
- **ConversionPipeline 透传模式** (PR [#520](https://github.com/Oaklight/llm-rosetta/pull/520))：`force_conversion` 参数（默认 `True`）。当 `False` 且 source == target 时，跳过 IR round-trip——修复同格式代理时的信息丢失（如 Claude Code → 网关 → Anthropic 上游）。
- **转换器实例缓存** (PR [#520](https://github.com/Oaklight/llm-rosetta/pull/520))：`get_converter_for_provider()` 在模块级 dict 中缓存实例，消除每请求的转换器分配。
- **保真度检查器** (`fidelity.py`, PR [#520](https://github.com/Oaklight/llm-rosetta/pull/520))：对比原始 body 和 round-trip 后的 body，检测 IR 转换信息损失。两种模式：`"critical"`（按格式检查关键字段，~0.01ms）和 `"full"`（递归叶级 diff）。通过 `fidelity_mode` 参数接入 pipeline 透传路径，实现后台监控。
- **`StreamProcessorProtocol`** (PR [#520](https://github.com/Oaklight/llm-rosetta/pull/520))：`StreamProcessor` 和 `PassthroughStreamProcessor` 的共享 `Protocol`，含终端事件检测。
- **Rerank 源格式自动检测** (PR [#522](https://github.com/Oaklight/llm-rosetta/pull/522)) — 从请求体中的 `top_k` 检测 Voyage 格式；`/v2/rerank` 路径推断 Cohere 格式。
- **Embedding 源格式自动检测** (PR [#521](https://github.com/Oaklight/llm-rosetta/pull/521)) — 从请求体字段自动检测 embedding 源格式（`input_type` → Cohere/Jina/Voyage；`encoding_format` 候选值消歧）。
- **Admin `disabled_tabs` 参数** (PR [#505](https://github.com/Oaklight/llm-rosetta/pull/505))：`setup_admin(disabled_tabs=["metrics"])` 在初始化时隐藏 admin UI 标签页。
- **Shim `multimodal_tool_result` 能力声明** (PRs [#523](https://github.com/Oaklight/llm-rosetta/pull/523), [#524](https://github.com/Oaklight/llm-rosetta/pull/524))：`ProviderShim` 现在可以在 YAML 中声明 `multimodal_tool_result: true/false` 以覆盖转换器的类级别默认值。该标志通过 `ConversionContext.options` 在 `convert()` 和 `ConversionPipeline` 中传递。Chat 转换器将其透传至 `_convert_tool_result_with_packing`，使多模态内容在 provider 原生支持时得以保留。
- **流式拒绝事件** (PR [#528](https://github.com/Oaklight/llm-rosetta/pull/528))：OpenAI Responses 转换器支持 `response.refusal.delta` / `response.refusal.done` SSE 事件。新增 `RefusalDeltaEvent` IR 流事件类型，支持完整的 p→ir→p 往返转换。完成 issue [#431](https://github.com/Oaklight/llm-rosetta/issues/431)。

### 修复

- **Google GenAI 多模态工具结果处理** (PR [#525](https://github.com/Oaklight/llm-rosetta/pull/525))：工具结果中的结构化内容块（`list[ContentPart]`）现在原样保留，不再通过 `json.dumps`/`str()` 扁平化。dict 内容使用 `json.dumps`（而非 `str()` 产生无效的 Python repr）。`_is_content_block_list` 守卫区分类型化内容块和普通数据列表。
- **Chat 转换器多模态内容丢失** (PR [#524](https://github.com/Oaklight/llm-rosetta/pull/524))：`_do_request_to_provider` 未将 `supports_multimodal_tool_result` 传递给 `ir_messages_to_p`，导致 shim 覆盖在实际请求路径中无效。此外，`_convert_tool_result_with_packing` 在标志为 True 时仍然从工具消息中剥离图片——图片被打包但未重新注入，导致内容静默丢失。
- **测试顺序不稳定** (PR [#523](https://github.com/Oaklight/llm-rosetta/pull/523))：`test_shims.py` fixture 现在保存/恢复全局 shim 注册表而非清空，防止跨模块测试失败。

### 变更

- **统一 `convert()` 和 `ConversionPipeline`** (PR [#520](https://github.com/Oaklight/llm-rosetta/pull/520))：两者现在都支持双 shim（source + target）变换和响应转换。`ConversionPipeline` 内部委托给 `convert()`，消除代码分歧。
- **统一出站传输层** (PR [#516](https://github.com/Oaklight/llm-rosetta/pull/516))：将 `send_request` 和 `send_passthrough` 合并为单一 `send(provider_info, url, body)` 方法。URL 构建和流式标志注入从传输层移至代理层。净减 68 行。
- **文档结构重组** — 拆分为三个顶级标签页：IR 类型系统、库、网关。API 参考合并到各标签页内。移除独立的 API 参考标签页。

## v0.8.2 — 2026-08-09

### 新增

- **Per-provider/model 超时覆盖** (PR [#502](https://github.com/Oaklight/llm-rosetta/pull/502))：支持按服务方和模型粒度配置上游超时，取代全局统一值。优先级：`model.timeout > provider.timeout > server.upstream_timeout`。Admin UI 在服务方和模型弹窗中增加超时输入框。
- **Prompt cache 保持** (PR [#499](https://github.com/Oaklight/llm-rosetta/pull/499))：将 `hoist_late_system_messages` IR 变换接入全部 15 个 provider shim。对话中间的 system/developer 消息被改写为 user 角色 `[System: ...]` 信封，保持 prompt cache 前缀稳定。
- **Per-provider hoist 开关** (PR [#499](https://github.com/Oaklight/llm-rosetta/pull/499))：gateway 配置中的 `hoist_system_messages` 布尔值，可通过 admin UI 复选框按 provider 覆盖，带 (i) 提示弹窗。
- **SQLite API 密钥存储** (PR [#496](https://github.com/Oaklight/llm-rosetta/pull/496))：将 API 密钥存储从明文配置迁移至 SQLite，使用哈希验证。

### 变更

- **降低圈复杂度** — 重构 base converter helpers、Google GenAI converter、OpenAI Responses converter、gateway config 和 SOCKS5 test handler，降低圈复杂度。
- **complexipy v6 pre-commit hook** — 启用 complexipy v6 pre-commit hook；升级至 v6.2.0，阈值提升至 30。
- **配置覆盖解析统一** (PR [#501](https://github.com/Oaklight/llm-rosetta/pull/501))：将 per-provider 开关解析统一为 Pattern C —— `config.resolve()` 使用 shim 默认值作为 fallback，下游类型从 `bool | None` 简化为 `bool`。

### 修复

- **提示弹窗悬停** (PR [#499](https://github.com/Oaklight/llm-rosetta/pull/499))：admin UI 的提示弹窗现在可以悬停选中文字（CSS `::before` 桥接图标与弹窗的间隙）。
- **Abort-path 测试替身** (PR [#497](https://github.com/Oaklight/llm-rosetta/pull/497))：用真实 `StreamContext` 替换 `_FakeContext`/`_FakeProcessor`，消除接口漂移风险。

### 移除

- **向后兼容别名** (PR [#492](https://github.com/Oaklight/llm-rosetta/pull/492))：移除 openai_responses 和 google_genai converter 中的 `to_provider()` 兼容别名。
- **废弃兼容 shims** — 移除 base converter 和各 converter 中的废弃向后兼容 shims 和别名。
- **过期文档** — 移除过期的 base converter README 文件。
- **多余文件** — 移除项目根目录中的多余 `validate.py` 文件。

## v0.8.1 — 2026-08-07

### Bug 修复

- **Custom tool grammar 格式** (PR [#489](https://github.com/Oaklight/llm-rosetta/pull/489))：修复 grammar 约束的 custom tools（如 Codex `apply_patch`）在 Chat Completions 上游失败的问题。Responses API 使用扁平 `format` 格式（`{type, syntax, definition}`），Chat Completions 要求嵌套在 `format.grammar` 下。在 Chat 边界添加了双向幂等的格式转换。
- **流式 null union 成员** (PR [#489](https://github.com/Oaklight/llm-rosetta/pull/489))：修复流式 custom tool call delta 导致 `AttributeError` 崩溃的问题。Provider 在每个 delta 中序列化 union 的所有成员，非活跃成员设为 `null`；`dict.get("type", "function")` 在 key 存在但值为 null 时返回 `None`。现在从有数据的 payload 推断类型，回退到 context 中注册的类型。

### 改进

- **Tool call order 公开 API** (PR [#490](https://github.com/Oaklight/llm-rosetta/pull/490))：4 个 converter 中对 `_tool_call_order` 的私有访问全部替换为 `StreamContext` 上的公开方法：`tool_call_ids`、`tool_call_count`、`resolve_tool_call_id_by_index()`、`get_tool_call_index()`。
- **O(1) tool call index 查找** — `get_tool_call_index()` 使用反向 dict 替代线性 `list.index()` 扫描。

## v0.8.0 — 2026-08-06

### Spec 合规性

对所有四个转换器进行系统性检查，确保输出符合官方 API 规范。由 [llm-comply](https://github.com/Oaklight/llm-comply) 合规性测试驱动。

- **Anthropic usage 字段** — 发送所有 spec 要求的 usage 字段（`input_tokens`、`output_tokens`、`cache_creation_input_tokens`、`cache_read_input_tokens`）。响应中始终发送 `stop_sequence` 和 `stop_details`。
- **Anthropic caller、citations、container** — 在 Anthropic 响应输出中添加 `caller`、`citations`、`container` 字段。
- **Anthropic 流式 `message_start.input_tokens`** ([#424](https://github.com/Oaklight/llm-rosetta/issues/424)，PR [#425](https://github.com/Oaklight/llm-rosetta/pull/425))：修复 `message_start` 始终报告 `input_tokens=0`，通过交换 `UsageEvent`/`StreamStartEvent` 的发送顺序。
- **OpenAI Chat `logprobs`** — 响应 choices 中始终发送 `logprobs`（spec 要求的 nullable 字段）。
- **OpenAI Chat `finish_reason`** — 所有流式 chunk 中包含 `finish_reason: null`；将 IR refusal reason 显式映射为 `stop`。
- **OpenAI Chat `annotations`** — 将 annotations 嵌套在 `url_citation` 下并始终发送该字段。
- **OpenAI Responses `response.in_progress`** — 按 spec 发送 `response.in_progress` 流式事件。
- **Google `responseId` / `modelVersion`** — 在流式 chunk 中包含 `responseId` 和 `modelVersion`。
- **Google `ModalityTokenCount`** — 过滤非标准 modality 值；在 Google 和 IR 格式之间规范化 schema type 大小写。
- **Google 流式 usage** — 在跨格式流式中于 `stream_end` 时刷新待处理的 usage；提取 `_build_stream_usage_metadata` 辅助函数。

### 跨格式 Refusal 处理

- **完整 refusal 支持** ([#429](https://github.com/Oaklight/llm-rosetta/issues/429))：所有 4 个转换器双向处理 refusal：
    - OpenAI Chat ([#430](https://github.com/Oaklight/llm-rosetta/issues/430))：`refusal` 字段始终存在（nullable），流式 `delta.refusal` 累积。
    - Anthropic ([#432](https://github.com/Oaklight/llm-rosetta/issues/432))：结构化 `stop_reason: "refusal"` + `stop_details`（category/explanation），包括流式。
    - Open Responses ([#431](https://github.com/Oaklight/llm-rosetta/issues/431))：`RefusalContent` 类型解析和生成。
    - Google ([#433](https://github.com/Oaklight/llm-rosetta/issues/433))：`promptFeedback.blockReason` 处理，补全缺失的 `finishReason` 值（`BLOCKLIST`、`PROHIBITED_CONTENT`、`SPII`、`IMAGE_SAFETY`），通过 `_provider_metadata` 标记实现 refusal round-trip。
- **IR RefusalPart** ([#427](https://github.com/Oaklight/llm-rosetta/pull/427))：`RefusalPart` 加入 `AssistantContentPart` union——refusal 响应不再因 IR 验证失败而返回 502。

### 响应标识与元数据

- **Shim 驱动的 response ID 前缀** ([#410](https://github.com/Oaklight/llm-rosetta/issues/410)，PR [#420](https://github.com/Oaklight/llm-rosetta/pull/420))：`ProviderShim` 在 `provider.yaml` 中声明 `response_id_prefix`。Converter 在输入时 strip 源前缀，输出时添加目标前缀。OpenAI (`chatcmpl-`)、Anthropic (`msg_`)、OpenAI Responses (`resp_`) 前缀已声明。
- **`completed_at` 时间戳** ([#410](https://github.com/Oaklight/llm-rosetta/issues/410))：Responses converter 在 completed 状态时设置 `completed_at` 为 Unix 时间戳（之前始终为 `null`）。
- **函数调用项 ID 保留** — 在所有转换路径中保留 `function_call` 项 ID。
- **HTTP 边界 strip `_provider_metadata`** ([#422](https://github.com/Oaklight/llm-rosetta/issues/422)，PR [#423](https://github.com/Oaklight/llm-rosetta/pull/423))：内部 `_provider_metadata` 字段不再泄漏到出站 HTTP 请求或下游响应中。

### Responses API 流式

- **统一 `output_index`** ([#418](https://github.com/Oaklight/llm-rosetta/issues/418)，PR [#419](https://github.com/Oaklight/llm-rosetta/pull/419))：用 `OpenAIResponsesStreamContext` 上的单一递增计数器替代分散计算。所有输出项类型统一通过 `next_output_index()` 分配索引。
- **Reasoning 输出项** ([#407](https://github.com/Oaklight/llm-rosetta/issues/407)、[#408](https://github.com/Oaklight/llm-rosetta/issues/408)，PR [#419](https://github.com/Oaklight/llm-rosetta/pull/419))：非流式 reasoning 项始终包含 `id` 和 `status` 字段。流式 reasoning 具备完整生命周期事件。使用 SHA-256 哈希确定性生成 reasoning ID。
- **Reasoning 项顺序** ([#437](https://github.com/Oaklight/llm-rosetta/issues/437)，PR [#438](https://github.com/Oaklight/llm-rosetta/pull/438))：修复 `response_to_provider` 输出顺序——reasoning 项现在正确排在 message 项之前。
- **消息阶段（phase）保留** ([#440](https://github.com/Oaklight/llm-rosetta/issues/440)，PR [#441](https://github.com/Oaklight/llm-rosetta/pull/441))：Responses API 的 `phase` 字段（`commentary`/`final_answer`）在所有转换路径和流式中保留。Pipeline 在流式 context 之间桥接 phase。
- **SSE `[DONE]` 终止符** ([#409](https://github.com/Oaklight/llm-rosetta/issues/409))：Gateway 在 `response.completed` 后发送 `[DONE]` 作为最终 SSE 事件。

### IR 与架构

- **Provider 透传事件** — 新增非流式和流式 provider 透传 IR 类型，允许转换器转发 provider 特定数据而不丢失。
- **空 reasoning 内容** — OpenAI Chat 转换器保留空 reasoning 内容而非丢弃。
- **多模态 tool result 载荷重复** ([#480](https://github.com/Oaklight/llm-rosetta/issues/480)、PR [#482](https://github.com/Oaklight/llm-rosetta/pull/482))：目标格式为 OpenAI Chat 时，tool result 中的图片会被发送两次 —— 一次是合成 user 消息中的真实图片块，一次是 `role: "tool"` 消息体中经 `json.dumps()` 序列化的无效 base64 文本 —— 使载荷恰好翻倍，触发上游请求大小限制。现已打包的块会从 tool 消息中剥离；打包失败的块予以保留。

### 网关

- **CORS 预检 auth 绕过** (PR [#404](https://github.com/Oaklight/llm-rosetta/pull/404)、[#405](https://github.com/Oaklight/llm-rosetta/pull/405))：对 CORS 预检请求跳过认证；加强为要求同时具备 `Origin` + `Access-Control-Request-Method` 头部。
- **auth 错误响应 CORS 头部** — auth 错误响应中添加 CORS 头部。
- **Bearer token 降级** — 对所有认证策略接受 `Bearer` token 作为降级方式。
- **Embedding 请求 ID** — 对齐 embedding 请求 ID 与上游格式。
- **上游流式中断时发送终止事件** ([#481](https://github.com/Oaklight/llm-rosetta/issues/481)、PR [#483](https://github.com/Oaklight/llm-rosetta/pull/483))：上游连接在流式传输中途断开时，网关会直接关闭 SSE 连接而不发送任何终止事件 —— 等待终止事件的客户端只能得到一句 `stream closed before response.completed`，无从得知原因。现在网关会发送符合目标格式的终止事件并携带上游原因（Responses 为 `response.failed` + `[DONE]`，Chat 为 error chunk + `[DONE]`，Anthropic 为 `event: error`，Google 为 error 对象）。流已正常结束或客户端已断开时跳过。新增 `StreamProcessor.source_context`，以及 `StreamContext.next_sequence_number` 和 `StreamContext.outbound_response_id`。
- **结构化 JSON 日志** (PR [#468](https://github.com/Oaklight/llm-rosetta/pull/468))：可配置 `debug.log_format`（`json`/`text`/`auto`）。JSON 模式每行输出一个 JSON 对象，UTC ISO 8601 时间戳，结构化 extras 通过 allowlist 提升为顶层键。`auto` 非 TTY 时为 `json`，交互式为 `text`。支持管理 API 热加载。
- **流内上游错误 surface** (PR [#454](https://github.com/Oaklight/llm-rosetta/pull/454))：上游在 200 SSE 流内报告请求错误时（如 Argo 对超限 tools 发送 `event: error`），之前错误块会被静默吞掉，客户端收到成功但空的响应。现在检测裸 error envelope，发送格式匹配的错误事件，并正常终止流。
- **管理面板 custom tools 开关** (PR [#467](https://github.com/Oaklight/llm-rosetta/pull/467))：在管理面板 provider 设置中暴露 `supports_custom_tools` 复选框，含 (i) 提示 tooltip。
- **可配置超时** (PR [#463](https://github.com/Oaklight/llm-rosetta/pull/463))：`server.upstream_timeout` 和 `server.read_timeout` 配置项（均默认 300 秒）。
- **根路径重定向** (PR [#461](https://github.com/Oaklight/llm-rosetta/pull/461))：`server.root_redirect` 配置项，将 `GET /` 重定向到管理面板。
- **匿名访问选项** — `server.open_on_no_keys` 在未配置 API key 时允许匿名访问。
- **管理面板 modal 优化** — CSS 修复、展平提示 tooltip、i18n 对齐。


### Shim 与转换

- **自动注入 Anthropic 缓存断点** ([#464](https://github.com/Oaklight/llm-rosetta/issues/464)、[#465](https://github.com/Oaklight/llm-rosetta/issues/465)，PR [#469](https://github.com/Oaklight/llm-rosetta/pull/469))：跨格式请求（OpenAI/Gemini → Anthropic）缺少缓存语义时，自动通过 `auto_cache_breakpoints` IR 转换注入最多 4 个 `cache_hint` 断点。断点位置：最后一个 tool 定义、system 指令尾部、最后两条 user 消息。挂载在 `argo--anthropic` 和 `openrouter--anthropic` shim 上。两种模式：`none_only`（默认，已有 hint 时跳过）和 `fill_gaps`（按段独立填充）。
- **非支持 Chat 上游的 custom tool 降级** ([#460](https://github.com/Oaklight/llm-rosetta/issues/460)，PR [#486](https://github.com/Oaklight/llm-rosetta/pull/486))：`ProviderShim` 新增 `supports_custom_tools` 标志（默认 `False`）。目标 Chat 上游不支持 `{type: "custom"}` tool 定义时，请求时降级为 `{type: "function"}`，响应时恢复原始类型。仅 OpenAI shim 设为 `true`。

### 转换器

- **OpenAI Chat 原生 custom tool 支持** — `openai_chat` 转换器原生处理 `custom` tool 类型，`ConversionContext` 新增 `set_tool_call_type()` 公开 API。
- **`custom_tool_call_output` 项类型** — OpenAI Responses 转换器支持 `custom_tool_call_output` 输入项。
- **BaseConverter 模板方法重构** — `BaseConverter` 转换为模板方法模式，通过 `__init_subclass__` 强制 `_PASSTHROUGH_RESTORE_KEY`。

### CI 与文档

- **按需合规性测试** — 添加 [llm-comply](https://github.com/Oaklight/llm-comply) GitHub Actions 工作流，对网关进行 schema/spec 级合规性测试。
- **README 添加合规性测试章节** — 链接到 llm-comply、托管服务和 CI 工作流。

## v0.7.3 — 2026-07-25

### 新增

- **模型启用/禁用开关** ([#382](https://github.com/Oaklight/llm-rosetta/pull/382))：管理面板中为每个模型添加了 ON/OFF 药丸开关。禁用的模型不参与路由（`_parse_models` 跳过 `enabled: false`）。后端路由：`toggle_model`、`bulk_update_models`（批量启用/禁用/删除）。
- **Embedding 测试菜单** ([#382](https://github.com/Oaklight/llm-rosetta/pull/382))：Embedding 模型现在显示专属测试选项——Embedding、批量（文本数组）、套娃 Matryoshka（用户指定维度）、多模态（图片）。Matryoshka 使用自定义 modal 替代原生 `prompt()` 弹窗。
- **URL 模板管理面板 UI**：可在 provider 和 model 卡片中直接配置自定义上游 URL 模板。

### 变更

- **模型 modal 三 tab 布局** ([#389](https://github.com/Oaklight/llm-rosetta/pull/389))：重新设计模型编辑/添加弹窗为三 tab 布局——基本（名称+Provider 并排、分段 LLM/Embedding 控件、药丸样式能力标签）、路由（URL 模板 + 流式展开链接）、转换（展平系统消息 + 推理配置）。替换了原来的长滚动单面板表单。
- **模型表格 UI 重构** ([#382](https://github.com/Oaklight/llm-rosetta/pull/382))：新增 checkbox 列支持多选，顶部显示批量操作栏（启用/禁用/删除）。Clone 和 Delete 收入 ⋯ 下拉菜单。Test 按钮在 LLM 和 embedding 模型间统一宽度。
- **原子化配置写入** ([#387](https://github.com/Oaklight/llm-rosetta/pull/387))：`write_config` 改用 `tempfile.mkstemp` + `fsync` + `os.replace` 实现崩溃安全的跨平台原子写入。移除所有平台特定锁代码（`fcntl`/`msvcrt`）。读者永远不会看到写了一半的文件。
- **跨进程配置串行化** ([#387](https://github.com/Oaklight/llm-rosetta/pull/387))：新增 `config_lock(path)` 上下文管理器，使用 `.lock` sidecar 文件配合 `fcntl.flock`（Unix）/ `msvcrt.locking`（Windows）实现跨进程互斥。保护多个 gateway 实例共享同一配置文件的场景。14 个 admin route handler 全部包裹以串行化 read-modify-write 周期。

### 修复

- **Windows 兼容性** ([#381](https://github.com/Oaklight/llm-rosetta/pull/381))：Gateway 不再在顶层导入仅 Unix 可用的 `fcntl` 模块。
- **保留上游 User-Agent 头** ([#385](https://github.com/Oaklight/llm-rosetta/pull/385))：Gateway 现在将客户端的 `User-Agent` 头传递给上游 provider，而非丢弃。
- 修复 usage token details 中 null 值在 IR 校验前未过滤的问题。
- 修复 `test_auth` 与 `open_on_no_keys` 行为不一致的问题 ([#388](https://github.com/Oaklight/llm-rosetta/pull/388))。

### 安全

- **无 API key 时拒绝请求** ([#383](https://github.com/Oaklight/llm-rosetta/pull/383))：当 `api_keys` 为空且未设置 `open_on_no_keys` 时，API 请求现在返回 403 而非静默放行。

## v0.7.2 — 2026-07-20

### 新增

- **管理面板 `custom_head` 注入** ([#378](https://github.com/Oaklight/llm-rosetta/pull/378))：`setup_admin()` 接受可选的 `custom_head` HTML 片段，注入到 `</head>` 之前。下游项目可注入 `<style>`/`<script>` 标签来定制管理面板 UI，无需修改参考 `admin.html`。按值缓存，无每次请求开销。
- **管理面板 `branding` 品牌配置** ([#378](https://github.com/Oaklight/llm-rosetta/pull/378))：`setup_admin(..., branding={title, subtitle, version, links, attribution})` 可定制页头、登录页面和设置页脚。通过 `custom_head` 序列化为 `window.__branding`；`admin.html` 中的消费脚本负责修改 DOM。新增元素 ID：`brandTitle`、`brandLoginTitle`、`brandFooterName`、`brandFooterLinks`。未提供 branding 时，默认 llm-rosetta 标识不变。

### 变更

- 升级 vendored `httpclient` 0.4.4 → 0.4.5——修复 fd 泄漏问题：`close()` 未关闭 `_async_writer`，导致 `__del__` 无法清理泄漏的异步流式响应。
- **提取 `ConfigIO` 协议用于管理面板配置读写** ([#376](https://github.com/Oaklight/llm-rosetta/pull/376))：管理面板路由现在通过 `ConfigIO` 协议而非直接导入 `load_config`/`load_config_raw`/`write_config`。默认 `JsoncConfigIO` 实现保持现有行为不变；下游项目（如 argo-proxy）可通过 `setup_admin(..., config_io=...)` 提供替代实现。内部辅助函数 `_get_config_path` 和 `_get_config_io` 在值缺失时抛出描述性 `RuntimeError`，移除了路由处理器中 16 处冗余的空值检查。
- 内容捕获表格中将 Unicode emoji（🔍）替换为内联 SVG，确保跨平台渲染一致。

### 修复

- 修复 branding JSON 序列化中 `</` 未转义的问题，防止 branding 值包含 `</script>` 时导致 `<script>` 标签断裂。

## v0.7.1 — 2026-07-16

### 修复

- **Anthropic 和 Google 的工具 Schema 清理** ([#372](https://github.com/Oaklight/llm-rosetta/issues/372))：Anthropic 拒绝工具参数 schema 中的 OpenAPI `nullable` 扩展（例如 Pydantic 生成的 JSON Schema）。新增 `convert_nullable_to_type_array()` helper，递归地将 `"nullable": true` 转换为标准 JSON Schema `"type": [T, "null"]`。Anthropic converter 现在会剥离 `title` 字段并转换 `nullable` 为 type 数组；Google GenAI converter 剥离 `title`（保留 `nullable`——Google 支持该字段）。同时处理了 `nullable: true` 与 `anyOf`/`oneOf` 共存但无 `type` 字段的边界情况。
- **`flatten_system` 复选框布局和国际化** 修复（网关管理面板）。

### 变更

- 升级 vendored `validate` 0.6.0 → 0.6.1（支持 dataclass 实例）。
- 限制 Dependabot 仅监控 LLM SDK 依赖。

### 新增

- SDK 类型覆盖扫描器和手动 CI 工作流，用于追踪 provider SDK 类型对齐情况。

## v0.7.0 — 2026-07-10

### 新增

- **Anthropic `cache_control` 保留** ([#362](https://github.com/Oaklight/llm-rosetta/pull/362))：IR 部件（`TextPart`、`ImagePart`、`FilePart`、`ReasoningPart`、`ToolCallPart`、`ToolResultPart`、`ToolDefinition`）新增 `cache_hint` 字段，支持 Anthropic block 级 `cache_control` 在 IR 管线中的往返传递。Anthropic converter 在输入时读取 `cache_control` → `cache_hint`，在输出时写回；非 Anthropic converter 静默忽略 `cache_hint`，确保跨格式安全。
- **`flatten_system_content()` 变换** ([#370](https://github.com/Oaklight/llm-rosetta/issues/370))：新增 body 级变换工厂，将系统消息内容数组展平为纯文本字符串。OpenAI Chat converter 现在为系统消息输出结构化内容数组（保留 `cache_hint` 的 block 边界）；`flatten_system_content()` 在需要时降级为纯字符串以兼容上游。支持 per-model `flatten_system` 网关配置，Gemini 模型自动检测。管理面板包含开关控件。

### 修复

- **OpenAI SDK 2.45+ 兼容性**：在 `InputTokensDetails`（Responses API）和 `PromptTokensDetails`（Chat Completions API）TypedDict 副本中添加 `cache_write_tokens` 字段，以匹配上游 SDK 变更。

### Changed

- **Transform 字段重命名** —— `from_transforms` → `pre_ir_transforms`，`to_transforms` → `post_ir_transforms`（`ProviderShim` 上的字段）。旧名称在构造函数参数和 `transforms.py` 导出中均作为向后兼容别名继续有效。
- **`system_instruction` 统一为 `list[TextPart]`** ([#364](https://github.com/Oaklight/llm-rosetta/issues/364))：IR 中 `system_instruction` 的规范形式从 `str` 改为 `list[TextPart]`。单个字符串 `"You are helpful."` 表示为 `[TextPart(type="text", text="You are helpful.")]`。确保所有 converter 间结构一致，并支持 block 级元数据（如 Anthropic prompt caching 的 `cache_hint`）在 IR 管线中流转。四个 converter 均已更新。**Breaking**：直接将 `ir_request["system_instruction"]` 当 `str` 读取的代码需要改为处理 `list[TextPart]`。

## v0.7.0a1 — 2026-06-27

### 新增

- **可观测性包** ([#341](https://github.com/Oaklight/llm-rosetta/issues/341))：将 `MetricsCollector`、`RequestLog`、`RequestLogEntry`、`PersistenceManager` 和 `ProfilerState` 从 `gateway/admin/` 提取到新的顶层 `llm_rosetta.observability` 包。这些模块与框架无关，任何 LLM 代理消费者（如 argo-proxy）均可直接使用，无需依赖网关的配置系统或 HTTP 服务器。`gateway/admin/` 模块通过重新导出保持完全向后兼容
- **混合性能分析系统** ([#339](https://github.com/Oaklight/llm-rosetta/pull/339))：`ConversionPipeline.profile` 中内置 always-on 的 `perf_counter` 阶段计时（source_to_ir_ms、ir_transforms_ms、ir_to_target_ms 等），加上按需的 per-request pyinstrument 深度分析（通过 admin API 控制）。核心库新增 `DeepProfiler` 上下文管理器（`llm_rosetta.profiling`）。新增 `[profiling]` 可选依赖组。Gateway admin 端点：`POST /admin/api/profiling/enable`、`GET /admin/api/profiling/results`、`GET /admin/api/profiling/results/<index>`、`POST /admin/api/profiling/disable`、`DELETE /admin/api/profiling/results`
- **性能分析管理 UI** ([#339](https://github.com/Oaklight/llm-rosetta/pull/339))：管理面板新增 "Profiling" 区域，包含启用/停用控制、结果列表、火焰图下载（单个和批量）以及重启提示
- **错误转储功能** ([#341](https://github.com/Oaklight/llm-rosetta/issues/341))：Fire-and-forget 错误转储系统，在上游/转换失败时捕获完整请求上下文。哈希前进行图片卸载以实现基于内容的去重，zlib 压缩，10K 条目上限并级联修剪。proxy.py/app.py 中 4 个触发点覆盖上游错误、流头部错误、流块错误和转换错误。新导出函数：`dump_error()`、`offload_images()`、`compute_body_hash()`、`compress_body()`、`decompress_body()`（从 `llm_rosetta.observability`）
- **指标重建** ([#340](https://github.com/Oaklight/llm-rosetta/pull/340))：`POST /admin/api/metrics/rebuild` 端点及管理面板 "Rebuild Counters" 按钮。使用 `fetchmany(5000)` 批量迭代和原子交换从请求日志历史中重建所有指标计数器，避免暴露半重建状态

### 修复

- **指标按提供方名称分组** ([#340](https://github.com/Oaklight/llm-rosetta/pull/340))：面板 breakdown 区域现在按提供方显示名称分组，而非按 API 类型（此前将所有 Anthropic 格式的提供方合并为一行）
- **配置文件写入安全**：`write_config()` 现使用文件锁确保跨进程安全
- **Vendored httpserver 更新至 0.2.1**：对格式错误的请求返回正确的 HTTP 错误响应，而非静默断开连接
- **Vendored SSE 更新至 0.3.2**：解析器初始化使用构造函数参数，而非初始化后修改

### 变更

- **开发工具版本锁定**：在 `[project.optional-dependencies]` 中锁定 `ruff==0.15.20` 和 `ty==0.0.54`，防止上游工具发版导致 CI 漂移

## v0.7.0a0 — 2026-06-25

### 新增

- **ConversionPipeline 类** ([#322](https://github.com/Oaklight/llm-rosetta/pull/332))：高层编排类，封装完整的 Phase 1→2→4 转换生命周期。提供 `convert_request()`、`convert_response()`、`create_stream_processor()` 及 `on_ir_ready` 回调用于元数据存储集成。一次性保护防止意外复用
- **路由层** ([#323](https://github.com/Oaklight/llm-rosetta/pull/331))：核心库中的 `ResolvedRoute` 冻结数据类和 `Router` 协议。`GatewayConfig.resolve()` 将模型查找、provider 类型、shim 绑定、capabilities 和 reasoning 覆盖整合为单一类型化结果
- **能力模块** ([#335](https://github.com/Oaklight/llm-rosetta/pull/336))：`capabilities.py` 包含 `enforce_reasoning()`（IR 前）和 `enforce_vision()`（IR 后）——平台级能力约束，与 provider 特定的 shim 变换分离
- **IRTransform 系统** ([#330](https://github.com/Oaklight/llm-rosetta/pull/334))：`TransformContext` 数据类、`IRTransform` 可调用类型、`apply_ir_transforms()` 执行器和 `_NamedIRTransform` 包装器。IR 层变换现在在 `ProviderShim.ir_transforms` 上声明式配置，与 body 层 `Transform` 分离
- **IR 变换工厂函数**：`strip_non_vision_images()`、`truncate_images(max, pattern)`、`unwind_parallel_tool_calls(pattern)` —— 产出 `IRTransform` 可调用对象的工厂函数
- **消息级变换原语** ([#328](https://github.com/Oaklight/llm-rosetta/pull/333))：`replace_message_field()`、`default_message_field()`、`strip_fields_for_model()`，用于 `messages[]` 嵌套字段操作
- **Transport 层** ([#321](https://github.com/Oaklight/llm-rosetta/pull/329))：`UpstreamTransport` 协议、`HttpTransport` 实现、`UpstreamResponse`/`UpstreamStream` 类型、`HttpClientPool`、`send_passthrough()` 用于非转换端点
- **`resolve_shim()` 公共函数**：从私有 `_resolve_shim()` 提升为 `provider_shim.py` 上的公共 API

### 破坏性变更

- **`ProviderShim` 字段移除**：删除 `max_images`、`max_images_pattern`、`unwind_parallel_tool_calls`、`unwind_parallel_tool_calls_pattern` —— 这些能力现通过 `ir_transforms` 元组使用工厂函数声明（`truncate_images()`、`unwind_parallel_tool_calls()`）
- **`apply_shim_to_ir()` 行为变更**：不再硬编码图片/unwind 操作，改为声明式读取 `shim.ir_transforms`。重命名为 `apply_ir_transforms()`（旧名称为弃用别名）
- **Gateway handler 签名变更**：`handle_non_streaming` 和 `handle_streaming` 接收 `route: ResolvedRoute` 而非 6 个松散参数

### 重构

- **Pipeline 重命名** ([#330](https://github.com/Oaklight/llm-rosetta/pull/334))：`apply_shim_to_ir()` → `apply_ir_transforms()`、`setup_shim_context()` → `configure_context()`。旧名称发出 `DeprecationWarning`
- **Gateway proxy.py**：handler 内部使用 `ConversionPipeline`。删除 `_resolve_target_transforms`、`process_stream_chunk`
- **Embeddings handler**：使用 `transport.send_passthrough()` 替代直接访问 `HttpTransport._pool`。从旧的 `resolve_model()` 迁移至统一的 `resolve()` API，用共享的 `_record_telemetry()` 替换内联遥测代码
- **认证函数重命名**：`_openai_auth` → `openai_auth` 等（去掉下划线，公共 API）
- **移除 `GatewayConfig.resolve_model()`**：旧的 5-tuple API 已被返回 `ResolvedRoute` + `ProviderInfo` 的 `resolve()` 取代。移除重复的 `DEFAULT_CAPABILITIES` 类变量

### 修复

- **恢复旧 `converters/base/` 导入路径** ([#317](https://github.com/Oaklight/llm-rosetta/pull/317))：在旧路径提供向后兼容 shim 模块
- **`sanitize_schema` 剥离 `exclusiveMinimum`/`exclusiveMaximum`** ([#337](https://github.com/Oaklight/llm-rosetta/pull/337))：Google GenAI API 拒绝工具定义中的 JSON Schema draft 6+ 数值约束
- **停止为 OpenAI Responses API 生成 `reasoning.type`** ([#337](https://github.com/Oaklight/llm-rosetta/pull/337))：OpenAI 和 Volcengine Responses API 拒绝 `reasoning.type` —— reasoning 仅通过 `reasoning.effort` 控制。v0.6.8 的历史 bug

## v0.6.12 — 2026-06-23

### 修复

- **恢复 `converters/base/` 旧导入路径** ([#310](https://github.com/Oaklight/llm-rosetta/issues/310))：v0.6.11 的 helpers/ 重组意外破坏了外部调用方依赖的导入路径。现在 `sanitize_schema`、`extract_part_ids`、`log_orphan_warnings`、`fix_orphaned_tool_calls_ir`、`strip_orphaned_tool_config` 重新从 `converters.base.tools` 导出，并在 `converters.base.schema`、`converters.base.tool_content`、`converters.base.cache` 提供兼容性 shim 模块，重定向到它们在 `helpers/` 下的新位置。规范导入路径仍为 `llm_rosetta.converters.base.helpers`；按旧路径导入的现有代码（如 `from llm_rosetta.converters.base.tools import sanitize_schema`）无需改动即可继续工作。缓存单例在新旧路径间共享

## v0.6.11 — 2026-06-21

### 新增

- **Admin 面板服务方 UX 增强** ([#292](https://github.com/Oaklight/llm-rosetta/pull/292))：服务方标签页三项改进：
    - **多密钥条目列表**：API 密钥字段自动检测逗号分隔的密钥（轮转），切换为多个 `<input type="password">` 输入框。始终显示 `+ 添加密钥` 按钮。眼睛和复制按钮统一在底部
    - **服务方搜索栏**：服务方数量超过 6 个时自动显示，支持按名称、类型、Base URL 过滤
    - **网格/列表视图切换**：两个图标按钮切换卡片网格和紧凑单列列表视图，偏好保存在 localStorage
- **Request ID 传播** ([#296](https://github.com/Oaklight/llm-rosetta/pull/296), [#122](https://github.com/Oaklight/llm-rosetta/issues/122))：每个代理请求生成或继承 `X-Request-ID` 头。向上游传播，包含在所有响应头中（包括错误响应），并以 `[request_id]` 前缀记录日志，实现端到端可追踪
- **增强健康检查端点** ([#297](https://github.com/Oaklight/llm-rosetta/pull/297), [#127](https://github.com/Oaklight/llm-rosetta/issues/127))：
    - `/health` — 返回运行时间、请求总数、最近一小时错误数、每个服务方的健康状态快照（成功率、平均延迟、最后错误）。始终 HTTP 200；`status` 字段显示 `"ok"` 或 `"degraded"`
    - `/health/live` — 始终 200（Kubernetes 存活探针）
    - `/health/ready` — 所有服务方健康时 200，任一服务方严重不健康时 503（Kubernetes 就绪探针）
- **Admin API 的 CORS 限制** ([#294](https://github.com/Oaklight/llm-rosetta/pull/294), [#233](https://github.com/Oaklight/llm-rosetta/issues/233))：`/admin/api/*` 端点不再发送 `Access-Control-Allow-Origin: *`。新增配置选项 `server.admin_cors_origins`（列表，默认 `[]`）允许显式指定允许的来源。`/v1/*` 代理端点不受影响
- **Shim 层图片数量限制** ([#301](https://github.com/Oaklight/llm-rosetta/pull/301), [#299](https://github.com/Oaklight/llm-rosetta/issues/299))：`ProviderShim` 新增 `max_images` 和 `max_images_pattern` 字段。超限时最早的图片被替换为 `[image omitted due to limit]`，保留最近的 N 张。Argo OpenAI shim 声明 `max_images: 50`，pattern 为 `^(gpt|o\d)` — 仅 GPT/o 模型被截断；经过同一服务方的 Gemini 和 Claude 不受影响
- **视觉能力运行时检查** ([#314](https://github.com/Oaklight/llm-rosetta/pull/314), [#313](https://github.com/Oaklight/llm-rosetta/issues/313))：没有 `vision` 能力的模型会自动将所有图片替换为 `[image not available]`，而非直接转发给上游导致不明错误（如 DeepSeek 的 "unknown variant `image_url`"）。Gateway 日志会记录 warning 包含图片数量和模型名
- **Unix 域套接字支持** ([#315](https://github.com/Oaklight/llm-rosetta/pull/315))：Gateway 可通过 `--socket/-S` CLI 参数或 `server.socket` 配置字段监听 Unix 套接字而非 TCP。适用于共享多用户主机上的安全部署（`127.0.0.1` 仍会暴露给所有本地用户）。套接字文件权限限制为仅所有者可访问（`0600`），关闭时自动清理
- **并行工具调用展开** ([#303](https://github.com/Oaklight/llm-rosetta/pull/303), [#300](https://github.com/Oaklight/llm-rosetta/issues/300))：`ProviderShim` 新增 `unwind_parallel_tool_calls` 和 `unwind_parallel_tool_calls_pattern` 字段。启用后，并行工具调用（一条 assistant 消息包含多个 `tool_call`）会在转发前展开为顺序调用-结果对。Argo OpenAI shim 以 `^gemini` pattern 启用 — Gemini 模型获得顺序对；GPT/o 模型不受影响

### 变更

- **`converters/base/` 重组为 helpers/ 子包** ([#311](https://github.com/Oaklight/llm-rosetta/pull/311), [#312](https://github.com/Oaklight/llm-rosetta/pull/312), [#310](https://github.com/Oaklight/llm-rosetta/issues/310))：工具函数从 `converters/base/` 平铺目录提取到 `converters/base/helpers/`。抽象基类（Ops 模式契约）保留在顶层；实现工具（`cache`、`schema`、`tool_orphan_fix`、`tool_content`、`tool_call_unwind`、`image_limit`、`reasoning`）移至 `helpers/`。`tools.py` 从 428 行精简到 185 行（纯 ABC）。`reasoning_helpers.py` 从 `converters/` 根目录移入。`orphan_fix.py` 重命名为 `tool_orphan_fix.py` 保持 `tool_*` 前缀一致。`helpers/__init__.py` 重新导出公共函数
- **移除 Argo `_normalize_thinking` 废弃代码** ([#304](https://github.com/Oaklight/llm-rosetta/pull/304), [#192](https://github.com/Oaklight/llm-rosetta/issues/192))：从 Argo Anthropic shim 中移除了已废弃的 `_normalize_thinking` 函数、`_BUDGET_RATIO` 和 `_ADAPTIVE_THINKING_MODELS`——这些已被 `provider.yaml` 中声明式的 `reasoning.model_overrides` 取代，但代码和 19 个测试仍然保留着
- **实验性扩展类型标记** ([#302](https://github.com/Oaklight/llm-rosetta/pull/302), [#71](https://github.com/Oaklight/llm-rosetta/issues/71))：`SystemEvent`、`BatchMarker`、`SessionControl`、`ToolChainNode` 从 `types.ir.extensions` 移至 `types.ir.extensions_experimental`。旧导入路径仍可用但会触发 `DeprecationWarning`。这些类型从默认 `types.ir` 命名空间移除，可通过 `from llm_rosetta.types.ir import experimental` 访问
- **Admin 面板 i18n**：中文翻译从"服务商"更新为"服务方"（对混合商业和自建服务方更中性）
- **请求日志时间戳** ([#298](https://github.com/Oaklight/llm-rosetta/pull/298))：现在显示日期和时间（如 "06/19, 20:25:29"），而非仅显示时间

### 修复

- **Admin 面板认证内容闪烁** ([#291](https://github.com/Oaklight/llm-rosetta/pull/291))：消除了配置 `admin_password` 时登录遮罩出现前短暂显示管理内容的问题。通过 CSS（`body.auth-pending`）在异步认证检查完成前隐藏主界面
- **Admin 密码未解析环境变量** ([#293](https://github.com/Oaklight/llm-rosetta/pull/293))：如果 `admin_password` 包含未解析的 `${...}` 占位符，网关现在拒绝启动，防止可预测的字面量字符串被用作密码
- **`is_image_part` 类型守卫支持 OpenAI 格式** ([#306](https://github.com/Oaklight/llm-rosetta/pull/306))：`is_image_part()` 现在同时匹配 `type: "image"`（IR 规范格式）和 `type: "image_url"`（OpenAI 格式保留在 IR 中），修复了 OpenAI 格式请求的图片截断被静默跳过的问题
- **工具结果中的图片纳入截断计数** ([#308](https://github.com/Oaklight/llm-rosetta/pull/308), [#299](https://github.com/Oaklight/llm-rosetta/issues/299))：`truncate_images()` 现在扫描 `tool_result.result` 列表内的图片，而不仅是直接消息内容。修复了在 IR 层面 ≤50 张图片但 OpenAI Chat 转换器解包工具结果图片后超过 50 张的请求。同时优化了 `deepcopy`，仅复制受影响的消息而非整个对话
- **Argo Gemini 并行工具调用失败** ([#303](https://github.com/Oaklight/llm-rosetta/pull/303), [#300](https://github.com/Oaklight/llm-rosetta/issues/300))：Claude Code 发起并行工具调用时，所有通过 Argo 的 Gemini 模型都报 "function response parts ≠ function call parts" 错误。根因：Argo 内部的 OpenAI→Gemini 转换不会将独立的 tool result 消息合并为单个 `functionResponse` Content 块。通过在转发前将并行工具调用展开为顺序对修复

## v0.6.10 — 2026-06-18

### Added

- **Process-level conversion cache** ([#276](https://github.com/Oaklight/llm-rosetta/issues/276), [#279](https://github.com/Oaklight/llm-rosetta/pull/279), [#281](https://github.com/Oaklight/llm-rosetta/pull/281), [#283](https://github.com/Oaklight/llm-rosetta/pull/283)): Per-entry LRU cache with access-refreshed TTL (default 30 min) for tool conversion, schema sanitization, and IR validation. Eliminates repeated work for unchanged tool definitions and messages across conversation turns
    - **Hub-and-spoke architecture**: conversion caches (spokes) are converter-specific; IR validation cache (hub) is converter-agnostic and shared across all converters
    - **Per-entry caching**: individual tools and messages cached by content hash — partial tool changes only re-convert the changed entries, and cross-agent tool overlap shares cache entries
    - **Incremental message validation**: only newly appended messages are validated; previously-seen messages are skipped via the IR validation hub
    - **Mutation detection**: `check_integrity()` on test teardown catches accidental in-place mutation of cached objects; optional `verify=True` mode for runtime self-healing
    - **Benchmark**: 4.4× warm-path speedup (3250 µs → 527 µs local); 33% TTFB reduction in production (11.4 ms → 7.6 ms)
- **`validate_tools()`** ([#283](https://github.com/Oaklight/llm-rosetta/pull/283)): New standalone IR validation function for tool definition lists, symmetric with `validate_messages()`
- **OpenRouter Anthropic shim** ([#284](https://github.com/Oaklight/llm-rosetta/pull/284)): OpenRouter's Anthropic-compatible Messages endpoint is now a first-class provider type. The single `openrouter` shim is split into `openrouter--openai_chat` (Chat Completions) and `openrouter--anthropic` (Messages API), letting OpenRouter route Claude models through the native Anthropic format
- **Admin panel per-model reasoning override** ([#288](https://github.com/Oaklight/llm-rosetta/pull/288)): The model edit modal now displays the effective reasoning config (`thinking_type`, `budget_tokens_ratio`, `disabled_strategy`) with a source badge (provider / model_override / config) and inline editing. Overrides are persisted to `config.jsonc` and resolved at runtime with priority: config override > shim model_override > shim provider default
- **`budget_tokens_default_ratio` reasoning capability** ([#287](https://github.com/Oaklight/llm-rosetta/pull/287)): `ReasoningCapability` gains a `budget_tokens_default_ratio` field. When a provider requires `thinking.type=enabled` but the caller omits `budget_tokens`, a default is derived as `min(max(1024, max_tokens × ratio), max_tokens - 1)` instead of falling back to the unsupported `adaptive` type

### Changed

- **`_convert_tools_from_p` no longer abstract** ([#281](https://github.com/Oaklight/llm-rosetta/pull/281)): Default implementation in `BaseConverter` handles all providers (including Google's list/None return). Per-converter overrides removed — 90 lines of duplicated code eliminated
- **Complete Claude thinking model_overrides** ([#287](https://github.com/Oaklight/llm-rosetta/pull/287)): Added per-model thinking overrides for the Anthropic and Argo shims based on tested support matrices — Haiku 4.5 (`enabled`+budget), Opus 4.7/4.8 (`adaptive`-only), Sonnet 4 on Argo (`enabled`+budget)
- **Model "Clone" replaces "Copy"** ([#290](https://github.com/Oaklight/llm-rosetta/pull/290)): The model row's clone action now opens a prefilled model modal (provider, capabilities, upstream model, and effective reasoning config) with a blank name, matching the provider row's "Clone" behavior — instead of copying a YAML snippet to the clipboard. The model name in the table remains click-to-copy

### Fixed

- **Haiku 4.5 `adaptive` thinking 400 errors** ([#287](https://github.com/Oaklight/llm-rosetta/pull/287)): Haiku 4.5 supports extended thinking but only accepts `thinking.type=enabled` + `budget_tokens`, not `adaptive`. The previous fallback to `adaptive` when no budget was provided caused 400 errors on Anthropic Official, Argo, and OpenRouter. The new `budget_tokens_default_ratio` derives a budget instead
- **Haiku 4.5 `effort` parameter 400 errors** ([#289](https://github.com/Oaklight/llm-rosetta/pull/289)): The `effort` parameter (`output_config.effort`) is only supported on Opus 4.5/4.6/4.7/4.8 and Sonnet 4.6 — not Haiku. Anthropic Official rejected `reasoning_effort` on Haiku 4.5 with a 400. The Haiku model_override now sets `effort_field: none` to drop the unsupported field while keeping the working `thinking.type=enabled` + budget path
- **OpenRouter Anthropic reasoning effort field** ([#284](https://github.com/Oaklight/llm-rosetta/pull/284)): The `openrouter--anthropic` shim uses `output_config.effort` (Anthropic format) instead of the OpenAI Chat `reasoning_effort` field
- **`.env` secret leakage in Docker builds**: Docker build context no longer includes `.env` files, preventing API keys from being baked into image layers

## v0.6.9 — 2026-06-13

### Added

- **API key rotate**: New `POST /admin/api/keys/<id>/rotate` endpoint generates a fresh key value while preserving the same id and label. The admin panel shows a "Rotate" button with inline confirmation and a one-time copy modal for the new key. Request logs are unaffected — they associate by label, not key value
- **Model type selector in Fetch from Provider modal**: Users can now choose between LLM and Embedding when batch-adding models. LLM shows capability checkboxes (text, vision, tools, reasoning); Embedding auto-sets `['embedding']`
- **Model type selector in Add/Edit Model modal**: Replaces the old embedding checkbox + mutual-exclusion logic with the same Model Type radio pattern

### Changed

- **API key length upgraded**: Default generated keys increased from 36 characters (`rsk-` + 32 hex) to 52 characters (`rsk-` + 48 hex), matching OpenAI's key length (192-bit entropy)

### Fixed

- **SSE streaming proxy compatibility** ([#274](https://github.com/Oaklight/llm-rosetta/issues/274), [#275](https://github.com/Oaklight/llm-rosetta/pull/275)): Vendored `httpserver` v0.1.1 — SSE (`text/event-stream`) streaming responses now use `Transfer-Encoding: chunked` instead of raw byte flushing with `Connection: close`. Fixes Go-based reverse proxies (notably Go reverse proxies built on `httputil.ReverseProxy`) misinterpreting SSE data as chunked encoding, producing `invalid byte in chunk length` errors and intermittent connection failures under concurrent load. Upstream fix: [Oaklight/zerodep#101](https://github.com/Oaklight/zerodep/pull/101)
- **Admin panel active tab not loading after login**: `initApp()` now triggers data loading for the currently active tab after successful authentication, fixing the issue where the Request Log tab appeared empty until manually switched away and back
- **Uppercase model type radio labels**: Added `text-transform: none` to `.fetch-type-radios label` to prevent `.form-group label` CSS from uppercasing "Embedding" to "EMBEDDING"

## v0.6.8 — 2026-06-11

### Added

- **Shim-driven reasoning configuration** ([#244](https://github.com/Oaklight/llm-rosetta/issues/244), [#245](https://github.com/Oaklight/llm-rosetta/pull/245)): Reasoning effort mapping is now declarative. Provider shims declare a `ReasoningCapability` in `provider.yaml` — specifying `disabled` strategy (`omit` or `thinking_disabled`), `effort_field`, `effort_map`, and `max_effort` cap — instead of hardcoded converter branches. New shared `reasoning_helpers.py` provides `normalize_reasoning_input()` and `apply_reasoning_config()` used by all four converters
- **Expanded reasoning effort ladder** ([#245](https://github.com/Oaklight/llm-rosetta/pull/245)): IR `ReasoningEffortLevel` expanded to six levels: `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Input normalization accepts `none` (maps to `mode: disabled`) and provider-native values (`xhigh`, `max`) as first-class efforts. Provider shims declare `effort_map` to convert IR levels to provider-specific strings and `max_effort` to cap the highest level emitted
- **`block_index` on IR stream delta events** ([#246](https://github.com/Oaklight/llm-rosetta/issues/246), [#249](https://github.com/Oaklight/llm-rosetta/pull/249)): `TextDeltaEvent`, `ReasoningDeltaEvent`, and `ToolCallDeltaEvent` now carry an optional `block_index` field, preserving the provider's content block index through IR round-trips
- **`cache_creation_tokens` in `UsageInfo`** ([#252](https://github.com/Oaklight/llm-rosetta/pull/252)): New field on the `UsageInfo` TypedDict for Anthropic cache creation token counts
- **Model-level `thinking_type` in shim reasoning config** ([#256](https://github.com/Oaklight/llm-rosetta/pull/256)): `ReasoningCapability` gains a `thinking_type` field to force the outbound `thinking.type` to `"enabled"` or `"adaptive"`. `ProviderShim` gains `model_reasoning` for per-model overrides keyed by upstream model ID (e.g. Argo `claudeopus47 → thinking_type: adaptive`). The `_normalize_thinking` transform is retired — thinking type normalization is now declarative via shim YAML
- **Anthropic `provider_metadata` on tool calls, tool results, and reasoning blocks** ([#257](https://github.com/Oaklight/llm-rosetta/pull/257)): The Anthropic converter now serializes `provider_metadata` as `_provider_metadata` on `tool_use`, `tool_result`, and `thinking` blocks during IR→provider conversion, and reads it back during provider→IR. Fixes Google `thought_signature` being lost in cross-provider round-trips (Anthropic client → Google upstream), which caused Gemini 2.5+ to reject requests with 400 "missing thought_signature"
- **Response reasoning losslessness across converters** ([#263](https://github.com/Oaklight/llm-rosetta/pull/263)): Reasoning content is now preserved through response-side IR→provider conversion in all converters that previously dropped it:
    - **Google GenAI**: `p_reasoning_to_ir` now captures `thoughtSignature` into `provider_metadata` instead of discarding it; `message_ops` delegates to `content_ops.p_reasoning_to_ir()` instead of constructing a bare `ReasoningPart` inline
    - **Anthropic**: `ir_text_to_p` / `p_text_to_ir` now round-trip `_provider_metadata` on text blocks, matching the treatment already applied to reasoning and tool blocks
    - **OpenAI Chat**: `_build_choice_to_provider` now collects `ReasoningPart` content and emits it as `reasoning_content` on the response message, instead of silently dropping reasoning parts
- **Provider-specific reasoning field normalization** ([#264](https://github.com/Oaklight/llm-rosetta/pull/264)): Shim transforms and config for MiniMax, OpenRouter, and Volcengine reasoning fields:
    - **MiniMax**: `thinking_type: adaptive` (rejects `enabled`); `_inject_reasoning_split` to_transform auto-sets `reasoning_split: true` when thinking is requested; `_parse_think_tags` from_transform extracts `<think>` tags from content as fallback
    - **OpenRouter**: `_rename_reasoning_field` from_transform renames `message.reasoning` → `message.reasoning_content` (OpenRouter uses non-standard field name)
    - **Volcengine**: `thinking_type: enabled` (rejects `adaptive`; overrides base converter's `auto → adaptive` default)

### Changed

- **`_build_ir_usage` return type tightened to `UsageInfo`** ([#253](https://github.com/Oaklight/llm-rosetta/pull/253)): All four converter overrides now return `UsageInfo` instead of `dict[str, Any]`, and `_build_provider_usage` accepts `Mapping[str, Any]` instead of `dict[str, Any]`. Removes all usage-related `ty: ignore` comments
- **Anthropic stream usage handlers deduplicated** ([#253](https://github.com/Oaklight/llm-rosetta/pull/253)): `_handle_message_start_from_p` and `_handle_message_delta_from_p` now call `_build_ir_usage()` instead of duplicating cache field extraction inline (−21 lines)

### Fixed

- **Anthropic stream block index desync after thinking block** ([#246](https://github.com/Oaklight/llm-rosetta/issues/246), [#249](https://github.com/Oaklight/llm-rosetta/pull/249)): During Anthropic→IR→Anthropic streaming round-trip, text deltas after a thinking block used index 0 instead of the correct block index (e.g. 1). The Anthropic `from_p` path now copies `chunk["index"]` onto IR delta events, and the `to_p` path prefers the explicit `block_index` over the context fallback. Fixes Claude CLI "Content block is not a text block" errors
- **Cross-provider stream block boundary synthesis** ([#250](https://github.com/Oaklight/llm-rosetta/issues/250), [#251](https://github.com/Oaklight/llm-rosetta/pull/251)): When converting IR streams from providers without content block events (OpenAI Chat, OpenAI Responses, Google GenAI) to Anthropic format, the serializer now emits synthetic `content_block_stop` / `content_block_start` at content-type transitions (e.g. reasoning → text). Previously text deltas could land inside a synthetic thinking block. Added `current_block_type` tracking to `StreamContext`
- **Stream usage detail propagation** ([#252](https://github.com/Oaklight/llm-rosetta/pull/252)): Cache and detail token fields (`cache_read_tokens`, `cache_creation_tokens`, `prompt_tokens_details`, `completion_tokens_details`, `cachedContentTokenCount`) are now preserved through all four converters' streaming paths. Previously these fields were dropped during stream round-trips
- **OpenAI Chat `thinking.type=auto` passthrough** ([#258](https://github.com/Oaklight/llm-rosetta/pull/258)): IR `mode: "auto"` is not a valid upstream value for OpenAI Chat's `thinking.type`. The OpenAI Chat converter now maps `auto` → `adaptive` before emitting the `thinking` object, and applies the same shim `thinking_type` override + `enabled` → `adaptive` safety fallback that the Anthropic path uses
- **`thinking_type=enabled` fallback when `budget_tokens` missing**: When a shim declares `thinking_type: enabled` but the request has no `budget_tokens` (required by Anthropic for `type: "enabled"`), the converter now automatically falls back to `type: "adaptive"` instead of emitting an invalid payload. Applied to both Anthropic and OpenAI Chat converter paths
- **Unsigned Anthropic reasoning blocks in Argo history** ([#268](https://github.com/Oaklight/llm-rosetta/issues/268), [#269](https://github.com/Oaklight/llm-rosetta/pull/269)): `ReasoningCapability` now supports `unsigned_reasoning_blocks: as_is | preserve`. The `argo--anthropic` shim uses `preserve` so prior assistant `thinking` blocks without a usable signature are not forwarded to Argo, avoiding 400 errors while preserving the reasoning content in `provider_metadata.anthropic.unsigned_reasoning_blocks`

## v0.6.7 — 2026-06-04

### Fixed

- **Embedding endpoint upstream_model alias**: The `/v1/embeddings` passthrough handler now substitutes the `upstream_model` name into the request body before forwarding, matching the behavior of the chat completions proxy handler. Previously model aliases (e.g. `bge-m3` → `BAAI/bge-m3`) were ignored, causing upstream model-not-found errors.
- **Admin test timer leak**: The elapsed-time counter is now tracked globally and cleared when a new test starts, preventing multiple timers from writing alternating values to the same display element.
- **Admin test timeout auto-cancel**: When the browser-side 120s timeout fires, the server-side task is now explicitly cancelled via the API instead of being left running.
- **Server-side test task timeout**: Added `asyncio.wait_for()` with a 120s timeout to `_run_test_task`, so hung upstream calls are terminated server-side instead of lingering until the 300s cleanup window.

## v0.6.6 — 2026-06-03

### Added

- **Admin status bar total requests**: Lifetime request counter shown as the first footer segment with locale-aware thousand separators; per-segment hover tooltips (en/zh) explain each metric
- **Vendor httpclient URL-encoded form data**: `httpclient` v0.4.2 — when `data` is a dict without files, encode as `application/x-www-form-urlencoded` instead of requiring explicit serialization

### Changed

- **Schema sanitization module split**: JSON Schema sanitization extracted from `converters/base/tools.py` into its own `converters/base/schema.py` module for clearer separation of concerns
- **Cyclomatic complexity reduction**: Reduced cognitive complexity across tool ops (cross-converter `extract_part_ids`/`log_orphan_warnings` reuse), gateway auth (`check_admin_auth`), proxy streaming (`process_stream_chunk`), config parsing, logging, and admin routes
- **complexipy threshold**: Raised `max-complexity-allowed` from 15 to 25; added `complexipy-pre-commit` hook definition (commented out) for future enablement

### Fixed

- **Admin footer i18n**: Status bar footer now re-renders on language switch instead of requiring a page refresh
- **Docker non-semver build**: `make build-docker V=dev-test` no longer fails — non-semver `V` values fall back to installing from local wheel instead of `pip install ==<version>`

## v0.6.5 — 2026-06-02

### Added

- **API key label filter** — new dropdown on the Request Log tab to filter entries by API key name
- **Client IP logging** — extracts client IP from `X-Forwarded-For` / `X-Real-IP` / TCP peer address and displays it in a new "Client IP" column on the Request Log tab
- **System clock** — live-updating clock in the admin header for correlating log timestamps with current time
- **Dual-threshold log retention** — success and error request log entries are pruned independently; errors get their own cap (`error_max`) so rare failures are not evicted by a flood of successful traffic
- **DB sizing footer** — admin panel footer shows on-disk database size, entry counts per class, and retention caps

### Fixed

- **Provider filter** — filter now correctly matches entries by provider display name, with three-tier fallback (`target_provider_name` → `target_provider` → API type for legacy NULL rows) to handle backfill gaps and disabled providers
- **`/health` info leak** — endpoint no longer exposes the full provider and model list to unauthenticated callers; now returns only `{"status": "ok"}`
- **i18n completeness** — added missing Chinese translations for footer stats, system time label, filter options, and Client IP column header

### Changed

- **Shim directory layout** — provider shims now support grouped subdirectories (e.g. `argo/anthropic/`, `argo/openai_chat/`)
- **Schema migration** — `_migrate_add_columns()` is now generic, adding any missing nullable columns in a single pass
- **CI** — switched to pre-commit for lint/type checks, pinned ty version

## v0.6.4 — 2026-05-20

### Added

- **Tinyleaf-style settings popup**: Replace the modal-overlay settings dialog with a lightweight centered popup — click outside or press Escape to dismiss, theme and language via `<select>` dropdowns with instant apply, About section with version and project links (GitHub, PyPI, Docker Hub, Docs)
- **Lightweight host IP detection endpoint**: `GET /admin/api/diagnostics/host-ip` reads `/proc/net/route` only (microsecond-level, no network calls); proxy URL placeholders auto-update with the correct Docker host IP on page load
- **Admin login persistence**: Login state stored in `localStorage` with 30-minute inactivity auto-logout, logout button in header, password manager compatibility (proper `<form>`, `autocomplete` attributes)
- **Inline delete confirmation**: Two-step confirm for models, API keys, and request logs replaces native `confirm()` dialogs
- **Test modal improvements**: Cancel button with elapsed timer, chart empty state message, Clone button for providers/models
- **Mobile responsiveness**: Responsive header with wrapping, horizontally scrollable tabs and tables

### Fixed

- **Argo Anthropic response normalization**: Detect and convert OpenAI Chat Completions format responses from Argo's `/v1/messages` endpoint to Anthropic Messages format
- **Model-level `thinking_type` in shim reasoning config** ([#254](https://github.com/Oaklight/llm-rosetta/issues/254), [#256](https://github.com/Oaklight/llm-rosetta/pull/256)): `ReasoningCapability` supports `thinking_type` to force `thinking.type` to `"enabled"` or `"adaptive"`. `ProviderShim` gains `model_reasoning` for per-model overrides keyed by upstream model ID. Argo `claudeopus47 → thinking_type: adaptive` via `model_overrides`. `_normalize_thinking` transform retired — thinking type normalization is now declarative
- **Inline confirm i18n and onclick restore**: Add missing `confirm.sure`/`confirm.yes` translation keys; restore original `onclick` handler after confirmation reverts
- **Reverse proxy caching**: Add `Cache-Control: no-cache, no-store, must-revalidate` on all admin API responses; switch test polling to POST
- **Login overlay loop**: Prevent login overlay from dismissing password manager autofill popups
- **C901 complexity**: Extract `_format_connection_error` helper from `fetch_upstream_models`

### Security

- **Admin login rate limiting**: 5 failed attempts trigger a 5-minute IP lockout

### Changed

- **Settings UI simplified**: Themes reduced to Light/Dark; theme and language selectors moved from header dropdowns into the settings popup

## v0.6.3 — 2026-05-17

### Added

- **Full `custom_tool_call` support for OpenAI Responses API**: Handle the `type: "custom"` tool type end-to-end — request ingestion (coerce to IR `type: "function"` with `_passthrough` for round-trip), response parsing (`custom_tool_call` items with plain-text `input`), and streaming (`response.custom_tool_call_input.delta/done` events). Cross-provider degradation synthesizes a single-string-param JSON Schema so custom tools remain usable on Anthropic/Google
- **`tool_type` field on IR `ToolCallStartEvent`**: Streaming events now carry `tool_type` ("function", "custom", etc.) so converters can emit the correct provider-specific event types
- **Argo shims with `model_id_field` and `upstream_model` alias**: New `argo_openai`, `argo_anthropic`, `argo_google` provider shims that rewrite the model field name for Argo-proxied endpoints. Includes thinking normalization transform for `argo_anthropic`
- **Async server-side test tasks**: Admin panel test requests now run in background tasks, preventing browser connection pool exhaustion on slow models
- **Admin login rate limiting**: Brute-force protection on the admin login endpoint

### Fixed

- **Stored XSS in admin UI**: Escape single quotes in the `esc()` helper to prevent injection via provider/model names
- **`custom_tool_call` streaming type loss in gateway**: `OpenAIResponsesStreamContext.from_base()` now copies `_tool_call_types`, fixing custom tools falling back to `function_call` event types during IR→provider streaming
- **Admin UI regressions**: Fix infinite recursion in fetch models checkbox handler, allow API key editing regardless of `credential_visible` setting, remove prefix real-time preview input lag, fix fetch models prefix losing selections, abort test requests on modal close
- **Reasoning test `max_tokens` too small**: Enforce `budget_tokens >= 1024` for reasoning capability tests
- **httpclient AsyncClient serialization lock**: Update vendored httpclient to v0.4.1, use per-task AsyncClient for test self-calls to avoid deadlock
- **ty type-check errors**: Resolve compatibility issues with ty 0.0.32+

### Changed

- **Admin routes split into subpackage**: Refactored monolithic `routes.py` into `routes/` with dedicated modules for auth, config, keys, observability, and testing
- **CI switched to pre-commit**: Linting now uses `pre-commit run --all-files` (ruff + ty); complexipy suspended pending upstream fix

## v0.6.2 — 2026-05-15

### Added

- **Admin password protection**: `server.admin_password` in config enables a login overlay for the admin panel, using HMAC-based session tokens
- **Credential visibility control**: `server.credential_visible: false` hides API key viewing/copying across the admin UI
- **Provider cascade delete**: Deleting a provider now shows affected models and cascade-deletes them

### Fixed

- **Base URL overwrite**: Switching provider type no longer overwrites user-entered base URLs
- **Request log collapse**: Expanded error detail rows persist across auto-refresh

### Changed

- **Zero-dependency on Python ≥3.11**: Replaced PyYAML with vendored zerodep yaml module

## v0.6.1 — 2026-05-15

### Added

- **`/v1/embeddings` passthrough endpoint**: Proxy embedding requests directly to upstream providers without IR conversion — the OpenAI embeddings format is universal across compatible providers. Includes metrics and request log instrumentation
- **`/v1/models` enriched response**: Model listing now includes `api_standard` (e.g. `"openai_chat"`, `"anthropic"`) and per-model `capabilities` fields
- **"Fetch from Provider" in admin panel**: Query upstream `/v1/models` (or equivalent) endpoint from the Models tab, browse available models with checkboxes, and bulk-add with optional prefix. Already-existing models shown as disabled
- **Model management enhancements**: Provider filter dropdown and model name search in the Models tab
- **Embedding capability and test type**: `embedding` capability in the model editor (mutually exclusive with `vision`/`tools`). Embedding models get a single Test button that POSTs to `/v1/embeddings` and displays dimension count
- **Reasoning capability and test type**: `reasoning` capability with dedicated test that sends `reasoning_effort: "low"`. Mutually exclusive with `embedding`
- **Admin panel tab persistence**: Active tab stored in `localStorage`, survives page refresh

### Fixed

- **Missing event loop in SOCKS5 proxy tests**: Use `asyncio.new_event_loop()` as fallback when prior tests have closed the default event loop
- **Type assertion for httpclient response in fetch_upstream_models**: Resolve ty type-check error for `AsyncClient.get()` return type

## v0.6.0 — 2026-05-15

### Added

- **Provider shim layer with declarative YAML directory**: Shims are now defined as `provider.yaml` + optional `transforms.py` files under `shims/providers/<name>/`, automatically discovered and registered at import time
- **Transform mechanism for provider-specific field adaptation**: Three composable primitives — `strip_fields()`, `rename_field()`, `set_defaults()` — handle field-level differences between a provider's API dialect and its base standard
- **7 new built-in provider shims**: xAI (Grok), Qwen (DashScope), Moonshot (Kimi), MiniMax, Zhipu (GLM), OpenRouter, Volcengine — each with provider-specific transforms where needed
- **Gateway proxy applies shim transforms**: The gateway request/response pipeline now applies `to_transforms` on outbound requests and `from_transforms` on inbound responses and stream chunks
- **Provider logos in admin panel**: Provider shims can declare a `logo` URL (SVG), displayed in the admin panel provider cards
- **SOCKS5 proxy support restored**: Updated vendored `httpclient` from zerodep v0.3.1 to v0.4.0, which includes full SOCKS5 proxy support (RFC 1928/1929, with username/password authentication). Both `--proxy socks5://...` CLI flag and `"proxy": "socks5://..."` config entries now work for all upstream requests

### Changed

- **Shim system refactored to declarative YAML**: Replaced programmatic `builtins.py` with a directory-based system (`shims/providers/*/provider.yaml` + `transforms.py`). Adding a new provider now requires only YAML + optional Python, no changes to core code
- **Vendored `validate` updated to zerodep v0.5.0**: Adds `FieldValidator` and `model_validator` for field-level transform+validate pipelines

### Removed

- **`ModelShim` class removed**: Model-level metadata removed in favor of simpler provider-only shims. The `ProviderShim` dataclass no longer has a `models` field

### Refactored

- **Zero-dependency gateway** ([#178](https://github.com/Oaklight/llm-rosetta/pull/178)): Replaced Starlette + uvicorn + httpx with vendored zerodep `httpserver` and `httpclient` modules. The `[gateway]` extra now has zero external runtime dependencies

### Fixed

- **Deep-merge properties in schema flattening** ([#161](https://github.com/Oaklight/llm-rosetta/issues/161)): Fix `$ref`/`$defs` resolution to deep-merge properties and strip orphaned `required` entries
- **Unconditional usage fallback and StreamContext merge** ([#176](https://github.com/Oaklight/llm-rosetta/pull/176)): Guard against missing usage data and ensure StreamContext state is properly merged

### Known Issues

- **Google tool schema `required` validation** ([#161](https://github.com/Oaklight/llm-rosetta/issues/161)): Some Anthropic tool schemas have `required` entries referencing properties not defined in the schema, causing Google API to reject with `INVALID_ARGUMENT`

## v0.5.3 — 2026-04-25

### Added

- **OpenAI Chat converter: thinking config support** ([#170](https://github.com/Oaklight/llm-rosetta/pull/170)): The OpenAI Chat converter now handles `reasoning_config` in IR requests, mapping to OpenAI's `reasoning_effort` parameter. Enables thinking/extended thinking configuration when routing through the Chat Completions API
- **OpenAI Chat converter: `reasoning_content` field handling**: Non-streaming and streaming responses from reasoning models (e.g., o1, o3) now correctly extract the `reasoning_content` field and convert it to IR `ReasoningPart`, preserving chain-of-thought content during cross-provider conversion
- **Upstream error body in admin request log**: When an upstream provider returns an error, the response body is now included in the admin request log entry, making it easier to diagnose upstream failures without checking server logs
- **Copy entry buttons for providers and models in admin page**: Provider and model entries in the admin panel now have copy/duplicate buttons for quickly creating new entries based on existing configurations

### Fixed

- **`FilePart` excluded from `UserContentPart`** ([#160](https://github.com/Oaklight/llm-rosetta/issues/160), [#162](https://github.com/Oaklight/llm-rosetta/pull/162)): `UserContentPart` union type did not include `FilePart`, causing `validate_ir_request()` to reject any user message containing file content (e.g., PDF attachments sent by Claude Code as Anthropic `document` blocks). The bidirectional conversion logic was already implemented for Anthropic (`document`), Google (`inlineData`), and OpenAI Responses (`input_file`) — only the type definition was missing
- **`google_genai/content_ops.py` unconditional `httpx` import** ([#163](https://github.com/Oaklight/llm-rosetta/issues/163)): Replaced `httpx` with `urllib.request` in the Google GenAI content converter for image URL downloads. `httpx` was only declared as a `[gateway]` optional dependency but was imported unconditionally, causing `ModuleNotFoundError` when installed without `[gateway]` extra
- **Emoji icons replaced with SVG in API key management**: API key action buttons in the admin panel used emoji characters that rendered inconsistently across platforms. Replaced with inline SVG icons and added a key visibility toggle button
- **API key column layout shift**: Fixed CSS layout issue where the API key column width changed when toggling key visibility, causing adjacent buttons to shift position
- **Wheel path glob collision with extras brackets**: Quoted the wheel file path in CI install commands to prevent shell glob expansion when the filename contains `[extras]` bracket syntax

### Refactored

- **SQLite persistence backend**: Replaced the JSONL-based request log and JSON-based metrics persistence with a unified SQLite backend. Provides better write durability, atomic operations, and eliminates log rotation complexity. Vendored `persistdict` from zerodep (v0.4.1) as the key-value storage layer

### CI/Build

- **Install smoke tests**: Added CI smoke tests that verify `pip install` succeeds for both `llm-rosetta` (core) and `llm-rosetta[gateway]` variants, catching missing or circular dependencies early

## v0.5.2 — 2026-04-19

### Fixed

- **Streaming round-trip event inflation** ([#157](https://github.com/Oaklight/llm-rosetta/issues/157)): Fixed multiple scenarios where `Provider A → IR → Provider B` streaming conversion produced more output events than input events:
    - OpenAI Chat, Anthropic, and Google GenAI converters emitted redundant `content_block_end` events when no content block was open, inflating the output stream
    - Google GenAI compound chunks (text + finish in the same SSE frame) triggered duplicate text and finish events. Deferred text/finish payloads via `StreamContext.pending_text` / `pending_finish` so they merge into a single event
    - Tool call events generated spurious `content_block_start` / `content_block_end` wrappers in non-Anthropic targets. Suppressed via `_started` lifecycle guard

### Refactored

- **Unified `stream_response_to_provider` dispatch** ([#157](https://github.com/Oaklight/llm-rosetta/issues/157)): Extracted identical dispatch logic (10-entry `_TO_P_DISPATCH` table + dispatch skeleton) from all 4 provider converters into `BaseConverter`. Each converter now only implements a provider-specific `_post_process_to_provider` hook (OpenAI Chat injects envelope fields; OpenAI Responses injects `sequence_number`). Net reduction: ~27 lines
- **`StreamContext` buffer convenience methods**: Added `buffer_usage()` / `pop_pending_usage()` / `buffer_finish()` / `pop_pending_finish()` to replace manual set-and-clear patterns across all converters

### Changed

- **Pinned dev tooling versions**: `ty>=0.0.31` and `ruff>=0.15.0` now declared in `pyproject.toml` dev dependencies. CI no longer installs them separately — uses versions from `pip install -e ".[all]"`
- **Converter tests added to CI**: `tests/converters/` (1086+ tests) now runs in GitHub Actions alongside `tests/test_types/`
- **Roundtrip inflation regression test**: New pytest-parametrized test suite (`tests/converters/test_roundtrip_inflation.py`, 15 cases) verifies `len(output_events) <= len(input_events)` for all 4 providers across text, reasoning, tool call, and compound scenarios

## v0.5.1 — 2026-04-15

### Added

- **`tool_ops` convenience API** ([#148](https://github.com/Oaklight/llm-rosetta/issues/148)): New top-level `llm_rosetta.tool_ops` module for standalone tool definition conversion without instantiating full converter pipelines. Provides `to_provider()` / `from_provider()` unified dispatch and per-provider shortcuts (`to_openai_chat()`, `to_anthropic()`, etc.). All imports are lazy
- **Multi-key API management**: Admin panel now supports multiple API keys per gateway with per-key labels, create/reveal/delete operations, and usage tracking in request logs
- **Gateway API key authentication**: Configurable API key (`server.api_key`) protects AI request endpoints (`/v1/*`). Supports format-native credential extraction — OpenAI `Authorization: Bearer`, Anthropic `x-api-key`, Google `x-goog-api-key` / `?key=` query param. When no key is configured, all requests pass through (backward compatible)
- **Provider enable/disable**: Each provider now supports an `enabled` field (default `true`). Disabled providers and their models are silently excluded from routing
- **Docker support**: Official `Dockerfile`, `docker-compose.yml`, and Makefile targets (`build-docker`, `push-docker`, `run-docker`) for containerized deployment. Alpine-based image with non-root user, config volume mount, and PUID/PGID support
- **Admin panel enhancements**:
    - Provider toggle switches (enable/disable without deleting)
    - Model search and column sorting
    - Provider rename with automatic model reference updates
    - Network diagnostics button (connectivity check + proxy test)
    - Model testing with collapsible raw request/response details and image preview for vision tests
    - Embedded test image (base64 data URI) to avoid external network downloads
    - `reasoning_effort: 'low'` for reasoning model tests to limit token budget

### Changed

- **Admin panel authentication removed from gateway**: Admin panel endpoints (`/admin/*`) no longer require the gateway API key. Admin access control is delegated to the reverse proxy (e.g. Caddy, Nginx). The gateway API key now only authenticates AI request endpoints (`/v1/*`)
- **C901 cyclomatic complexity enforced at threshold 15**: Progressive reduction from 25 → 20 → 15 across all converters and gateway modules. Extracted cross-provider consistency helpers (`_build_ir_usage`, `_build_provider_usage`, `_convert_tools_from_p`, `_apply_tool_config`) with identical names across all 4 converters
- **`BaseConverter` abstract methods**: Four new abstract methods formalize the cross-provider helper pattern. Preserve-mode hooks documented as convention for providers supporting lossless round-trip
- **Vendored `validate.py` updated to zerodep v0.4.2**: Internal refactor of monolithic `_validate()` into focused helpers; no functional changes

### Fixed

- **User-Agent header for image URL downloads**: Google GenAI content converter now sends `User-Agent: llm-rosetta/1.0 (image fetch)` when downloading image URLs for inline base64 conversion, preventing 403 Forbidden from servers like Wikimedia
- **Image URL download with proxy support**: Image downloads in the Google GenAI converter now respect `HTTPS_PROXY` / `HTTP_PROXY` environment variables
- **Empty content fallback for reasoning models**: Admin panel test results now correctly handle `content: ""` (from reasoning models where all `max_tokens` are consumed by reasoning tokens) instead of showing raw JSON
- **Config file not found error**: Gateway now shows a friendly error message when the config file doesn't exist, instead of a Python traceback
- **ty type checker compatibility**: Added `ty: ignore` annotations for TypedDict vs `dict[str, Any]` mismatches and `FinishReason` Literal type narrowing
- **Google converter crash when thinking consumes all tokens** ([#152](https://github.com/Oaklight/llm-rosetta/issues/152)): Gemini 2.5 Pro with small `max_tokens` could have all tokens consumed by thinking, producing a response with no content parts. The converter now falls back to an empty assistant message instead of failing IR validation

## v0.5.0 — 2026-04-12

### Added

- **Gateway Admin Panel**: Built-in web admin panel at `/admin/` for managing gateway configuration, monitoring traffic, and inspecting request logs without editing config files or restarting the server
    - **Configuration tab**: Visual management of providers (add, edit, rename, delete) and model routing with capabilities (text/vision/tools)
    - **Dashboard tab**: Real-time metrics with summary cards (total requests, error rate, active streams, uptime), rolling 60-second throughput and latency charts, per-provider breakdown
    - **Request Log tab**: Filterable request log with model, provider, and status filters, paginated view with color-coded status codes
    - **8 themes**: Light, Indigo Dark, Dracula, Nord, Solarized, Osaka Jade, One Dark, Rosé Pine — persisted in localStorage
    - **i18n**: English and Chinese language support with localStorage persistence
- **File-based persistence**: Metrics counters (JSON) and request log (JSONL) are automatically saved to disk alongside the config file. Data survives server restarts. Log rotation with gzip compression (2 MB limit, 3 backups)
- **Provider rename**: Renaming a provider automatically updates all model routing references
- **API key security**: Masked keys on provider cards, reveal-on-demand with visibility toggle and copy button in edit modal. Masked values are never written back to config

### Changed

- **Provider names decoupled from API standard types**: Provider names are now user-defined strings (e.g. `"my-openai"`, `"OpenRouter_anthropic"`) instead of being constrained to the 4 standard type identifiers. A separate `type` field specifies the API standard (`openai_chat`, `openai_responses`, `anthropic`, `google`)
- Extracted `write_config()` to `config.py` for shared use by CLI and admin panel

## v0.4.2 — 2026-04-11

### Changed

- **`ReasoningConfig.enabled` replaced with `mode` field**: The boolean `enabled` field has been replaced by `mode: Literal["auto", "enabled", "disabled"]`. This aligns the IR more closely with provider semantics (Anthropic's three-way `thinking.type`, OpenAI Responses' `reasoning.type`). Omitting `mode` retains the previous "provider default" behavior. The `effort` field now lives directly in `ReasoningConfig` rather than being nested

### Fixed

- **Responses API `developer` role mapping**: The OpenAI Responses API uses `role: "developer"` (equivalent to Chat's `"system"`). Previously this role was passed through to IR unchanged, causing validation failures. Now correctly mapped to IR `"system"` during Provider→IR conversion
- **Google GenAI `additionalProperties` rejection**: Google's function_declarations API rejects the `additionalProperties` JSON Schema keyword. Added `extra_strip_keys` parameter to `sanitize_schema()` so providers can strip provider-specific unsupported keywords. Google tool_ops now strips `additionalProperties` recursively from nested schemas
- **Google GenAI `prompt_tokens_details` format mismatch**: Google returns modality token details as `list[ModalityTokenCount]` (e.g. `[{"modality": "TEXT", "token_count": 42}]`) but IR expects `dict[str, int]` (e.g. `{"text_tokens": 42}`). Added bidirectional conversion helpers `_modality_list_to_dict()` and `_dict_to_modality_list()`. Handles both SDK (`token_count`) and REST API (`tokenCount`) field names
- **Cross-format tool call ID prefix mapping**: The Responses API enforces `fc_` prefix on tool call IDs, but Chat uses `call_` and Anthropic uses `toolu_`. Added automatic prefix mapping during Responses conversion to prevent validation failures in cross-format scenarios
- **Adaptive thinking fallback**: When converting IR reasoning config to Anthropic format, `mode: "enabled"` without `budget_tokens` now correctly falls back to `{"type": "adaptive"}` with a warning, instead of producing an invalid `{"type": "enabled"}` without the required `budget_tokens`

## v0.4.1 — 2026-04-10

### Added

- **`force_conversion` parameter for `convert()`**: New `force_conversion: bool = False` keyword-only parameter. When `True`, the full source→IR→target pipeline runs even when source and target providers match, ensuring parameter normalization (e.g. `max_tokens` → `max_completion_tokens` for OpenAI Chat). Default `False` preserves existing passthrough behavior

### Fixed

- **Vendored `validate.py` updated from zerodep v0.4.1**: Applied pyupgrade fixes — `Callable` imported from `collections.abc` instead of `typing` (UP035), `@functools.cache` replaces `@functools.lru_cache(maxsize=None)` (UP033)
- Removed unused `sys` import in benchmark script
- Applied `ruff format` to benchmark scripts

### Changed

- Removed incorrect "Related Projects" section from README — LLM-Rosetta is an independent project, not part of the ToolRegistry ecosystem

## v0.4.0 — 2026-04-09

### Added

- **Metadata preservation for lossless A→IR→A round-trip** (Issue [#60](https://github.com/Oaklight/llm-rosetta/issues/60), PR [#119](https://github.com/Oaklight/llm-rosetta/pull/119)): New `MetadataMode` (`"strip"` / `"preserve"`) option in `ConversionContext` that captures provider-specific fields during `from_provider` and re-injects them during `to_provider`, enabling lossless round-trip conversion. Helper methods on `ConversionContext`: `store_request_echo()`, `store_response_extras()`, `store_output_items_meta()`, `get_echo_fields()`, `get_output_items_meta()`. Per-provider coverage:
    - **OpenAI Responses**: captures/restores 28+ echo fields (temperature, tools, reasoning, truncation, etc.), per-output-item metadata (id, status, annotations, logprobs), `RESPONSES_REQUIRED_DEFAULTS` dict for spec-required fields with sensible defaults, `sequence_number` on all SSE events
    - **Anthropic**: preserves `stop_sequence`, `container`, citations, and OpenRouter extension usage fields
    - **OpenAI Chat**: now re-emits `refusal` and `annotations` fields in `response_to_provider` (previously dropped)
    - **Google GenAI**: preserves `promptTokensDetails` and `cachedContentTokenCount` in usage metadata
    - **Gateway**: automatically enables preserve mode for both streaming and non-streaming paths; bridges metadata between `from_ctx` and `to_ctx` during streaming

### Fixed

- **Open Responses spec compliance for streaming and non-streaming**: Added required fields to all SSE events (`item_id`, `logprobs`, `annotations`, `status`, `sequence_number`, `output_index`, `content_index`), usage detail breakdowns (`output_tokens_details`, `input_tokens_details`), message item IDs and status for non-streaming output items, `function_call` status field in tool_ops, `service_tier` default to `"default"` (string, not null per spec), `completed_at` in required defaults, `created_at` fallback to current time when not provided, normalized echoed tools with `strict: null`, and metadata bridging from `from_ctx` to `to_ctx` in gateway streaming. All 6 Open Responses compliance tests now pass (schema + semantic)

## v0.3.1 — 2026-04-07

### Fixed

- **`service_tier: None` and `system_fingerprint: None` causing validation errors** (PR [#118](https://github.com/Oaklight/llm-rosetta/pull/118)): OpenAI upstream returns these fields as `null`, but the existence check (`if "key" in dict`) passed and assigned `None` to IR's `NotRequired[str]` field. Changed to value-not-None check in both OpenAI Chat and OpenAI Responses converters. Discovered via [Oaklight/argo-proxy#99](https://github.com/Oaklight/argo-proxy/issues/99)
- **Base `StreamContext` missing provider-specific attributes in Responses streaming** (PR [#118](https://github.com/Oaklight/llm-rosetta/pull/118)): When a gateway passes a base `StreamContext` to `OpenAIResponsesConverter.stream_response_to_provider()`, the method accesses `accumulated_text`, `output_item_emitted`, etc. that only exist on `OpenAIResponsesStreamContext`. Added auto-upgrade via `from_base()` classmethod with metadata caching to preserve state across calls

## v0.3.0 — 2026-04-07

### Added

- **Multimodal tool result support across all 4 converters** (Issue [#92](https://github.com/Oaklight/llm-rosetta/issues/92), PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): Tools can now return multimodal content (text + images + files) as `ToolResultPart.result`. Three providers (Anthropic, OpenAI Responses, Google GenAI) support this natively; content blocks are converted through each provider's `content_ops` layer. See provider support matrix below
- **Lossless multimodal tool result roundtrip for OpenAI Chat** (Issue [#92](https://github.com/Oaklight/llm-rosetta/issues/92), PR [#108](https://github.com/Oaklight/llm-rosetta/pull/108)): OpenAI Chat Completions only accepts `content: string` for tool messages. Implements a dual encoding strategy — tool message keeps `json.dumps(result)` as data fallback, plus a synthetic user message carries visual content (`image_url` parts) wrapped in `<tool-content call-id="...">` XML tags. Unpacking recovers multimodal structure from the synthetic message (preferred) or falls back to JSON parsing if the synthetic message was trimmed by agent frameworks
- **`extract_all_text()` helper function** (PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): Extracts text from both `TextPart` and `ReasoningPart` content — useful for thinking models (e.g. gemini-2.5-flash) that may place answers in reasoning parts rather than text parts
- **`generate_chart` example tool** (PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): New multimodal tool in `examples/tools.py` returning `[TextPart, ImagePart]` with inline base64 PNG, plus `multimodal_tools_spec` combining all 3 example tools
- **Multimodal integration tests across all 4 provider SDKs** (PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): Two new test scenarios per provider — (A) tool returning multimodal content (text + image), (B) image input combined with tool calls. All 30 tests pass against official APIs: OpenAI Chat 9/9, OpenAI Responses 6/6, Anthropic 8/8, Google GenAI 7/7
- **Runtime IR validation via vendored zero-dependency validator** (Issue [#91](https://github.com/Oaklight/llm-rosetta/issues/91)): `validate_ir_request()`, `validate_ir_response()`, and `validate_ir_messages()` utilities validate IR structures against their TypedDict definitions at runtime. All 4 converters now validate output in `request_from_provider()` and `response_from_provider()`. Replaces manual `BaseMessageOps.validate_messages`. Includes Python <3.11 compatibility for `typing_extensions.TypedDict`
- **Constants validation tests**: 39 new tests across 4 `test_constants.py` files verifying that all reason mapping values are valid IR finish reasons, mapping coverage is complete, event type constants are well-formed, and ID generation produces correct formats
- **Finish reason mapping test coverage**: 38 tests validating reason mapping correctness as a safety net for the constants refactoring
- **`ConversionContext` base class for conversion pipelines** (Issue [#106](https://github.com/Oaklight/llm-rosetta/issues/106), PR [#111](https://github.com/Oaklight/llm-rosetta/pull/111)): New `ConversionContext` dataclass with `warnings: list[str]`, `options: dict[str, Any]`, and `metadata: dict[str, Any]` — a structured context container for non-streaming conversions. New `BaseConverter.create_conversion_context(**options)` factory method mirrors the existing `create_stream_context()`. All 6 non-streaming `BaseConverter` methods now accept an optional `context: ConversionContext` keyword parameter; converter implementations sync warnings to `context.warnings`. Gateway proxy creates a shared context per request and passes it through the full source→IR→target→response pipeline

### Fixed

- **Contextual error messages for tool conversion failures** (Issue [#85](https://github.com/Oaklight/llm-rosetta/issues/85), PR [#110](https://github.com/Oaklight/llm-rosetta/pull/110)): When `p_tool_definition_to_ir()` fails on a malformed or unsupported tool definition, the `ValueError` now includes `type=` and `name=` context so users can identify which tool caused the issue. Applied to all 4 converters (OpenAI Chat, OpenAI Responses, Anthropic, Google GenAI) with unit tests
- **OpenAI Responses `tool_choice` format** (PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): Was using Chat Completions format (`{"type": "function", "function": {"name": "..."}}`); now uses Responses format (`{"type": "function", "name": "..."}`)
- **OpenAI Responses tool call ID round-trip** (PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): Responses API uses `fc_` prefix IDs while IR uses `call_` prefix. The Responses `id` is now preserved in `provider_metadata` separately from `call_id`, enabling lossless round-trip conversion
- **OpenAI Responses reasoning item round-trip** (PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): Reasoning models (e.g. gpt-5-nano) emit reasoning items with `id` (rs_ prefix), structured `summary` arrays, and `encrypted_content`. These are now preserved through `provider_metadata` for lossless round-trip — fixes 400 errors when reasoning items were sent back without their original `id`
- **IR validation accepts `None` for optional response fields** (PR [#109](https://github.com/Oaklight/llm-rosetta/pull/109)): `logprobs` and `system_fingerprint` in `IRResponse` now accept `None` values (previously only accepted missing keys)
- **OpenAI Responses `content_filter` finish reason mapped to wrong status** (Issue [#90](https://github.com/Oaklight/llm-rosetta/issues/90)): `content_filter` was incorrectly mapped to `"completed"` status in `response_to_provider` and `stream_response_to_provider`. Now correctly maps to `"incomplete"` status with `incomplete_details.reason = "content_filter"`
- **Anthropic streaming missing `refusal` reason mapping**: The streaming `reason_map` was missing the `refusal` entry present in the non-streaming path, causing Anthropic refusal stop reasons to be silently dropped during streaming. Fixed as a side effect of the constants extraction (Issue [#64](https://github.com/Oaklight/llm-rosetta/issues/64)) — both paths now share the same `ANTHROPIC_REASON_FROM_PROVIDER` dict

### Changed

- **`ReasoningConfig.effort` expanded to 5-level enum** (Issue [#100](https://github.com/Oaklight/llm-rosetta/issues/100)): Effort levels now include `"minimal"`, `"low"`, `"medium"`, `"high"`, `"max"`. Provider-specific mappings: Anthropic maps to `thinking.type="adaptive"` with `thinking.effort`; OpenAI Chat/Responses clamp `"minimal"`→`"low"` and `"max"`→`"high"` (with warnings); Google GenAI maps to `thinking_config.thinking_level`
- **`ReasoningConfig.type` replaced with `ReasoningConfig.enabled`** (Issue [#70](https://github.com/Oaklight/llm-rosetta/issues/70)): The `type: Literal["enabled", "disabled"]` field is replaced with `enabled: bool` to avoid shadowing the Python built-in `type` and provide a more natural API
- **Merged duplicate IR concepts** (Issue [#69](https://github.com/Oaklight/llm-rosetta/issues/69)): Removed `candidate_count` from `GenerationConfig` — use `n` instead (Google GenAI converter maps `n` ↔ `candidate_count` internally). Unified `system_instruction` type from `str | list[dict]` to `str`
- **Normalized `ImagePart`, `FilePart`, `AudioPart` to canonical forms** (Issue [#68](https://github.com/Oaklight/llm-rosetta/issues/68)): Each part now has exactly two canonical forms — URL reference + structured inline data (e.g. `image_data`) — plus a unified `provider_ref: dict[str, Any]` for provider-specific references. Removed redundant top-level `data`/`media_type` fields and replaced `file_id`/`audio_id` with `provider_ref`
- **IR type fields changed from `Iterable` to `list`; function parameters to `Sequence`** (Issue [#67](https://github.com/Oaklight/llm-rosetta/issues/67)): TypedDict fields now use `list` for indexable, serialization-friendly semantics; function parameters use `Sequence` (covariant, read-only). Also fixes a latent generator-consumption bug in `strip_orphaned_tool_config`
- **`StreamContext` now inherits from `ConversionContext`** (Issue [#106](https://github.com/Oaklight/llm-rosetta/issues/106), PR [#111](https://github.com/Oaklight/llm-rosetta/pull/111)): `StreamContext` is a subclass of `ConversionContext` (IS-A relationship), unifying the context model for streaming and non-streaming paths. File renamed: `base/stream_context.py` → `base/context.py`
- **`StreamContext` converted to dataclass with provider subclass** (Issue [#65](https://github.com/Oaklight/llm-rosetta/issues/65)): `StreamContext` is now a `@dataclass` with typed fields (eliminates defensive `getattr`/`hasattr` patterns). OpenAI Responses-specific state extracted into `OpenAIResponsesStreamContext` subclass. New `BaseConverter.create_stream_context()` factory method

### Refactored

- **Warnings single-source convergence** (Issue [#113](https://github.com/Oaklight/llm-rosetta/issues/113), PR [#115](https://github.com/Oaklight/llm-rosetta/pull/115)): All 4 converter `request_to_provider` methods now use `ConversionContext` as the single accumulation point for warnings. Eliminates the dual-write pattern where warnings were written to both a local list and `context.warnings`. The returned warnings list IS the same object as `context.warnings` — no duplication possible
- **`ProviderMetadataStore` replaces global metadata cache** (Issue [#112](https://github.com/Oaklight/llm-rosetta/issues/112), PR [#117](https://github.com/Oaklight/llm-rosetta/pull/117)): The module-level `_provider_metadata_cache` dict in `proxy.py` is replaced with `ProviderMetadataStore` — a class with TTL-based expiration (30 min), max-size eviction (10k entries), and explicit lifecycle management. The store is created per-app in `create_app()` and passed via `app.state`, eliminating implicit global mutation. `close_clients()` renamed to `close_resources()` to also clear the store on shutdown
- **Shrink public API export surface** (Issue [#114](https://github.com/Oaklight/llm-rosetta/issues/114), PR [#116](https://github.com/Oaklight/llm-rosetta/pull/116)): Reduced `__all__` exports across converter packages to only the primary converter class, removing internal implementation details (`*MessageOps`, `*ContentOps`, `*ConfigOps`, `*ToolOps`, `*Constants`) from the public API. Internal modules remain importable for advanced use but are no longer promoted as public surface
- **Extracted stream event handlers from monolithic methods** (Issue [#63](https://github.com/Oaklight/llm-rosetta/issues/63)): Replaced 8 monolithic `if`/`elif` stream methods (~1,781 lines) across all 4 converters with individual handler methods dispatched via class-level handler tables. Public API unchanged
- **Extracted shared utility functions in OpenAI Responses converter** (Issue [#66](https://github.com/Oaklight/llm-rosetta/issues/66)): `resolve_call_id()` and `build_message_preamble_events()` extracted from `converter.py` into `utils.py` with dedicated unit tests
- **Extracted per-provider constants for reason mappings and magic values** (Issue [#64](https://github.com/Oaklight/llm-rosetta/issues/64)): Inline reason mapping dicts, SSE event type string literals, status-to-reason conditional logic, and ID generation patterns across all 4 converters are now centralized in per-provider `_constants.py` modules. Includes `AnthropicEventType` and `ResponsesEventType` classes, `REASON_FROM_PROVIDER` / `REASON_TO_PROVIDER` dicts, and `generate_tool_call_id()` / `generate_message_id()` helpers

## v0.2.6 — 2026-03-29

### Fixed

- **Chat Completions tool message ordering after Responses API conversion** *([@caidao22](https://github.com/caidao22))*: Codex CLI interleaves `function_call_output` with other items (e.g. user warnings) in Responses API format — valid there since items match by `call_id`. But after IR → Chat Completions conversion, the interleaved messages break the OpenAI Chat API constraint that `role: "tool"` messages must immediately follow their `assistant` `tool_calls`, causing upstream 400 errors. Added `_reorder_tool_messages()` post-processing in `OpenAIChatMessageOps.ir_messages_to_p()` that groups tool responses back to their corresponding assistant messages
- **Orphaned `tool_choice`/`tool_config` stripped when no tools defined** *([@caidao22](https://github.com/caidao22))*: Codex context compaction can drop all tool definitions while keeping `tool_choice` (e.g. `"auto"`), causing upstream APIs to reject with *"tool_choice is set but no tools are provided"*. Added `strip_orphaned_tool_config()` in all four converters — part of the same Codex compaction fix family as `fix_orphaned_tool_calls_ir` (orphaned tool_call/result pairing) and `_reorder_tool_messages` (tool message ordering). Also extended `fix_orphaned_tool_calls_ir` to Google GenAI converter for completeness (Issue [#87](https://github.com/Oaklight/llm-rosetta/issues/87))
- **Stream event ordering**: `UsageEvent` is now emitted before `FinishEvent` in all four provider converters (OpenAI Chat, OpenAI Responses, Anthropic, Google GenAI). Previously `FinishEvent` was processed first, causing `response.completed` to carry `output_tokens=0` — downstream consumers (e.g. Codex token tracking) saw stale usage data. For cross-chunk scenarios (OpenAI Chat sends `finish_reason` and `usage` in separate chunks), `FinishEvent` now defers `response.completed` to `StreamEndEvent` which merges any pending usage
- **Parallel tool calls merged into one in Anthropic/Google → Chat streaming**: Anthropic and Google GenAI `stream_response_from_provider` emitted `ToolCallStartEvent` and `ToolCallDeltaEvent` without `tool_call_index`. When routing to Chat Completions, all parallel tool calls defaulted to index 0, causing the client SDK to merge them into a single call. Anthropic now derives `tool_call_index` from `context._tool_call_order` position; Google computes it from registration order in context (#88, #89)
- **Missing `id` field on Responses `function_call` output**: Non-streaming `response_to_provider` was missing the `id` field on `function_call` output items. Streaming used a synthetic `fc_` prefix that could leak into IR via `p_tool_call_to_ir` fallback path. Unified both paths to use `call_id` directly as `id` (no prefix)
- **Responses streaming `item_id` and empty `tool_call_id` resolution** *([@caidao22](https://github.com/caidao22))*: Added `item_id` tracking to `StreamContext` (`tool_call_item_id_map`, bidirectional mapping). Responses `stream_response_to_provider` now emits `item.id` on `output_item.added` and `item_id` (not `call_id`) on `function_call_arguments.delta/done` events. Defense-in-depth: resolves empty `tool_call_id` by `tool_call_index` via context (Issue [#86](https://github.com/Oaklight/llm-rosetta/issues/86))
- **Non-function tool names mangled with type prefix** *([@caidao22](https://github.com/caidao22))*: Non-function IR tool definitions (e.g. `type="custom"`, `name="apply_patch"`) were converted with a type prefix (`custom_apply_patch`), breaking tool_call matching since the client expects the original name. Both OpenAI Chat and Responses converters now use `ir_tool["name"]` directly (Issue [#84](https://github.com/Oaklight/llm-rosetta/issues/84))

## v0.2.5 — 2026-03-23

### Fixed

- **Anthropic `input_schema` missing `type` for parameterless tools**: MCP tools with no parameters produce `input_schema: {}`, but Anthropic requires `"type"` to be present. Now defaults to `{"type": "object"}` when the schema dict lacks a `type` field — fixes `tools.0.custom.input_schema.type: Field required` errors when routing Google GenAI or OpenAI Responses tool calls to Anthropic upstream
- **Google GenAI camelCase field handling across the full converter stack**: Gemini CLI and the Google REST API use camelCase (`inlineData`, `fileData`, `mimeType`, `fileUri`, `functionCall`, `functionResponse`, `finishReason`, `usageMetadata`, `responseMimeType`, `responseSchema`, `thinkingConfig`, `maxOutputTokens`, `stopSequences`, etc.), but the converter only accepted snake_case. All P→IR methods in content_ops, config_ops, tool_ops, message_ops, and converter now accept both conventions; all IR→P methods now output camelCase for REST API compatibility
- **Image/audio/file data lost during Google→IR conversion**: `p_part_to_ir` checked for `inline_data` (snake_case) but Gemini CLI sends `inlineData` (camelCase) — binary content was silently dropped with a `不支持的Part类型` warning. Fixed by normalizing camelCase keys at the dispatch entry point
- **Cross-format image conversion failure (Google → OpenAI/Anthropic)**: Google's `p_image_to_ir` produces `ImagePart` with top-level `data` + `media_type` fields, but OpenAI Chat, Anthropic, and OpenAI Responses `ir_image_to_p` only checked `image_url` and nested `image_data` — threw `ValueError`. All three target converters now handle top-level fields as a fallback path (Issue [#68](https://github.com/Oaklight/llm-rosetta/issues/68))
- **Google GenAI tool_call_id reconciliation**: Google `functionCall` has no ID field, so UUIDs are generated during P→IR. But Gemini CLI assigns its own IDs to `functionResponse` (format: `name_timestamp_index`), creating a mismatch. New `_reconcile_tool_call_ids` method matches tool results to tool calls by function name, fixing orphaned tool_call errors
- **tool_call_id exceeds OpenAI 40-character limit**: Generated IDs used `call_{name}_{8hex}` format — MCP tool names like `mcp_toolregistry-hub-server_datetime-now` produced 54-char IDs. Shortened to `call_{24hex}` (fixed 29 chars)
- **Google→IR role mapping for tool results**: `functionResponse` parts produced `role: "user"` IR messages, so `fix_orphaned_tool_calls_ir` (which checks `role: "tool"`) couldn't detect them. Now separates `functionResponse` into `role: "tool"` messages with explicit `"tool": "user"` in `_IR_TO_GOOGLE_ROLE`
- **Mixed content message ordering**: When a Google message contains both `functionResponse` and `inlineData`, the content parts were emitted before tool results, breaking OpenAI's required `assistant(tool_calls) → tool(response)` ordering. Tool results now precede content parts in the split
- **Google built-in tools (googleSearch, codeExecution)**: `p_tool_definition_to_ir` now returns `None` for tool entries without a `name` field; converter skips them instead of producing empty `function.name` errors
- **Gateway: Starlette `on_shutdown` deprecation**: Replaced deprecated `on_shutdown` parameter with `lifespan` async context manager — fixes compatibility with Starlette 0.38+ which removed `on_shutdown`/`on_startup`

### Added

- **StreamContext**: `get_tool_call_args()` and `get_pending_tool_calls()` methods for querying accumulated tool call state during streaming

### Changed

- **`BaseToolOps.p_tool_definition_to_ir` return type**: Now `ToolDefinition | list[ToolDefinition] | None` to support unconvertible tool entries

### Added (Documentation)

- **Provider & CLI Compatibility Matrix**: New guide page documenting real-world issues found during live integration testing with Gemini CLI, Claude Code, and OpenCode through format-converting proxies

## v0.2.4 — 2026-03-22

### Added

- **`fix_orphaned_tool_calls()` utilities**: Public functions in `converters/openai_chat/tool_ops.py`, `converters/openai_responses/tool_ops.py`, and `converters/anthropic/tool_ops.py` that detect mismatched tool calls/results and fix them bidirectionally — injecting synthetic placeholder results for orphaned calls **and** removing orphaned results without matching calls. OpenAI (Chat & Responses) and Anthropic strictly require this pairing (return 400 otherwise); only Google Gemini is lenient. Automatically applied at the IR level during `request_to_provider()` for all strict-pairing converters; emits `WARNING`-level log when orphaned tool calls or results are detected (#82, #84)

### Fixed

- **Anthropic→IR role normalization for `tool_result` messages**: Anthropic places `tool_result` blocks in `role: "user"` messages, but IR uses `role: "tool"` (like OpenAI). The Anthropic converter now normalizes pure `tool_result` user messages to `role: "tool"`, and splits mixed `tool_result` + text messages into separate `role: "tool"` and `role: "user"` IR messages. This fixes `fix_orphaned_tool_calls_ir()` failing to detect answered tool calls in cross-format conversions (e.g. Anthropic → OpenAI Chat) (Issue [#84](https://github.com/Oaklight/llm-rosetta/issues/84))
- **OpenAI Responses→IR role normalization for `function_call_output` items**: `function_call_output` and `mcp_call_output` items were grouped into `role: "user"` IR messages, but IR uses `role: "tool"` for tool results. The Responses converter now groups these items into `role: "tool"` messages, fixing `fix_orphaned_tool_calls_ir()` failing to detect answered tool calls when converting Responses → other formats (e.g. Responses → OpenAI Chat) (Issue [#84](https://github.com/Oaklight/llm-rosetta/issues/84))

### Added (Documentation)

- **Provider Dialect Differences guide**: New section in the Converters guide (EN + ZH) documenting tool schema sanitization, orphaned tool call handling, and Google camelCase/snake_case differences

## v0.2.3 — 2026-03-22

### Fixed

- **Tool schema sanitization applied to all converters**: `_sanitize_schema()` was previously only called in the OpenAI Chat converter. Google GenAI, OpenAI Responses, and Anthropic converters now also sanitize tool parameter schemas before sending to upstream, preventing rejections from strict endpoints like Vertex AI (Issue [#80](https://github.com/Oaklight/llm-rosetta/issues/80))
- **Non-standard `ref` and `$schema` keywords stripped**: OpenCode's built-in tools use a bare `ref` field (without `$` prefix) and `$schema` at the top level, both rejected by Vertex AI. Added to the unsupported keywords blocklist (Issue [#80](https://github.com/Oaklight/llm-rosetta/issues/80))
- **`$ref`/`$defs` resolved by inlining**: JSON Schema `$ref` references are now resolved by inlining the referenced definition from `$defs`/`definitions`, and both keys are removed from the output. Supports nested and chained references (Issue [#80](https://github.com/Oaklight/llm-rosetta/issues/80))
- **Streaming tool call arguments not accumulated**: OpenAI Chat, Anthropic, and Google GenAI converters registered tool calls in `StreamContext` but never called `append_tool_call_args()` to accumulate argument deltas during streaming. This caused tool call arguments to arrive empty at upstream (e.g., MCP tools returning `'query' is a required property`). Only the OpenAI Responses converter was correct (Issue [#81](https://github.com/Oaklight/llm-rosetta/issues/81))
- **OpenAI Chat streaming tool call ID resolution**: Delta-only chunks (carrying `index` but no `id`) produced an empty-string `tool_call_id`. Now resolves the effective ID from `StreamContext._tool_call_order` using the chunk index (Issue [#81](https://github.com/Oaklight/llm-rosetta/issues/81))

### Changed

- **`sanitize_schema` extracted to `converters/base/tools.py`**: The schema sanitization utility (previously `_sanitize_schema` private to `openai_chat/tool_ops.py`) is now a public shared function in `converters/base/tools.py`, exported via `converters.base`. All 4 converter `tool_ops.py` files import from the shared location instead of cross-importing from `openai_chat` (Issue [#66](https://github.com/Oaklight/llm-rosetta/issues/66))

## v0.2.2 — 2026-03-22

### Fixed

- **Missing `content_block_stop` in Anthropic SSE output**: When converting OpenAI Chat streaming responses to Anthropic SSE format, `content_block_stop` events were not emitted before `message_delta`, causing Claude Code to silently discard response content. The Anthropic converter now emits `content_block_stop` for any open content block when processing a `FinishEvent` (Issue [#77](https://github.com/Oaklight/llm-rosetta/issues/77))
- **Upstream preflight chunk misinterpreted as stream end**: Argo API sends a preflight chunk with `choices: []` and empty `id`/`model` before actual content. The OpenAI Chat converter now only treats empty-choices chunks as stream-end after the stream has actually started (`context.is_started` guard) (Issue [#77](https://github.com/Oaklight/llm-rosetta/issues/77))

## v0.2.1 — 2026-03-20

### Added

- **Gateway request/response body logging**: configurable debug logging with colorized output, body sanitization and truncation — enable via config (`"debug": {"verbose": true, "log_bodies": true}`), env vars (`LLM_ROSETTA_VERBOSE`, `LLM_ROSETTA_LOG_BODIES`), or `--verbose` CLI flag
- **Google `output_format="rest"` for `request_to_provider()`**: pass `output_format="rest"` to get a REST API–ready request body with `tools`/`tool_config` at top level and generation params wrapped in `generationConfig` — eliminates the need for manual SDK→REST fixups

### Changed

- **Gateway modularization**: split `app.py` (1057 lines) into `proxy.py` (proxy engine, SSE handling, upstream requests), `cli.py` (CLI entry point, argparse, subcommands), and a slimmed `app.py` (route handlers, app factory, ~210 lines)
- **Moved Google REST body fixup to core**: `_fixup_google_body()` logic moved from `gateway/proxy.py` into `GoogleGenAIConverter._to_rest_body()`, removing duplicated SDK→REST transforms from the gateway and all 6 REST examples

### Fixed

- OpenAI Responses streaming: added missing `id`/`object`/`model` fields to `response.completed`, `output_index`/`content_index` to text delta events, and proper lifecycle events (`output_item.added`, `content_part.added`, `content_part.done`, `output_item.done`) (Issue [#56](https://github.com/Oaklight/llm-rosetta/issues/56))
- OpenAI Chat streaming: `tool_calls` entries now always include the required `index` field, defaulting to `0` when not explicitly provided by the upstream IR event (Issue [#57](https://github.com/Oaklight/llm-rosetta/issues/57))
- OpenAI Chat streaming: usage-only chunk now includes `"choices": []` to satisfy clients that validate every `chat.completion.chunk` must contain a `choices` array (Issue [#55](https://github.com/Oaklight/llm-rosetta/issues/55))
- `stream_options` (Chat Completions-only field) no longer leaks into OpenAI Responses API requests — the Responses converter's `ir_stream_config_to_p()` was incorrectly emitting `stream_options`, causing upstream rejection when Chat-format clients (Kilo, OpenCode) were proxied to the Responses API (Issue [#58](https://github.com/Oaklight/llm-rosetta/issues/58))
- Google GenAI converter now handles tools and tool_config in REST-format requests (top-level fields) in addition to SDK format (`config.tools`) — previously only SDK format was recognized, silently stripping tool definitions from gateway-proxied requests (Issue [#59](https://github.com/Oaklight/llm-rosetta/issues/59))
- Google camelCase `functionDeclarations` not parsed: `p_tool_definition_to_ir()` now handles both `functionDeclarations` (camelCase/REST) and `function_declarations` (snake_case/SDK), and extracts all declarations instead of only the first. Also added camelCase support for `functionCallingConfig`/`allowedFunctionNames` and `toolConfig` in request parsing — fixes Gemini CLI tool calling through the gateway (Issue [#61](https://github.com/Oaklight/llm-rosetta/issues/61))
- Google streaming tool calls split into two chunks: `stream_response_to_provider()` now defers `tool_call_start` and emits the complete `function_call` (name + args) in a single chunk on `tool_call_delta`, matching the Google API's native format (Issue [#62](https://github.com/Oaklight/llm-rosetta/issues/62))

## v0.2.0 — 2026-03-18

### Added

- **Standalone API test scripts** (`llm_api_simple_tests/`): 20 test scripts (5 per provider) using official SDKs directly, covering simple query, multi-round chat, image, function calling, and comprehensive scenarios — added as a git submodule from [Oaklight/llm_api_simple_tests](https://github.com/Oaklight/llm_api_simple_tests)
- **LLM-Rosetta Gateway**: REST gateway application for cross-provider HTTP proxying
- CLI entry point (`llm-rosetta-gateway`) and package structure for the gateway
- Gateway config auto-discovery at `./config.jsonc`, `~/.config/llm-rosetta-gateway/config.jsonc`, `~/.llm-rosetta-gateway/config.jsonc`
- `--edit` / `-e` flag to open config file in `$EDITOR` (falls back to nano/vi/vim)
- `--version` / `-V` flag showing current version
- ASCII art startup banner with `--no-banner` to suppress
- `add provider <name>` subcommand for adding provider entries to config (with `--api-key`, `--base-url` flags or interactive prompts; known providers auto-fill defaults)
- `add model <name>` subcommand for adding model routing entries (with `--provider` flag or interactive prompt)
- **Gateway providers module** (`providers.py`): centralized provider definitions with auth-header builders, URL templates, default base URLs, and API key env-var names
- **API key rotation**: round-robin `KeyRing` for comma-separated API keys per provider
- **Proxy support**: global `server.proxy` and per-provider `proxy` config for HTTP/SOCKS proxies; CLI `--proxy` flag overrides config
- Makefile `test-integration` target using `proxychains` (if available) for integration tests
- `init` subcommand to create a template `config.jsonc` at the XDG default location (`~/.config/llm-rosetta-gateway/`)
- **Model listing endpoints**: `GET /v1/models` (compatible with both OpenAI and Anthropic SDKs) and `GET /v1beta/models` (Google GenAI SDK format) — enables `client.models.list()` across all three SDKs (Issue [#54](https://github.com/Oaklight/llm-rosetta/issues/54))

### Changed

- Bumped minimum Python to 3.10+; migrated to stdlib `typing` (removed `typing_extensions`)
- Applied `ruff` formatter across the entire codebase
- Updated Makefile with `lint`, `test`, and `build` targets
- Added `ty` (type checker) configuration
- Configured `ruff` lint rules (`E`, `F`, `UP`) in `pyproject.toml`; ignore `UP007` (Union syntax) and `E501` (line length)
- Modernized typing imports across `src/`, `tests/`, `examples/`, and `scripts/` — replaced `typing.Dict`, `List`, `Tuple`, `Optional`, `Type` with stdlib builtins

### Fixed

- Streaming crash with Anthropic provider when usage tokens are `null` — `TypeError: NoneType + int` in all converters (replaced `.get("*_tokens", 0)` with `.get("*_tokens") or 0`)
- Gateway provider `base_url` validation — fail early with clear error on config typos like `https:example.com` (missing `//`)
- Added `socksio` to gateway dependencies for SOCKS proxy support (`httpx[socks]`)
- Added missing `__init__.py` for `types` package
- Updated `git clone` URL from `llmir` to `llm-rosetta` in documentation
- Resolved all `ty` type checker diagnostics in `src/` (31 → 0):
    - Fixed `is_part_type()` TypeGuard narrowing — replaced with specific type guard functions (`is_text_part`, etc.)
    - Added missing TypedDict fields: `provider_metadata` on `TextPart`/`ReasoningPart`, `file_id` on `ImagePart`/`FilePart`
    - Fixed `IRRequest.messages` type from `Required[Message]` to `Required[Iterable[Message]]`
    - Used `cast()` to bridge `dict[str, Any]` intermediates to TypedDict return types
    - Fixed dict literal type inference conflicts in converter response builders
- Resolved all `ty` type checker diagnostics in `tests/` (1506 → 0):
    - Added `cast()` wrappers on dict literals passed to functions expecting TypedDict parameters (`GenerationConfig`, `IRRequest`, `IRResponse`, `ToolDefinition`, `ToolChoice`, etc.)
    - Narrowed `Message | ExtensionItem` union results with `cast(list[Any], ...)` or `cast(Message, ...)`
    - Converted `Iterable` content fields to `list` for subscript and `len()` access
    - Added `assert ... is not None` guards before subscripting optional return types
    - Fixed `FinishReason` from bare string to TypedDict form `{"reason": "stop"}`
    - Fixed `IRResponse.object` literal from `"chat.completion"` to `"response"`
- Resolved all `ruff` lint violations in `src/` and `tests/` (UP035 deprecated imports, F401 unused imports)
- Google `thought_signature` preservation through gateway round-trips — newer Google models require `thoughtSignature` echoed back in function call parts; the gateway now caches `provider_metadata` (including `thought_signature`) keyed by `tool_call_id` and re-injects it on subsequent requests for both streaming and non-streaming modes (Issue [#51](https://github.com/Oaklight/llm-rosetta/issues/51))
- OpenAI Responses converter now handles all 3 `input` formats: bare string (`"input": "hello"`), shorthand list (`[{"role": "user", "content": "hi"}]`), and structured list — previously only the structured format was supported, causing the OpenAI Python SDK's shorthand items to be silently dropped and producing empty IR messages when cross-converting to Anthropic or Google providers

---

## 2026-03-15 — Rebrand to LLM-Rosetta

### Changed

- **Project renamed from LLMIR to LLM-Rosetta** across all code, docs, and configuration
- Python import package name set to `llm_rosetta` (underscore); `pyproject.toml` updated accordingly
- Documentation fully rewritten with Zensical for both English (`docs_en`) and Chinese (`docs_zh`)
- README (EN/ZH) updated with new branding, badges, and `pyproject.toml` metadata

---

## 2026-03-06 — Streaming & StreamContext

### Added

- **`StreamContext`** for stateful stream chunk processing across all 4 providers
- `stream_response_from_provider()` and `stream_response_to_provider()` methods on all converters
- `accumulate_stream_to_assistant_message()` helper function
- Stream abstract methods (`stream_response_to_provider`, `stream_response_from_provider`) added to `BaseConverter`
- 4 new IR stream event types: `StreamStart`, `StreamEnd`, `ContentBlockStart`, `ContentBlockEnd`
- `ReasoningDeltaEvent` and `tool_call_index` field on IR stream types
- Cross-provider streaming examples for all provider pairs (SDK and REST variants)
- Local file cache and retry logic for image downloads in examples

### Changed

- Stream method signatures updated with optional `context` parameter
- Deprecated `from_provider` methods removed; `auto_detect` updated to new API
- Obsolete single-provider example scripts removed (replaced by cross-provider examples)
- `_normalize()` extracted to `BaseConverter` as a shared utility

### Fixed

- camelCase fallback for Google GenAI REST stream/response fields
- Anthropic stream converter: `thinking_delta`, `signature_delta`, `tool_call_id` handling
- OpenAI Chat stream converter: `reasoning_content`, empty string, `tool_call_index` handling
- Missing `__init__.py` for test package discovery
- `from_provider` calls in `google_genai_rest_e2e` integration test

---

## 2026-02-14 — Cross-Provider Examples & Stream Converters

### Added

- **Stream converters** for all 4 providers: OpenAI Chat, Anthropic, Google GenAI, OpenAI Responses
- Stream converter unit tests for all providers
- **6 cross-provider conversation examples** (SDK-based): OpenAI Chat ↔ Anthropic, OpenAI Chat ↔ Google GenAI, OpenAI Chat ↔ OpenAI Responses, Anthropic ↔ Google GenAI, Anthropic ↔ OpenAI Responses, Google GenAI ↔ OpenAI Responses
- Common resources module for cross-provider conversation examples
- Image URL to inline base64 conversion helpers for Google GenAI compatibility
- OpenAI Responses E2E integration tests (REST + SDK)
- Unit tests for OpenAI Responses Ops classes and converter
- Examples README in English and Chinese

### Changed

- **OpenAI Responses converter** restructured to Bottom-Up Ops Pattern
- Post-refactor cleanup: removed deprecated utils and empty directories

### Fixed

- Image URLs converted to inline base64 for Google GenAI provider compatibility

---

## 2026-02-13 — Bottom-Up Ops Architecture

### Added

- **Google GenAI converter** rebuilt with Bottom-Up Ops Pattern
- TypedDict replicas of **OpenAI Responses API** types
- TypedDict replicas of **Google GenAI SDK** types
- Google GenAI REST and SDK E2E integration tests
- Unit tests for `google_genai` converter Ops classes
- Anthropic SDK and REST E2E integration tests
- OpenAI Chat E2E tests split into SDK and REST versions
- **GitHub Actions** CI/CD workflows and Dependabot configuration

### Changed

- **Anthropic converter** redesigned with bottom-up Ops architecture
- Imports updated to use new `google_genai` converter module
- Old `google/` converter and legacy tests removed

---

## 2026-02-12 — Converter Redesign

### Added

- TypedDict replicas of **Anthropic SDK** types
- TypedDict replicas of **OpenAI Chat** types with backward compatibility and tests
- Legacy body converter design preserved as historical reference

### Changed

- **OpenAI Chat converter** redesigned with bottom-up Ops architecture
- Ruff lint errors fixed across entire codebase

---

## 2026-01-06 — Layered Architecture & Documentation

### Added

- English and Chinese documentation structures initialized (`docs_en`, `docs_zh`)
- Comprehensive error handling documentation
- OpenAI Chat Converter integration tests
- Comprehensive mock implementations for `BaseConverter` test class
- File handling functionality in base converter
- Provider-to-IR mapping documentation

### Changed

- Converter base refined with layered abstract template
- All 4 converters restructured with layered architecture (Anthropic, OpenAI Chat, OpenAI Responses, Google GenAI)
- Type annotations updated for IR content/part conversion methods
- IR type system reorganized and enhanced
- English translations added to code comments and docstrings

### Fixed

- Reasoning content field assertion corrected
- File content handling in OpenAI Chat Completions converter

---

## 2026-01-05 — Auto-Detection & Package Maturity

### Added

- **`detect_provider()`** for automatic provider format auto-detection
- **`convert()`** convenience function for one-step format conversion
- `developer` role support in message validation
- Comprehensive validation tests for `BaseConverter`, Anthropic, Google GenAI, and OpenAI converters
- Tool call and tool definition conversion tests
- pytest configuration and `pytest-cov` dependency
- Competitive analysis document

### Changed

- **Package renamed** from `llm-provider-converter` to `llm-rosetta`
- IR format usage standardized across all providers
- Message creation standardized using `Message` class in examples
- Test suite migrated from unittest to pytest
- Common logic extracted into shared utility modules

### Fixed

- Standalone tool calls without current message context in OpenAI Responses converter
- Google GenAI Pydantic model handling reordered for tuple compatibility
- OpenAI content handling logic simplified for single text parts

---

## 2026-01-04 — Examples & Packaging

### Added

- `pyproject.toml` for package configuration
- Multi-turn chat example with tool integration
- Anthropic handover in multi-turn chat example
- Google GenAI function calling in multi-turn chat example

### Changed

- Utility functions moved from converters to IR types module
- OpenAI Chat converter code formatting improved
- Deprecated multi-provider query and weather tool modules removed

---

## 2025-12-24 — Initial Implementation

### Added

- **IR type system**: intermediate representation types for messages, content parts, tools, configs, request/response
- **`BaseConverter`** abstract class for LLM provider conversion
- **`AnthropicConverter`**: bidirectional Anthropic Messages API conversion
- **`OpenAIChatConverter`**: bidirectional OpenAI Chat Completions API conversion
- **`OpenAIResponsesConverter`**: bidirectional OpenAI Responses API conversion
- **`GoogleGenAIConverter`**: bidirectional Google GenAI SDK format conversion
- Comprehensive test suites for all 4 converters
- Package initialization and exports
- Weather tool example with mock data

---

## 2025-12-09 — Research & Design

### Added

- Initial project structure
- LLM provider message typing schemas documentation and comparison
- Provider messages IR design documentation
- MCP support comparison across providers (OpenAI, Anthropic, Google)
- Google GenAI Interactions API type analysis
- Multi-provider query example function
- OpenAI Responses API support in query examples
