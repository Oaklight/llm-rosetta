---
title: "Shim 架构"
---


## 架构

```yaml
name: deepseek--chat_completions
model_type: llm                  # 能力类别
format: chat_completions         # 选择转换器
connection:
  base_url: https://api.deepseek.com
  api_key_env: DEEPSEEK_API_KEY
logo: https://cdn.jsdelivr.net/...
post_ir_transforms:
  - strip_fields("n", "logit_bias", "seed")
pre_ir_transforms: []
```

- **ProviderShim** — 提供方身份信息：名称、模型类型、wire format、默认 URL、API 密钥环境变量、Logo，以及转换规则。
- **Transforms** — 纯 `dict → dict` 函数，在转换器前后执行。`post_ir_transforms` 把输出请求调整成提供方的方言；`pre_ir_transforms` 把输入响应归一化回标准格式。

!!! note "0.13 的旧写法已移除"
    对于 `base`、`to_transforms`、`from_transforms` 以及扁平的连接与工具关键字（`default_base_url`、`default_api_key_env`、`models_path`、`default_path`、`model_id_field`、`supports_custom_tools`、`max_tool_description_length`、`tool_search_mode`、`multimodal_tool_result`），`ProviderShim(...)` 会抛出 `TypeError` 并写出替代写法。声明了 `base:` 或扁平连接/工具键的 `provider.yaml`，以及导出 `to_transforms` 或 `from_transforms` 的 `transforms.py`，在加载时同样被拒绝。参见 [迁移到 0.14](migrating-to-0.14/#removed-shim-declarations)。

### 声明式提供方目录 { #declarative-provider-directory }

内置 shim 以目录结构定义在 `shims/builtin/` 下。所有服务方共用同一种形状，下面的三条规则
就是 loader 接受的形状。

```text
<vendor>/
  provider.yaml            # 服务方清单，永远不是叶子
  auth.py                  # 可选：服务方的凭据交换
  quota.py                 # 可选：该服务方各类共用的探针
  <lane>/                  # 可选：同一服务方的多个具名实例
    <type>/                # llm | embeddings | rerank | decisions
      <format>/            # 仅当该类型下有多条 lane
        provider.yaml
```

1. **只有存在多个具名实例的服务方才有 lane 层** —— ALCF 的集群（`alcf/metis/`、
   `alcf/minerva/`）。loader 会递归进入既不是类型目录、也不是叶子的目录，最多三层，
   仍然跳过以 `_` 或 `.` 开头的名字。
2. **`<type>/` 永远存在**，按端点的拼写命名：`llm/`、`embeddings/`、`rerank/`、
   `decisions/`。loader 会把目录名与 shim 的 `model_type:` 对照，放错类型的 shim 会被
   拒绝。类别名与目录拼写一致（`embeddings`）；已退役的 `embedding` 拼写在
   `model_type:` 与按类型段名中会被拒绝，错误信息会写出替代名称。
3. **`<format>/` 仅当该类型下有多条 lane 时才出现。** chat 服务方通常会提供多种方言，
   因此保留格式层；某类型只有一条 lane 的服务方把 `provider.yaml` 直接放在类型目录里 ——
   `anthropic/llm/provider.yaml`。加第二条 lane 时，第一条会下沉到它自己的格式目录，
   这正是 `llm-rosetta ext migrate` 做的事。

内置树按这个形状排列：

```text
packages/llm-rosetta/src/llm_rosetta/shims/builtin/
  __init__.py
  anthropic/
    llm/provider.yaml        # 单条 lane：类型目录直接放叶子
  deepseek/
    provider.yaml            # 服务方清单：共用的凭据
    quota.py                 # 服务方级探针，该服务方各类共用
    llm/
      chat_completions/      # provider.yaml + transforms.py
      open_responses/        # provider.yaml + transforms.py
  openai/
    provider.yaml            # 服务方清单：共用的凭据
    llm/
      chat_completions/      # provider.yaml + transforms.py
      open_responses/        # provider.yaml + transforms.py
    embeddings/provider.yaml
    decisions/provider.yaml
```

**文件规则。** gateway 只读四个名字，别的一概不读：shim 目录内的 `provider.yaml`、
`auth.py`、`quota.py` 和 `transforms.py`。树里其余文件都只属于
该包，永远不会被导入 —— 包为自己的导入保留 `__init__.py` 没有问题，它不会被读取。
`auth.py` 与 `quota.py` 以扁平模块执行，因此必须自包含；`transforms.py` 可以使用相对导入。

**先检查，再迁移。** 对扩展来说，`llm-rosetta ext check <文件夹>` 报告 loader 会读错的树 —— 叶子不在规范路径上、把服务方目录当叶子用、类型目录同时混有叶子层和格式层、文件不在允许清单内 —— 并以非零退出。`llm-rosetta ext migrate <文件夹>` 打印让它归位的移动，加 `--write` 才执行；它只移动目录，不重写相对导入，那部分由扩展自己的测试兜住。`llm-rosetta ext new` 用同一份模板生成骨架，`scripts/dev/new_shim.py` 为内置 shim 生成骨架。完整约定与占位符清单见 `llm_rosetta/authoring/_shim_template/README_zh.md`；参见[添加扩展](../contributing/adding-an-extension/)。

每个叶子目录包含：

- **`provider.yaml`**（必需）—— 声明 `name`、`model_type`、`format`、连接设置（`connection.base_url`、`connection.api_key_env`、`connection.auth_header`、`connection.keyless`、`connection.models_path`、`connection.default_path`、`connection.token_command`，以及上游不是 HTTP 的通道所需的 `connection.transport`、`connection.acp_argv` 与可选的 `connection.acp_env`），以及可选的 `logo`、`display_name`、`hint_msg`、`free_source`。`connection.acp_env` 把环境变量名映射到字符串，在启动 agent 时叠加到网关自身的环境之上；提供方条目自己的 `acp_env` 再合并到最上层，因此操作者的值优先。loader 会校验 `(model_type, format)` 对；两个键都必须声明，`base:` 会被拒绝。非 chat shim 用 `connection.default_path` 声明它服务的端点（例如 `/v1/embeddings`），提供方可以通过 `embeddings_shim` / `rerank_shim` / `decisions_shim` 指向它，而不必写裸格式。
- **`transforms.py`**（可选）—— 导出 `post_ir_transforms` 和/或 `pre_ir_transforms` 元组（导出旧名 `to_transforms` / `from_transforms` 的模块会被拒绝）

#### 服务方清单（可选）

放在服务方根目录、不声明 `name` 也不声明 `format` 的
`provider.yaml` 是**清单**而不是 shim：它保存下面每个叶子都继承的 `connection:` 默认值。
认证是提供方的事实，而不是它说多少种方言的事实，所以凭据放在这里：OpenAI 各条 lane
共用一份 `api_key_env`，ALCF 三个集群共用一条 Globus `token_command`，AskSage 四种
方言共用一份 `token_command_env`。

```yaml
# alcf/provider.yaml
logo: https://cdn.jsdelivr.net/gh/Oaklight/llm-rosetta-shim-alcf@main/assets/alcf.svg
group: alcf            # 三个集群共用一个顶层分组
group_label: ALCF
connection:
  api_key_env: ALCF_API_KEY
  token_command: [python3, token.py]   # 相对路径按本文件所在目录解析
  token_refresh_interval: 3600
```

合并规则统一：清单提供默认值，叶子逐字段覆盖，`headers` 按 key 合并。lane 之间确实不同
的服务方把差异留在该留的地方 —— ALCF 每个集群各自声明 `base_url`，AskSage 只在
`google_generate` 叶子上保留 `auth_header: x-access-tokens`。

除 `connection:` 之外，清单还可以声明三个描述**服务方**而非某条 lane 的字段 —— `logo`、
`group`、`group_label` —— 合并规则相同。它们值得上移，因为按构造它们在一个服务方的所有叶子上
必然相同：没有 `group` 时，admin 会从每个 shim 名字推导一个，于是 ALCF 的 `alcf_metis` /
`alcf_minerva` / `alcf_sophia` 会渲染成三个顶层分组而不是一个。叶子仍然可以声明自己的值；
其它字段（`name`、`format`、`tools` 等）在加载时会被拒绝，因为它们属于某个 shim 而不是服务方。

清单是可选的，也可以只声明一部分。没有清单时，服务方照旧在每个叶子里声明全部内容，已有的
shim 不需要任何改动。叶子也可以为某条 lane 覆盖凭据字段；内置树只把凭据放在清单里，并有
测试守卫，防止副本重新出现。

`token_command` 的相对参数按**声明它的目录**解析 —— 清单里的命令按服务方目录，叶子覆盖的
命令按叶子目录 —— 所以 `token.py` 与声明它的文件放在一起。

`auth.py` 遵循同样的规则：与服务方清单放在一起时它是服务方的交换，附加到每个叶子；放在叶子里
时它属于该叶子。一个服务方只声明一个交换，某个叶子再声明一个会加载失败。

**脚手架。** `scripts/dev/new_shim.py`（在仓库检出里）写出新内置 shim 所需的文件 —— 叶子，以及服务方还没有清单时的服务方清单 —— 然后用真实的 loader 装载一遍，所以网关用不了的形状在这里失败，而不是等到启动。在终端上不带 flag 时它逐项询问；**交互是默认模式**，`--no-input` 加 flag 则是脚本里的同一件事。一切都按约定形状写出：`--lane` 把具名实例写在服务方与类型目录之间，`--auth`、`--quota` 写出服务方级桩，`--transform` 追加 `transforms.py` 桩。线上格式从 converter registry 为该模型类型列出的格式中挑选；粘贴进来的 base URL 会先规范化，再检查是否可达 —— 不可达只是警告，不是拒绝。已有的树会被先读一遍，因此某类型的第一条 lane 落在 `<type>/` 里，已有 lane 的服务方得到 `<type>/<format>/`。永远不会被加载的 lane —— 位于本身就是一个 shim 的目录之下、名字已被别的文件声明、或服务方名会被 loader 跳过 —— 在写任何文件之前就拒绝。交互提示、探测和图标查找都在脚本里而不在 wheel 里；它们与 `llm-rosetta ext new` 共用的生成器在 `llm_rosetta/authoring/` 中。对扩展，请用 `llm-rosetta ext new`（[添加扩展](../contributing/adding-an-extension/)）。

**按类型声明的参数默认值。** 非 chat shim 可以在以自身模型类型命名的段里，声明该 vendor 真正有差异的请求字段：

```yaml
# cohere/embeddings/provider.yaml
embeddings:
  task_type: retrieval_document
```

键是 IR 字段名，因此转换器会按 vendor 的方言写出；声明的值是**默认值** —— 只填补客户端省略的字段，绝不覆盖客户端给出的值。白名单是逐一在真实端点上测量过的字段：embedding 为 `task_type`、`dimensions`、`encoding_format`、`truncation`；rerank 为 `top_n`、`return_documents`、`max_tokens_per_doc`、`truncation`；decision 没有。白名单之外的键、或属于另一模型类型的段，会在加载时被拒绝。`cohere--embedding` 声明 `task_type: retrieval_document`，因为 Cohere 会拒绝缺少 `input_type` 的 `/v2/embed` 请求。

`connection.keyless` 表示该上游无需凭据即可访问：未配置 `api_key` 时不发送任何鉴权头，
配置了则回退到基础类型的鉴权方式。`free_source: true` 表示该 shim 的网关提供免费模型池
—— 管理台会把它的 keyless 条目归入 "Free Resource" 分区，并命名为
`<display_name> (Free)`。

**提供方表单里的一条提示。** `hint_msg` 是管理台在选中该 shim 时、Base URL 一行下面
显示的一句话 —— 用它说明连接默认值表达不了的配置步骤。按语言各写一条；只写一个字符串
时按 `en` 保存：

```yaml
hint_msg:
  en: "Defaults to the Go lane. For the Zen lane set Base URL to https://opencode.ai/zen/v1."
  zh: "默认走 Go lane。Zen lane 请把 Base URL 改为 https://opencode.ai/zen/v1。"
```

面板取当前界面语言，缺失时回退到 `en`，再回退到第一条声明。提示是纯文本（按文本插入，
不当作 HTML），只占一行：短的直接内联显示，长的以省略号截断，鼠标悬停显示全文。代理路径
不读取这个字段。

**凭据交换（Credential exchange）。** 有些上游的推理端点不接受账号 API key —— AskSage
接受由账号 key 换来的短期 access token，ALCF 接受会过期的 Globus bearer token 并需要
定时刷新。这个交换是服务方的事实，因此可以由服务方清单声明一次，而不是让每个运维、每个叶子
各写一遍：

```yaml
# <vendor>/provider.yaml —— 下面每个叶子都继承
connection:
  api_key_env: VENDOR_API_KEY
  token_command: [python3, token.py]
  token_refresh_interval: 7200
```

网关在启动时运行该命令，之后每 `token_refresh_interval` 秒再运行一次（shim 与提供方都
未声明时为 `3600`，最小 `60`），并在上游返回 `401` 后立即重跑；命令的 stdout 就是发往
上游的凭据。参数中指向**声明目录**内文件的相对路径会被解析为绝对路径，因此服务方可以把
脚本与声明它的 `provider.yaml` 放在一起；`python3` 之类的裸命令名与各种参数保持原样。
提供方自己声明的 `token_command` 仍然优先；当命令掌管凭据时，shim 的 `api_key_env`
不会被当作静态密钥使用。

**需要读取运维所填 key 的交换**再声明一个变量名，网关据此把 key 递进去：

```yaml
# <vendor>/provider.yaml
connection:
  api_key_env: VENDOR_API_KEY
  token_command: [python3, token.py]
  token_command_env: VENDOR_ACCOUNT_KEY
```

设置 `token_command_env` 后，运维配置的 key（或由 `api_key_env` 提供的那份）会以该变量名
传给命令 —— 绝不放进 argv，因为进程表会把它暴露给机器上的其他进程 —— 而发往上游的是命令的
stdout，不是这个 key。它同时解除了该 shim 上 `api_key` 与 `token_command` 的互斥：这里的 key
是**输入**，不是第二个凭据。不声明它时，命令在网关自身的环境中运行、自行取得凭据，这正是
ALCF 的情形（`~/.globus`）。

**需要写代码的交换。** `token_command` 描述的是能用一条命令表达的交换。Sign in with
ChatGPT 不行：它有交互式首次登录、每次使用都会轮换的 refresh token，保存下来的是一个凭据
记录而不是一个字符串。这类服务方把 `auth.py` 放在 `provider.yaml`（服务方清单）旁边 —— 与
`transforms.py`、`quota.py` 同级同信任，走同一条加载路径 —— 并导出 `EXCHANGE`：

```python
# auth.py
from llm_rosetta.contracts.auth import BaseAuthExchange


class Exchange(BaseAuthExchange):
    kind = "oauth"

    def needs_interactive_setup(self, ctx):
        return not (ctx.state_dir and os.path.exists(_record_path(ctx)))

    async def credential(self, ctx):
        return await _refresh_or_load(ctx)  # 需要登录时抛 InteractiveSetupRequired

    def account_id(self, ctx):
        return _subject(ctx)  # 不透明；网关会做哈希


EXCHANGE = Exchange()
```

| 成员 | 调用时机 | 要求 |
|------|----------|------|
| `credential(ctx)` | 启动填充、定时刷新、上游 `401` 后各一次 | 返回发往上游的字符串；网络 I/O 可以 `await` |
| `needs_interactive_setup(ctx)` | 构建配置时、任何请求之前 | 只读本地状态 |
| `account_id(ctx)` | 构建配置时 | 返回不透明的账号身份，或 `None` |
| `kind` | 报告用途 | 短标签，例如 `"oauth"` |
| `consumes_key` | 构建配置时 | 说明 `ctx.input_key` 是否为输入 |
| `login(ctx)` | CLI，在有浏览器的一侧 | 运行交互式登录并返回记录；阻塞调用，网关从不调用它 |
| `install(ctx, record)` | `PUT …/credential` | 校验交来的记录并存储；返回摘要，绝不返回令牌 |
| `describe(ctx)` | `GET …/credential` | 返回不含令牌的摘要，或 `None` |
| `revoke(ctx)` | `DELETE …/credential` | 删除记录，服务方允许时同时在上游撤销 |

`login`、`install`、`describe` 与 `revoke` 都是可选的。它们都定义在 `BaseAuthExchange` 上
且直接抛错，所以“有没有这个属性”从来不是问题：交换通过 `can_install()`、`can_login()` 与
`can_revoke()`（三者默认 `False`）说明自己实现了什么，网关会拒绝该操作，而不是去调用一个
空实现：无法安装记录的提供方对 `PUT` 返回 `501`，无法退出的对 `DELETE` 返回 `501`
（而不是一个什么都没做的 `200`），无法登录的则由 CLI 拒绝。`describe()` 是例外 —— 它返回 `None` 而不抛错，而 `None` 正是“无话可说”的含义。

`ctx` 携带提供方的配置键（`ctx.provider`）、凭据记录目录（`ctx.state_dir` —— 即
`server.data_dir` 相对配置文件解析后的路径再加 `/shim-auth/<provider>`；只有程序化调用方
未提供数据目录时才为 `None`），以及 `consumes_key` 为真时运维填写的 key（`ctx.input_key`）。同一
shim 下的两个提供方是两个账号，因此自行决定 `state_dir` 默认值的交换必须按 `ctx.provider`
分目录 —— 只有这个目录能把它们的凭据记录区分开。只有
一个 `credential()` 而没有分开的 seed 与 refresh：网关从不区分这两件事 —— 凭据要么现在
可用，要么不可用。

两种形式由同一套机制驱动 —— `/health/ready` 之下的启动填充、后台刷新器、以及 `401` 后的
被动重试 —— 因此交换本身不需要自己安排调度。当 `credential()` 抛出
`InteractiveSetupRequired` 时，提供方会被标记为“需要交互式登录”，不参与启动重试，也不会
让每个请求都在上游失败。

已随包发布的参考实现是 ChatGPT 套餐通道的
`chatgpt/auth.py`（issue
[#1057](https://github.com/Oaklight/llm-rosetta/issues/1057)）：动态客户端注册、PKCE、
loopback 回调、基于 discovery JWKS 的 ID token 验签、在排他锁下原子写入的 `0600`
凭据记录、轮换的 refresh token，以及跨重新登录保留的 host id。它只用标准库 —— RS256
用 `hashlib` 与大整数 `pow` 验签，HTTP 用工作线程上的 `urllib` —— 这也是 shim 模块必须
遵守的形态：shim 层先于网关加载，而核心没有任何依赖。

记录也可以在事后装入：`llm-rosetta-gateway credential <name>` 在有浏览器的一侧运行
`login()`，而 `PUT /admin/api/config/providers/<name>/credential` 把它打印出的记录交给
交换 —— 远端网关因此无需绑定自己的 loopback。命令不联系网关；记录本身就是交接的全部。交换负责
校验（OpenAI 模块会验签 ID token，并从验签后的 claims 取 subject），并把记录存到自己
`credential()` 会读取的位置。记录要尽快粘贴：校验在收到时进行，放了一夜的记录会被拒绝，
只能重新登录。

一个服务方只能声明其中一种形式：同时提供 `auth.py` 与 `connection.token_command` 会加载
失败。提供方自己写的 `token_command` 仍然优先；若交换未声明 `consumes_key`，在同一提供方
再配置 `api_key` 会被拒绝 —— 两者是同一个凭据的两种来源。

#### 声明凭据的输入项

有些交换需要的不只是密钥 —— AskSage 需要密钥所属的账号邮箱 —— 这些输入项同样以数据的
形式声明在服务方清单里：

```yaml
# <vendor>/provider.yaml
fields:
  - key: email
    label: 账号邮箱
    placeholder: you@example.gov
    help: AskSage 密钥所属的账号地址。
```

每一项都会成为提供方抽屉「认证」页里密钥旁边的一个输入框，一次 **保存** 就把密钥和这些
值一起写进提供方条目的 `auth_fields`，交换正是从这里读取。叶子可以新增一项，也可以改写
某一项的措辞；合并按属性进行，因此只改了 `label` 的叶子仍会保留服务方写的 `help` 和
`required`。

| 键 | 必需 | 含义 |
|----|------|------|
| `key` | 是 | 值存入条目时使用的键。字母、数字、`_`、`.`、`-`，最多 64 个字符 —— 它同时也是输入框的元素 id。 |
| `label` | 是 | 运维看到的名称。 |
| `placeholder` | 否 | 示例，绝不是机密。 |
| `help` | 否 | 输入框下方的一句话说明。 |
| `required` | 否 | 为 `true` 时，输入为空会拒绝保存 —— 仅在凭据来源是该 shim 自身的登录时；静态密钥或命令都不读这些值。 |

声明在加载时就会校验，不需要等运维看到：不是映射列表、缺少可用的 `key` 或 `label`、
同一个键声明两次、键或说明超过 200 个字符、超过八项、或使用了本 schema 未定义的键
（`secret`、`type` 等），都会成为指出文件名与位置的加载错误。这些值都不是机密：它们原样
存进提供方条目并在面板里回显，凭据本身仍应留在 `api_key`、`token_command` 或交换自己的
记录里。

自带交换的 shim 也可以在代码里声明同样的输入项（`AuthExchange.fields()`）；同一个键以
YAML 为准，只在代码里声明的项追加在 YAML 之后。现成的参考是 AskSage shim：四个方言，服务方
清单里一个 `email`，`auth.py` 里没有任何表单代码。

**管理台如何分组 shim。** 提供方类型选择器分两级：顶层（*group*）以及其下每个 shim
一行。两个字符串都可以声明，因为它们并非总能从名称推导出来：

| 字段 | 含义 | 默认值 |
|------|------|--------|
| `display_name` | 该 shim 自身的标签，显示在第二列 —— 适用于同时声明了 `group` 或 `group_label` 的 shim | `--` 之后的那段名称 |
| `group` | 该 shim 归入的顶层键 | `--` 之前的那段名称 |
| `group_label` | 该顶层的标题 | group 键本身 |

默认值就是旧行为 —— shim 名称按第一个 `--` 切分 —— 因此不声明这些字段的 shim，渲染结果
与以往完全一致，第三方 shim 和外部 shim 都无需改动。声明 `group` 才让一个服务方能拥有多个
集群 × 多种格式：ALCF 的三个集群各自声明 `group: alcf` 与 `display_name: metis` /
`minerva` / `sophia`，选择器便显示一个 `alcf` 顶层，其条目读作 `metis · chat_completions`。

一行显示 `label · base`，是选择器在说明该 shim 的标签并非它的基础格式 —— 这是任何 shim
都可使用的呈现方式，而非针对某一族的特例。

`display_name` 并非一直取此含义。在 `group` 出现之前，它命名的是 shim 的**顶层** ——
也就是服务方 —— 按旧 schema 编写的 shim 至今如此。采用哪种解读，取决于该 shim 是否声明了
分组字段：`group` 与 `group_label` 都未声明时沿用旧含义，因此这类 shim 的渲染与引入这些
字段之前完全一致（`display_name` 作为顶层标题，行标签仍取自名称）。声明其中任一，则
`display_name` 表示该 shim 自身的行标签。若不这样区分，按旧 schema 编写的 shim 会把服务方名
打印两次 —— 一次作为顶层标题，一次出现在它唯一的那一行上。随之而来的一个推论：顶层标题
同时也是免费资源按钮上的品牌（`<Brand> (Free)`），因此希望按钮上显示的不只是首字母大写的
group 键的服务方，需要声明 `group_label`。

`provider.yaml` 示例：

```yaml
name: deepseek
model_type: llm
format: chat_completions
logo: https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@latest/icons/deepseek.svg

connection:
  base_url: https://api.deepseek.com
  api_key_env: DEEPSEEK_API_KEY
```

`transforms.py` 示例：

```python
from llm_rosetta.contracts.transform import strip_fields

# DeepSeek 不支持 n、logit_bias 和 seed
post_ir_transforms = (strip_fields("n", "logit_bias", "seed"),)
pre_ir_transforms = ()
```

导入时，`shims/__init__.py` 自动扫描所有提供方目录并注册，然后加载提供 shim 的已安装[扩展](extensions/)。

### shim 可以导入什么 {#what-a-shim-may-import}

shim 的旁挂模块（`transforms.py`、`auth.py`、`quota.py` 以及它们旁边的辅助模块）和提供 shim 的扩展的代码只通过 `llm_rosetta.contracts` 及其子模块导入 `llm_rosetta`：

| 需要 | 导入自 |
| --- | --- |
| `ProviderShim`、`ConnectionConfig`、`load_providers_from_dir` | `llm_rosetta.contracts.shim` |
| 变换原语与钩子类型 | `llm_rosetta.contracts.transform` |
| `auth.py` 的凭据交换 | `llm_rosetta.contracts.auth` |
| `quota.py` 的额度探测 | `llm_rosetta.contracts.quota` |
| 旁挂模块的钩子名（`PRE_IR_TRANSFORMS`、`QUOTA_PROBES` 等） | `llm_rosetta.contracts` |

不能导入 `llm_rosetta.api`，也不能导入任何内部模块。加载器在 `import llm_rosetta` 尚未完成时就运行扩展与旁挂模块。`llm_rosetta.api` 需要完整加载的包，此时无法加载；契约模块可以。契约也是稳定的部分：在一个次版本内只增加名字，而内部模块在任何版本都可能移动。一个服务方目录也不导入其他服务方的目录，这样每个目录都能单独移出 core。

对于内置 shim，`tests/test_shim_sidecar_boundary.py` 对 `shims/builtin/<vendor>/` 下的每个 `.py` 文件、脚手架模板以及脚手架生成的文件执行这条规则。层级划分见 [core 接口](../api/index/../#the-core-surface)。
