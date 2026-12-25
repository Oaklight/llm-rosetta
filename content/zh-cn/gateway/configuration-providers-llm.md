---
title: "LLM 提供方"
---


## 提供方

每个提供方需要 `api_key`、`base_url`，以及可选的 `type` 来指定 API 标准：

```jsonc
"providers": {
  "my-openai":   { "type": "chat_completions",      "api_key": "sk-...",     "base_url": "https://api.openai.com/v1" },
  "my-anthropic": { "type": "messages",        "api_key": "sk-ant-...", "base_url": "https://api.anthropic.com" },
  "my-google":   { "type": "google_generate",            "api_key": "AIza...",    "base_url": "https://generativelanguage.googleapis.com" }
}
```

提供方名称是用户自定义的字符串（如 `"my-openai"`、`"prod-claude"`）。`type` 字段指定使用哪种 API 标准。

可用类型：`chat_completions`、`open_responses`、`messages`、`google_generate`、`google_interactions`。

### 使用 Shim

除了 `type`，还可以使用 `shim` 字段引用已注册的提供方 shim。Shim 是一个轻量级身份卡片，声明了提供方使用的基础 API 标准、连接默认值和字段级转换规则。

```jsonc
"providers": {
  "my-deepseek":   { "shim": "deepseek--chat_completions",   "api_key": "${DEEPSEEK_API_KEY}" },
  "my-volcengine": { "shim": "volcengine--chat_completions",  "api_key": "${VOLCENGINE_API_KEY}", "base_url": "https://ark.cn-beijing.volces.com/api/v3" }
}
```

指定 `shim` 时：

- **基础类型**会自动解析（如 `deepseek--chat_completions` → `chat_completions`）
- 如果配置中未设置，会从 shim 填充默认的 **`base_url`** 和 **`api_key` 环境变量**
- 请求/响应转换时会应用**字段级转换**（如 Volcengine 的 shim 会剥离其 API 不支持的 `logprobs` 和 `top_logprobs` 字段）

内置 shim：`openai--chat_completions`、`openai--open_responses`、`anthropic--messages`、`google--google_generate`、`deepseek--chat_completions`、`volcengine--chat_completions`。

也可以通过 `register_shim()` 以编程方式注册自定义 shim。

### 提供方分组 { #provider-groups }

`provider_groups` 声明一个由多个 LLM 渠道共享的账号。分组是一个凭据作用域：密钥、
令牌命令、登录交换或 key ring 放在分组上，而每个渠道各自拥有 shim、端点、模型列表
路径和通道设置。加载器把每个渠道编译成运行时提供方 id `<group>/<channel>`；模型
路由到这些编译后的 id，管理面板编辑的始终是分组文档。没有 `provider_groups` 段时，
扁平的 `providers` 配置完全不受影响。

```jsonc
{
  "extensions": { "install": ["argonne:argo"] },
  "provider_groups": {
    "argo": {
      "label": "Argo",
      "api_key": "${ARGO_API_KEY}",
      "models_path": "/v1/models",
      "channels": {
        "claude": { "shim": "argo--messages" },
        "gpt": { "shim": "argo--open_responses" },
        "gemini": {
          "shim": "argo--chat_completions",
          "base_url": "https://apps.inside.anl.gov/argoapi/gemini",
          "models_path": "/gemini/models"
        }
      }
    }
  },
  "models": {
    "claude-sonnet": {
      "providers": [{"name": "argo/claude", "upstream_model": "claude-sonnet-4-5"}]
    }
  }
}
```

分组可声明 `label`、`logo`、`logo_dark`、`models_path`、共享凭据键（`api_key`、
`auth_fields`、`token_command`、`token_command_env`、`token_refresh_interval`）、
`proxy`、`quota`、`key_affinity`、`channels`，以及可选的端点级非 LLM 接口。渠道可
声明 `shim` 或 `type`、`base_url`、`models_path`、`url_template`、
`stream_url_template`、`enabled`、`timeout`、`proxy`、`session_header`、
`transport`、`transport_options`、`lane` / `acp` / `acp_argv` / `acp_env`、
`circuit_breaker`、`supports_custom_tools`、`hoist_system_messages`、
`preflight_token_count`、`max_tool_description_length` 和
`allow_permission_widening`。渠道不能携带凭据键；出现此类键会被拒绝并提示把凭据放到
分组上。分组与渠道 id 使用字母、数字、`.`、`_` 和 `-`（以字母或数字开头），彼此
之间以及和扁平提供方之间都不能重名。

ALCF 实例 —— 三个集群共用 `alcf` 扩展中 `auth.py` 交换提供的一次 Globus 登录：

```jsonc
{
  "extensions": { "install": ["argonne:alcf"] },
  "provider_groups": {
    "alcf": {
      "label": "ALCF",
      "channels": {
        "metis": { "shim": "alcf_metis--chat_completions" },
        "minerva": { "shim": "alcf_minerva--chat_completions" },
        "sophia": { "shim": "alcf_sophia--chat_completions" }
      }
    }
  },
  "models": {
    "inkling": {
      "providers": [
        {"name": "alcf/minerva", "upstream_model": "inkling-bf16"},
        {"name": "alcf/sophia", "upstream_model": "inkling-bf16"}
      ]
    }
  }
}
```

在同一个配置中合并两个示例时，在 `extensions.install` 里 `"argonne:alcf"` 旁边加上
`"argonne:argo"`。这里的模型 id 只是示意；请以各渠道 **Fetch Models** 发现的结果
为准。管理面板的分组卡片与 **Fetch all channels** 流程见
[管理提供方](admin-panel-providers-manage/#provider-groups)。

### 外部 Shim 源 { #external-shim-sources }

shim 不必放在包内。顶层 `extensions` 段会读取**扩展索引**并从中安装服务方，于是一套 shim 可以维护在独立仓库里，无需重新构建 gateway 镜像就能使用。源是扩展仓库发布的索引（`index.json`）；安装就是把一个[扩展](../guide/extensions/) wheel 放进扩展目录。`shims` 段继续负责单个 shim 开关与缓存设置。

```jsonc
"extensions": {
  // 扩展索引（catalog id 或索引 URL）以及从中安装的服务方：服务方名、
  // tag:<标签>、*，均可加 "<source>:" 前缀；!<source>:<vendor> 表示排除某个服务方。
  // 只写 install 时读取 contrib 与 argonne。
  "sources": ["contrib", "argonne"],
  "install": ["opendesign", "tag:tier:free", "argonne:*"],

  // 整体关闭的扩展 id（包仍保留在磁盘上）。
  "disabled": ["claude"]
},
"shims": {
  // 要关闭的 shim 名称（管理面板里每个 shim 的开关）。
  "disabled": ["argo--messages"],

  "cache_dir": "./cache",   // 可选；默认 <ROOT>/cache
  "remote_ttl": 86400,            // 可选；索引的新鲜期（秒）
  "strict": false                 // 可选；true 表示某个源失败即拒绝启动
}
```

网关读取的键是：`extensions.sources`、`extensions.install`、`extensions.disabled`、`shims.disabled`、`shims.cache_dir`、`shims.remote_ttl` 和 `shims.strict`。

!!! danger "0.14.0 已移除"
    `shims.presets`、`shims.include`、`shims.exclude`、`shims.remotes` 与 `shims.paths` 不再被读取，
    网关也不再读取目录里的 `shims.yaml`。配置里只要还带着其中任何一个非空的键，
    **加载配置时就会被拒绝**，错误为 `config: 'shims.<key>' was removed in 0.14.0: <建议>`。
    拒绝发生在 `load_gateway_config`（构建运行时配置的那一步）；纯文档加载器 `load_config` 原样返回文件，供 `migrate` 读取并改写。
    运行 `llm-rosetta gateway migrate --config <path>`（先干跑）再加 `--write`，即可把 `presets`、`include`、`exclude`
    改写成新形式，见 [已移除的键](../guide/shims/#retired-keys)。`remotes` 条目（显式归档 URL）和 `paths` 目录
    没有对应的改写：请发布一个扩展索引并写进 `extensions.sources`，或把该目录变成
    [扩展文件夹](../contributing/adding-an-extension/)并安装到扩展目录里。

**扩展源。** `sources` 列出扩展索引：catalog id（`contrib`、`argonne`）、索引 URL，
或 `{"url", "fallback", "token_env"}`。catalog id 解析为 `Oaklight/llm-rosetta-ext-contrib` 或
`Oaklight/llm-rosetta-ext-argonne` 的 `releases/latest/download/index.json`。`install` 从中选择服务方：`<vendor>`、
`tag:<标签>`（整体匹配，如 `tag:tier:free`）、`*`，均可加 `<source>:` 前缀；`!<vendor>` 与
`!<source>:<vendor>` 排除某个服务方，`<source>:<vendor>@<version>` 固定某个版本。网关为每个服务方
安装要求与本 core 和解释器匹配的最新稳定版本（`surface` 等于 `SURFACE_VERSION`，`ir` 不高于
`IR_VERSION`；只有在没有可安装的稳定版本时才安装预发布版本），下载 wheel，按索引条目校验其 sha256，
再用 core 的标准库安装器装入扩展目录。只在出现更新的可安装版本时升级。在已应答的
源中没有匹配结果的条目会记录日志，并报告为 *不在 manifest 中* 的条目。索引在
`remote_ttl` 内复用；源不可达时保留缓存的索引与上一次成功的安装。core 按 shim 优先：
core（或其他持有者）已注册的 shim 名称不会被替换，扩展的状态会说明是谁持有该名称。
见 [Manifest 源](../guide/shims/#manifest-sources)。

已安装的扩展无论 `extensions.install` 是否仍选中它都会加载：选择决定安装什么、保持更新什么，`shims.disabled` 决定关闭什么。
从配置里去掉一个源或整个 `extensions` 段，不会卸载任何东西。

**扩展装在哪里。** 网关装到 `<data dir>/extensions`。设置了 `LLM_ROSETTA_EXTENSIONS_DIR` 时它优先，
`llm-rosetta ext` 命令读取同一个变量，因此用命令安装和由网关提供服务会落在同一个位置。
Docker 镜像把它设为 `/config/extensions`。

**独立包。** ALCF、AskSage、Argo、免费端点与 Open Design 的 shim 位于 core 之外，在 `argonne` 与
`contrib` 源里。用 `extensions.install` 声明服务方：`argonne:alcf`、`argonne:argo`、`argonne:asksage`、
`contrib:tag:tier:free`（免费端点）、`contrib:opendesign`。若提供方配置仍使用这些 shim 却没有声明源，
启动时会得到一条错误，指明服务方与应加入的 `extensions.install` 条目。已迁出 core 的服务方，在配置里提到其 shim 时会被自动安装。

**缓存与刷新。** 索引与安装记录存放在 `cache_dir`（默认 `<ROOT>/cache`；相对值以配置文件为基准），
索引在 `remote_ttl` 秒内复用。热缓存覆盖传输失败、HTTP 错误、磁盘写不进去和 `token_env` 未设置：
改用缓存的索引并标记为 stale。`sha256` 不符永远不会被掩盖，`generated_at` 早于缓存副本的索引也永远不会替换缓存。

**优先级。** shim 同名时 core 优先：先内置，再已安装的扩展。所有 shim 都已被占用的扩展会在下载之前就被跳过。

**失败处理。** 默认情况下坏的源只记录日志、在管理面板中报告并跳过，gateway 照常启动；
设置 `shims.strict: true` 可改为启动失败（`install` 里出现未知的 `<source>:` 限定符也会被拒绝）。

**编程调用。** `llm_rosetta_gateway.apply_shim_sources(raw, config_path)` 应用一个配置字典；
`create_app` 也会自动应用该段。

!!! warning "声明的源会执行代码"
    已安装的扩展可能带有 `transforms.py` 或 transport，扩展加载时会执行它 —— 与 `pip install` 一个包同一信任级别。
    索引意味着以发布它的仓库的信任级别执行代码。只添加你信任的源。信任边界就是谁能编辑配置文件。

### 非 LLM 端点 { #non-llm-endpoints }

一个提供方条目也可以承载 embedding、rerank 或 decision 流量。可以直接写方言，也可以指向该能力对应的 shim：

```jsonc
"providers": {
  // 显式格式：路径默认为 /v1/embeddings
  "openai": {
    "type": "openai",
    "api_key": "${OPENAI_API_KEY}",
    "embeddings_format": "openai"
  },
  // 端点 shim：格式、路径与连接默认值都来自该 shim
  "acme-embed":  { "embeddings_shim": "acme--embedding" },
  "google-embed": { "embeddings_shim": "google--embedding" },
  "acme-rerank": { "rerank_shim": "acme--rerank", "rerank_path": "/v1/rerank" }
}
```

每个端点的设置也可以写进以该端点命名的块里。两种写法是同一个设置；管理面板写出的是块。

```jsonc
"providers": {
  // 一个账号、两家服务方：聊天在一家，embedding 在另一家。
  "frankenservice": {
    "type": "google_generate",
    "base_url": "https://generativelanguage.googleapis.com",
    "api_key": "${FRANKEN_KEY}",
    "embeddings": {
      "shim": "cohere--embedding",
      "base_url": "https://api.cohere.com/v2"
    }
  }
}
```

一个提供方条目是一个**账号**：一份凭据、一个 key ring、一次刷新。每个类型端点都是它的一个**面**，可以落在另一家服务方的主机上 —— 所以 `base_url` 属于面，而不只属于条目。块内的字段是 `shim`、`format`、`path`、`enabled` 与 `base_url`。

管理面板还会在条目上存一个 `preset`：Basic 页「服务方预设」所选的服务方（一个 shim 名，例如 `openai--chat_completions`）。运行时没有任何代码读它 —— 每个面仍带着自己的 `shim`，因为网关不会按服务方推断面。编辑器用 `preset` 给尚未手动设置的面填默认值，并区分「跟随预设的面」与「改成了别家服务方的面」；没有它的条目按其 LLM `type` 打开。

`base_url` 是主机，`path` 是该主机上的路径 —— 请求发往 `base_url` + `path`。版本段属于 `path`（或 shim 的默认路径），不属于 `base_url`：写成 `base_url: "https://api.cohere.com/v2"` 而端点路径是 `/v1/embeddings`，实际请求的是 `/v2/v1/embeddings`，真实服务方会返回 404。扁平的 `embeddings_format` / `embeddings_path` / `embeddings_shim` / `embeddings_enabled`（以及 `rerank_*`、`decisions_*` 两组）仍然可读，加载时会改写成块（`config_version` 5）。

每个端点的优先级：

1. **shim**：块内的 `shim`（或扁平的 `<type>_shim`）；否则使用提供方级的 `shim` 或 `type`，但仅当该 shim 的 `model_type` 与端点一致；
2. **格式**：显式的格式优先于 shim 的格式；
3. **路径**：显式的路径优先于 shim 的 `connection.default_path`（仅当最终格式就是该 shim 的格式时才使用），其次是该格式自身的默认路径（Cohere 使用 `/v2/...`；Google 的 embedding 路径携带模型）；
4. **主机**：端点自己的 `base_url`；否则条目的 `base_url`；否则 shim 的 `connection.base_url`。若端点继承条目的主机、而没有为它服务的 shim 声明该主机，启动时会写一条日志，点出相关主机和修法 —— 这种组合几乎总是块出现之前写下的条目，请求会发往错误的服务方。多家服务方共用的方言不等于某一家服务方的主机：SiliconFlow 上的 `embeddings: {format: "openai"}` 是被接受的，因为 `siliconflow--embedding` 为它服务并声明了 SiliconFlow 的主机；
5. **凭据**：条目的（`base_url` / `api_key` 默认值来自 shim）。一个条目就是一份凭据；两家服务方两把 key 就是两个条目。

`<type>_shim` 若不属于该能力，启动时会报错并指明该 shim 的类别。gateway 把每个提供方的身份记录为 `(model_type, format)` 对；LLM 模型若被路由到身份为 `embeddings`、`rerank` 或 `decisions` 的提供方，会被拒绝。

声明在 `providers:` 条目上的端点转发**该条目自己的凭据**。当该条目自行铸造凭据 —— `token_command`，或 shim 的 `auth.py` 用已保存的记录换取 —— 端点读取的是聊天通道使用的同一个 key ring：一次铸造、一次启动填充、一份刷新循环即可服务该提供方的全部端点；铸造失败时，提供方卡片会写明是哪条命令、什么错误，而不是把空凭据发往上游。配额状态同样共享：被探测或 429 降级的 key，会被该提供方的每个端点跳过，因为额度属于凭据，不属于端点。端点收到 401 时会经同一来源重铸一次，并重试请求一次；若再次被拒则如实返回，而会话策略 401（需要人工重新登录）永不重试。

共享止于「测量」这一层：端点不轮询额度，因此不参与余量加权，也不参与「所有凭据都已用尽」的排除判定 —— 它只被凭据自身报告的状态排除（key 被降级、提供方被阻塞、或限流停用）。

旧的 `embeddings_providers` / `rerank_providers` / `decisions_providers` 段仍然可用，并与统一条目合并；改名前写作 `embedding_providers`、`decision_providers` 的段不再被读取：含有它们的配置会在加载时失败，并写出替代的段名。旧段中的条目在 `providers:` 里没有可共享铸造凭据的对应条目，因此其中自行铸造凭据的条目仍会被停用，理由会指明该段 —— 把它移到 `providers:` 即可使用。

模型类型与它服务的端点拼写一致：`embeddings` 与 `decisions`。配置加载器不再读取改名前的写法：`embedding_format` / `embedding_path` / `embedding_shim` / `embedding_enabled`、`default_embedding_format`、`embedding_models`、`decision_format` / `decision_path` / `decision_shim`、`default_decision_format`、提供方的 `embedding:` 或 `decision:` 块，以及标记为 `"type": "embedding"` / `"type": "decision"` 的模型。每一项都会在加载时失败，输出一行 `llm-rosetta-gateway: error: ...`，写出文件、键名与替代写法，并以退出码 1 结束。`llm-rosetta gateway migrate --config <path> --write` 可改写它们；参见 [迁移到 0.14](../guide/migrating-to-0.14/#llm-rosetta-migrate)。比当前 `config_version` 更旧的文档在加载时仍会被升级（原文件另存为 `.pre-migration.bak`）；只有已经处于当前版本的文档才会因旧写法被拒绝。

### 图片数量限制

Shim 支持 `max_images` 和 `max_images_pattern` 字段，用于对每次请求中的图片数量设置上限：

| 字段 | 类型 | 说明 |
|------|------|------|
| `max_images` | int | 每次请求允许的最大图片数量 |
| `max_images_pattern` | str | 应用于模型名称的正则表达式；仅对匹配模型执行限制 |

当请求超出上限时，最旧的图片将被替换为文本占位符。如果设置了 `max_images_pattern`，仅匹配的模型名称受限——其他模型不受影响，直接透传。

**示例 — 独立的 Argo OpenAI shim：**

Argo OpenAI shim 声明了 `max_images: 50`，`max_images_pattern: "^(gpt|o\d)"`，效果如下：

- GPT 系列和 o 系列模型：图片截断至 50 张
- 通过同一服务方路由的 Gemini 和 Claude 模型：不受限制，直接透传

可通过 `register_shim()` 注册自定义 shim 实现同样的限制逻辑。

!!! tip "解析优先级"
    提供方类型解析顺序为：`shim` → `type` → 提供方名称（兜底）。

!!! note "向后兼容"
    如果 `shim` 和 `type` 都省略，提供方名称本身将用作类型。`shim` / `type` 里的已退役写法（如 `openai_chat`、`openai_responses`、`anthropic`、`google` 等）会在启动时被拒绝，错误信息写出文件、键名与替代名称，网关以退出码 1 结束；不再被改写。运行 `llm-rosetta gateway migrate --config <path> --write` 改写配置，参见 [迁移到 0.14](../guide/migrating-to-0.14/#retired-names)。

### 启用 / 禁用提供方

每个提供方支持 `enabled` 字段（默认 `true`）。禁用的提供方及其关联模型将从路由中静默排除：

```jsonc
"my-openai": { "type": "chat_completions", "api_key": "sk-...", "base_url": "https://api.openai.com/v1", "enabled": false }
```

这在需要临时下线提供方但不删除配置时很有用。[管理面板](admin-panel/)提供了切换开关来操作此功能。

### API 密钥轮转

每个提供方支持通过逗号分隔配置多个 API 密钥，网关以轮询方式依次使用：

```jsonc
"my-openai": { "type": "chat_completions", "api_key": "sk-key1,sk-key2,sk-key3", "base_url": "https://api.openai.com/v1" }
```

### 环境变量替换

API 密钥支持 `${ENV_VAR}` 语法 — 启动时从环境变量读取：

```jsonc
"my-openai": { "type": "chat_completions", "api_key": "${OPENAI_API_KEY}", "base_url": "https://api.openai.com/v1" }
```

### 动态令牌刷新（`token_command`）

对于使用短期令牌的提供方（如 ALCF 推理服务的 Globus OAuth），网关可以运行外部命令来获取并定期刷新 API 密钥：

```jsonc
"my-lane": {
  "shim": "vendor_lane--chat_completions",
  "token_command": ["python3", "/opt/vendor/token.py"],
  "token_refresh_interval": 3600
}
```

shim 可以自己声明这条命令 —— `provider.yaml` 里的 `connection.token_command` —— 此时提供方完全不必写 `token_command`。ALCF 与 AskSage 的 shim 都随包发布了该命令，因此它们的提供方只需要 `{"shim": "..."}`；在提供方上自己写的 `token_command` 仍然优先。

提供方类型取自 `shim`；`type`，然后是提供方自身的键名，依次作为兜底。（`provider`
并不是配置键 —— 以这种拼写写出的提供方条目从未能解析到它的 shim。）

| 字段 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `token_command` | `list[str]` | — | 命令参数列表；stdout 作为 API 密钥 |
| `token_refresh_interval` | `int` | `3600` | 定时刷新间隔秒数（最小 60） |

设置 `token_command` 后：

1. 命令在**启动时**运行以获取初始 API 密钥
2. 后台任务每隔 `token_refresh_interval` 秒重新运行
3. 收到上游 **401 响应**时，网关立即触发非周期性刷新（带防抖避免风暴）
4. 命令的 stdout 作为新密钥 — 支持逗号分隔的多密钥轮转

!!! note "`token_command` 和 `api_key` 互斥"
    如果在同一个提供方条目里同时指定两者，网关拒绝启动。只能使用其中之一。shim 的 `api_key_env` 不算“指定了密钥”：它只是默认凭据，配置了命令时便由命令取代——因此在 `token_command` 提供方旁边导出 `ALCF_API_KEY` 是允许的。

#### 需要写代码的交换（`auth.py`）

`token_command` 适合用一条程序就能表达的交换。OAuth 配置不行：首次登录是交互式的，refresh
token 每次使用都会轮换，而交换保存下来的是一个记录而不是一个字符串。这类 shim 在
`provider.yaml` 旁边附带 `auth.py`，网关改为调用它而不是命令 —— 同样在启动时填充、同样按
后台间隔刷新、同样在上游 `401` 后被动刷新。提供方配置不需要任何改动，因此 shim 附带
`auth.py` 的提供方依然只写 `{"shim": "..."}`。

两种形式互斥：shim 只声明其一，而在提供方上写的 `token_command` 优先级高于任一形式。模块
契约见 [提供方 Shim](../guide/shims/)。

在交换能产出凭据之前 —— 对 Sign in with ChatGPT 而言，就是人工完成登录之前 —— 提供方会在
`token_status` 中被标记为需要交互式登录，且不会向上游发出请求，而不是让每个请求都收到
`401`。

#### Docker 中使用 ALCF 的示例

ALCF 提供方使用 Globus OAuth 令牌，其交换逻辑随 `alcf` 扩展发布（来自 `argonne` 源；声明 `extensions.install: ["argonne:alcf"]`），因此只需要挂载令牌文件：

```yaml
# docker-compose.yaml
volumes:
  - ./config:/config
  - ~/.globus:/home/appuser/.globus              # Globus 令牌文件（需读写权限以刷新）
```

操作步骤：

1. **在宿主机上登录**（仅需一次）：`python3 -m llm_rosetta_shim_alcf.providers.alcf.token --login`
2. 使用上述 volume 挂载**启动容器**
3. 通过管理面板或 `config.jsonc` **添加提供方** —— 不需要 `token_command`

容器以 `${PUID:-1000}` 运行（compose 的 `user:` 指令），挂载的 `~/.globus` 必须对该 uid 可写，以便就地更新刷新令牌。

### 逐提供方代理

可为单个提供方指定代理：

```jsonc
"my-anthropic": { "type": "messages", "api_key": "sk-ant-...", "base_url": "https://api.anthropic.com", "proxy": "http://proxy:8080" }
```
