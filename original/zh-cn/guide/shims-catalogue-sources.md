# 扩展与内置 Shim

## 扩展 Shim { #plugin-shims }

不随 core 发布的 shim 由[扩展](extensions.md)提供。扩展是一个带 `plugin.yaml` 清单的文件夹，其 `provides.shims` 列出 shim 名称，shim 目录树（`provider.yaml` 文件以及 `auth.py`、`quota.py`、`transforms.py` 附属文件）遵循与内置树相同的契约。它以 `llm_rosetta_ext.<id>` 导入，并通过内置 shim 使用的同一个服务方目录树读取器注册。

```bash
llm-rosetta ext new acme --format chat_completions   # 生成脚手架
llm-rosetta ext check packages/acme                  # 检查目录树
llm-rosetta ext install ./acme-0.1.0-py3-none-any.whl
```

0.13 的机制已经移除：`llm_rosetta.shim_providers` entry point 组（仍声明它的发行版会被 `ext doctor` 报告，但不会运行）、`register_shims` 可调用对象、网关的 `shims.paths` 目录以及 `shims.yaml` 文件。请改为把 shim 目录变成扩展文件夹；见[迁移到 0.14](migrating-to-0.14.md#retired-extension-paths)。

!!! note
    core 已经注册的 shim 名称优先：声明该名称的扩展不会被加载，其状态会写明是哪个持有者占用了该名称。

`extensions.install` 中未知的 `<source>:` 限定符默认跳过并告警，`shims.strict` 为 `true` 时改为拒绝 —— 因此较新版本写出的配置仍能在较旧版本上启动。配置段形状错误会在加载配置时被拒绝，而不是等到启动时。已移除的键（`presets`、`include`、`exclude`、`remotes`、`paths`）同样会被拒绝；见[已移除的键](#retired-keys)。完整字段、缓存行为、优先级与安全说明见 [Gateway → 外部 Shim 源](../gateway/configuration.md#external-shim-sources)。

### Manifest 源 { #manifest-sources }

自 0.14.0 起，独立包以[扩展](extensions.md)的形式由两个精选的扩展仓库发布。每个仓库把 wheel 作为 release 资源发布，并在旁边放一个 `index.json`：
[llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne)
（`alcf`、`argo`、`asksage`）与
[llm-rosetta-ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib)
（免费端点、`opendesign` 等）。索引中每个已发布的扩展版本对应一条：wheel 的 `url` 与 `sha256`、所需的 core（`surface`、`ir`、`requires_python`），以及展示用字段（`name`、`maturity`、`tags`、`shims`、`logo`）。格式见[扩展](extensions.md#the-extension-index)。网关把索引称为 *manifest 源*；这个名称保留在配置和管理面板里。

```jsonc
"extensions": {
  "sources": ["contrib", "argonne"],               // catalog id 或索引 URL
  "install": ["opendesign", "tag:tier:free", "argonne:*"]
}
```

`install` 条目：

| 条目 | 选中 |
|-------|---------|
| `opendesign` | 所有源中该名称的服务方 |
| `tag:tier:free` | 最新条目带有该标签的所有服务方；标签整体匹配（`tier:free`、`tier:subscription`、`auth:oauth`、`org:argonne`） |
| `*` | 所有服务方 |
| `argonne:*`、`argonne:alcf`、`contrib:tag:tier:free` | 以上任一项，只限一个源 |

只写 `install` 而不写 `sources` 时读取 `contrib` 与 `argonne`。catalog id 读取该仓库的 `releases/latest/download/index.json`。源也可以是索引 URL，或对象 `{"url": …, "fallback": …, "token_env": …}`。

网关为每个选中的服务方安装当前 core 与解释器都满足要求的最新**稳定**版本（`surface` 等于 `llm_rosetta.contracts.SURFACE_VERSION`，`ir` 不高于 `IR_VERSION`，满足 `requires_python`），并对每个被跳过的更新但不兼容的版本记录一条带原因的 WARNING。预发布版本（`0.5.0-rc.1`）只在没有可安装的稳定版本时才安装，因此索引里的一个预发布版本不会升级所有网关。wheel 会被下载（有大小上限），其 sha256 按条目校验，再由 core 的标准库安装器放入扩展目录。`requires_extensions` 里列出但尚未安装的扩展会写在该服务方的备注里，不会代为安装。

已安装的版本会一直保留，直到出现更新的*可安装*版本；重新读取索引从不降级，索引不再列出的已安装版本也会保留，并记录一条 WARNING。索引在 `remote_ttl` 内复用；**重新拉取**会立即重读。源不可达时使用缓存的索引与上一次成功的安装，摘要不符则永不安装（上一个版本保留，标为 stale）。缓存的索引不会被更旧的索引替换：网关比较 `generated_at`，保留缓存副本，把源标记为 `stale` 并在原因里写出两个值，之后每次应用都重新拉取，直到拿到至少同样新的索引。带 `fallback` 的 URL 源在第一个 URL 返回较旧副本、或缺少选择器期望的扩展时，会再请求另一个 URL 一次。

**core 按 shim 优先。** core 已注册的 shim 名称不会从源加载，日志会写出源、服务方和被忽略的名称；该服务方的其他 shim 照常安装。所有 shim 都被其他持有者占用的扩展会在下载之前就被跳过，状态里会写明是谁持有这些名称。

**展示字段。** 索引条目携带 `name` 与 `logo`，网关从它将要安装的条目（有固定版本时取固定的那条）读取，因此未安装的服务方也能以名称和标志展示；core 不保存副本。

**无效的索引会使其源失败。** 不是第 1 版对象、含有非法扩展 id 或畸形条目的索引会被拒绝，并给出点明问题的消息。此时使用缓存的索引，缓存为空则什么也不装。manifest 中的 shim 名称必须属于其扩展：id 本身（裸名 `xai`、`qwen`、`moonshot`、`zhipu`）、`<id>--<name>`，或 `<id>_<lane>--<name>`（`alcf` 下的 `alcf_sophia--chat_completions`）。

**索引点名自己的源。** 索引的 `source` 头与它被获取时所用的 catalog id 不同时会被拒绝。该头只是索引自己的声明，不能证明发布者是谁。

**已迁出 core 的服务方会被自动安装。** 配置里引用了已离开 core 的服务方的 shim 或额度探测（[迁移到 0.14](migrating-to-0.14.md#moved-to-contrib)）时，网关会把 `contrib:<vendor>` 加入这次选择，无论有没有 `extensions` 段。只有当配置没有声明 `extensions.sources` 时才会一并加入 `contrib` 源。显式的 `sources` 列表是运维人员对获取位置的选择（镜像，或完全不出网），所以只加选择器：自称 `contrib` 的已声明源（即镜像）仍能提供该服务方；没有任何已声明源提供它时，启动 WARNING 会指出它发布在 `contrib`。

哪些服务方放在核心、哪些放在源，以及服务方如何在两处之间迁移，见 [Shim 归属与成熟度](shim-placement.md)。

#### 添加源 { #adding-a-source }

源是任何发布扩展索引的仓库：`index.json`，每个扩展版本的 wheel 放在其条目给出的 `url` 上（绝对地址，或相对索引的地址）。`extensions.sources` 接受三种写法：

```jsonc
"extensions": {
  "sources": [
    "contrib",                                              // 目录 id
    "https://shims.example.org/index.json",                 // 索引 URL
    {                                                       // 带选项的 URL
      "url": "https://cdn.example.org/acme/index.json",
      "fallback": "https://raw.example.org/acme/index.json",
      "token_env": "ACME_SHIMS_TOKEN"
    }
  ],
  "install": ["contrib:opendesign", "acme:*", "tag:tier:free"]
}
```

- 目录 id（`contrib`、`argonne`）展开为 `Oaklight/llm-rosetta-ext-contrib` 或 `Oaklight/llm-rosetta-ext-argonne` 的 `releases/latest/download/index.json`；它没有第二个 URL。
- URL 必须是 HTTPS。相对的 wheel `url` 相对于索引所在目录解析。
- `token_env` 指定一个环境变量，其值作为 bearer token 发送，且只发给主 URL 的源站。
- URL 源的选择器前缀是索引自己的 `source` 字段（上例中是 `acme`），不是 URL。
- 声明 `sources` 会替换默认值。要继续读取 `contrib` 和 `argonne`，需要把它们也列上。

`install` 条目对所有源使用同一种语法：

| 条目 | 选中 |
|------|------|
| `<vendor>` | 所有源中的该服务方 |
| `tag:<tag>` | 可安装记录带有该标签的所有服务方；标签整体匹配 |
| `*` | 所有服务方 |
| `<source>:` 加上以上任一项 | 同上，只限该源 |
| `!<vendor>`、`!<source>:<vendor>` | **排除**：无论其他条目如何选择，都不安装该服务方 |
| `<source>:<vendor>@<version>` | **固定版本**：只安装该版本 |

服务方是安装单位（一个归档、一个版本、一条记录），其中的 shim 是启用单位（`shims.disabled`）。规则是确定的：排除条目无论写在哪里都优先；显式的服务方条目优先于标签或 `*` 条目，固定版本的优先于未固定的；其余情况由第一个匹配的条目决定。只有服务方可以被排除或固定 —— `!tag:…`、`!*`、固定版本的标签和固定版本的排除都会被拒绝。固定版本只安装该版本，即使低于已安装版本，也不会被更新版本替换。固定的版本在 manifest 中不存在，或其 `requires` 与当前核心不匹配时，记录一条 WARNING 并保留正在运行的版本（标为 stale 并写明原因）；若尚未安装，该服务方的状态行失败。同一服务方有两个版本不同的固定条目时同样拒绝，并写明两条，而不是按顺序取其一。被排除条目或其他条目覆盖的条目会写明胜出的条目（*excluded by extensions.install ('!contrib:kilo'); removing that entry brings it back*、*already selected by contrib:kilo@0.5.1*），而不是 *not in the manifest*；配置中的服务方引用了被排除的服务方时，会记录一条 WARNING，该服务方的自动停用原因也会写明这条排除。

标签由源自由定义。两个精选源使用 `tier:free`、`tier:subscription`、`auth:oauth`、`auth:device`、`auth:account`、`auth:token-exchange`、`org:argonne`、`access:institutional` 和 `network:ssh-tunnel`。适配模块页的服务方卡片列出每个服务方的标签。

源相当于以发布者的信任级别执行代码：已安装的扩展可以带 `auth.py`、`quota.py`、`transforms.py` 和 transport，它们在网关进程内运行。只添加你信任的源。

#### 在管理面板中管理源 { #panel }

**适配模块 → 可安装**按网关读取的每个源分组显示；配置只是隐含的源（默认值）标为*默认*。没有响应的源标为*无法访问*并显示错误；拉取失败后改用缓存的源标为*缓存副本*。

源中的每个服务方都有一张卡片。收起时显示服务方、成熟度、状态（*已安装*、*已选择*、*已跳过*、*失败*或*可安装*）和版本。展开后显示：

- 来源、已安装版本、可安装的更新版本，以及最新发布版本（当前核心无法运行时附原因）；
- 已安装版本的 `requires` 是否与当前核心匹配；
- 成熟度及其达到日期，以及最近一次一致性测试结果；
- 标签，以及该版本注册的 shim，每个都标明是否已安装；
- 选中该服务方的 `install` 条目、选中的服务方被跳过的原因（*not in the manifest*、*已提供（由核心或已安装插件）…* 等），以及先提供同一服务方的源。

**安装**把 `<source>:<vendor>` 加入 `extensions.install` 并重载，从而安装该服务方。如果声明的 `extensions.sources` 没有列出该源，也会把该源写进去。没有 `sources` 键的配置会连同默认源一起写出，这样保存后的文件列出它读取的每个源，不依赖内置的默认列表。

**安装** 还会删除该服务方的排除条目，且只有在没有其他条目安装它时才添加条目，因此移除一个由标签选中的服务方再装回，列表会恢复原样（固定版本不会恢复：移除时的提示写明了“固定的版本已取消”）。

**移除** 从不拒绝。它删除本源中该服务方自己的条目（固定或不固定）；若标签、`*`、不带前缀的条目仍会选中它，则写入 `!<source>:<vendor>`。因服务方引用其 shim 而由网关自动安装的服务方会列出这些服务方，且不提供 **移除**。

**固定此版本** 写入 `<source>:<vendor>@<已安装版本>`；已固定的服务方上，**更新到 X** 把固定版本移到最新的可安装版本，**跟随最新版本** 取消固定。新的固定版本替换该服务方之前的固定条目。卡片上每个已加载的 shim 都有自己的启用开关（`shims.disabled`）。

**适配模块 → 来源 → 清单来源**同时编辑这两个键。每个源有一个区块，含“全部服务方”（`<source>:*`）、每个标签和每个服务方的复选框。区块下方的输入框用于添加目录 id 或索引 URL；*移除来源*会删掉该源以及带有其 id 前缀的条目。新的 URL 源在第一次保存后才会读取。修改在点击**保存**之前只是草稿；保存时通过配置保存路径（在配置锁内）写入 `extensions.sources` 和 `extensions.install`，并重载来源。只重建被编辑的源带前缀的条目；其他条目（包括重复项）保持原样。不带前缀的条目（`opendesign`、`tag:tier:free`）读取所有源，所以按原样列出；请在配置文件中修改它。来源列表只要与声明的列表不同就会写入，因此只是隐含默认源的配置会把默认源写出。**重新读取清单**会重新拉取每个索引。

在面板中保存会把配置文件重写为普通 JSON，注释不会保留。被替换的文件以 `<config>.prev` 保存在同一目录：这是上一次网关写入之前的文件，只保留一份，每次保存都会替换，新建文件时不写。网关从不写 `<config>.bak`，那个名字属于 `llm-rosetta gateway migrate --write`（迁移前的原始文件）以及你自己做的备份。编辑器在区块下方会提示这一点。
#### 已移除的键 { #retired-keys }

0.14.0 移除了 0.14.x 开发版的安装路径。网关只读取 `sources`、`install`、`disabled`、`cache_dir`、
`remote_ttl` 与 `strict`，别的都不读。下列键在**加载配置时即被拒绝**，错误为
`config: 'shims.<key>' was removed in 0.14.0: <建议>`。拒绝发生在 `load_gateway_config`（构建运行时配置的那一步）；纯文档加载器 `load_config` 原样返回文件，`llm-rosetta gateway migrate` 因此能读取并改写它。一条错误会列出配置段里所有已移除的键；
值为空（`null`、`[]`、`{}`）的键不算声明，会被接受：

| 已移除的键 | 替代写法 |
|-----------|---------|
| `shims.presets` | `extensions.install` 条目：`alcf` → `argonne:alcf`、`argo` → `argonne:argo`、`asksage` → `argonne:asksage`、`free` → `contrib:tag:tier:free`、`opendesign` → `contrib:opendesign` |
| `shims.include` | `extensions.install` 中显式的 `<source>:<vendor>` 条目；保留的服务方里要关的单个 shim 用 `shims.disabled` |
| `shims.exclude` | `extensions.install` 中的 `!<source>:<vendor>` 条目；单个 shim 用 `shims.disabled` |
| `shims.remotes` | 没有对应写法：显式归档 URL（`ref`、`sha256`、`mirror`、`path`、`token_env`、`refresh`）在索引中没有等价物。请发布一个扩展索引并写进 `extensions.sources`，或把扩展文件夹安装到扩展目录里 |
| `shims.paths` | 没有对应写法：本地 shim 目录不再是源，其中的 `shims.yaml` 也不再被读取。请把目录变成[扩展文件夹](extensions.md)（`llm-rosetta ext new`，再把目录树移进去）并安装，或通过索引发布 |

运行 `llm-rosetta gateway migrate --config config.jsonc`（试运行）再加 `--write`：每个预设变为其选择器；
`include` 变为每个保留服务方一条 `<source>:<vendor>`；`exclude` 变为每个被丢弃服务方一条
`!<source>:<vendor>`；从保留服务方中丢掉的单个 shim 进入 `shims.disabled`。被改写的键之外的注释保持不变。
只有当没有任何条目按 id 或 catalog manifest URL 点名某个源时，才会把它加入已声明的 `extensions.sources`；未知 URL
可能是镜像，所以工具只报告它。`remotes` 或 `paths` 条目无法改写：工具会报告它并以退出码 1 结束，交给人决定。

内置 shim 的计划移除机制（公告、`make check-shim-removals` 与 `shim-removal-check` CI 任务）同样已在 0.14.0
移除；服务方离开 core 走[Shim 归属与成熟度](shim-placement.md)描述的迁移。

!!! warning
    已安装的扩展是加载时就会运行的代码，信任级别等同于发布它的仓库。
    请只添加你信任的源。
## 内置 Shim

LLM-Rosetta 内置 21 个提供方 shim，每个 shim 对应 `packages/llm-rosetta/src/llm_rosetta/shims/builtin/<vendor>/<model-type>/`
下的一个目录。`list_shims()` 会打印当前实际的集合；下表即是该集合。core 只保留模型服务方自己的
API key 通道，以及每种非 chat 格式各一个真实提供方（[Shim 归属](shim-placement.md)）。其余提供方——
包括 0.14 之前内置的 OpenCode、OpenRouter、Qwen、Volcengine、xAI 与 Zhipu——
以相同名称从 contrib 源安装，配置引用它们时会自动安装
（[迁移到 0.14](migrating-to-0.14.md#moved-to-contrib)）。ALCF、AskSage 与 Argo 的 shim 从
argonne 源安装 —— 参见[独立 Shim 包](#standalone-shim-packages)。

| 名称 | 格式 | 默认 Base URL | API Key 环境变量 | 转换规则 |
|------|------|--------------|-----------------|---------|
| `anthropic--messages` | `messages` | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` | — |
| `cohere--chat_completions` | `chat_completions` | `https://api.cohere.com/compatibility/v1` | `COHERE_API_KEY` | — |
| `cohere--embedding` | `cohere` | `https://api.cohere.com` | `COHERE_API_KEY` | — |
| `cohere--rerank` | `cohere` | `https://api.cohere.com` | `COHERE_API_KEY` | — |
| `deepseek--chat_completions` | `chat_completions` | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` | 剥离 `n`、`logit_bias`、`seed`、penalties；声明推理回放（`replay_missing`） |
| `deepseek--open_responses` | `open_responses` | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` | 剥离 `n`、`logit_bias`、`seed` |
| `google--embedding` | `google_generate` | `https://generativelanguage.googleapis.com` | `GOOGLE_API_KEY` | — |
| `google--google_generate` | `google_generate` | `https://generativelanguage.googleapis.com` | `GOOGLE_API_KEY` | — |
| `google--google_interactions` | `google_interactions` | `https://generativelanguage.googleapis.com` | `GOOGLE_API_KEY` | — |
| `jina--embedding` | `jina` | `https://api.jina.ai` | `JINA_API_KEY` | — |
| `jina--rerank` | `jina` | `https://api.jina.ai` | `JINA_API_KEY` | — |
| `minimax--chat_completions` | `chat_completions` | `https://api.minimaxi.com/v1` | `MINIMAX_API_KEY` | 剥离 `logprobs`、`top_logprobs`、`seed`、`stop`；注入 `reasoning_split`；解析 `think` 标签 |
| `minimax--embedding` | `minimax` | `https://api.minimaxi.com` | `MINIMAX_API_KEY` | — |
| `minimax--messages` | `messages` | `https://api.minimaxi.com/anthropic` | `MINIMAX_API_KEY` | — |
| `openai--chat_completions` | `chat_completions` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | — |
| `openai--embedding` | `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | — |
| `openai--open_responses` | `open_responses` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | — |
| `openai--openai_decisions` | `openai_decisions` | `https://api.openai.com` | `OPENAI_API_KEY` | — |
| `typesafe--systemone` | `systemone` | `https://api.typesafe.ai` | `TYPESAFE_API_KEY` | — |
| `voyage--embedding` | `voyage` | `https://api.voyageai.com` | `VOYAGE_API_KEY` | — |
| `voyage--rerank` | `voyage` | `https://api.voyageai.com` | `VOYAGE_API_KEY` | — |

本列给出字段级转换规则。`hoist_late_system_messages()` 会改写对话中途的 system/developer
消息以保持 prompt cache 前缀稳定，多数 `chat_completions` shim 都声明了它，此处不再重复；
每个 shim 的完整声明见其自身的 `transforms.py`。

### 独立 Shim 包 { #standalone-shim-packages }

有五套 shim 维护在各自的仓库中，而不在核心包内：

| 包 | Shim 名称 | 扩展仓库 |
|----|----------|----------|
| ALCF | `alcf_metis--chat_completions`、`alcf_minerva--chat_completions`、`alcf_sophia--chat_completions` | [llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne) |
| Argo | `argo--chat_completions`、`argo--messages`、`argo--open_responses` | [llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne) |
| AskSage | `asksage--chat_completions`、`asksage--messages`、`asksage--open_responses`、`asksage--google_generate`、`asksage--embeddings` | [llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne) |
| Open Design | `opendesign--chat_completions`、`opendesign--open_responses`、`opendesign--messages` | [llm-rosetta-ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib) |
| 免费端点 | `kilo_free--chat_completions`、`llm7--chat_completions`、`opencode_zen_free--chat_completions`、`ovhcloud--chat_completions` | [llm-rosetta-ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib) |

这两个仓库在 0.14 系列早期名为 `llm-rosetta-shim-argonne` 和 `llm-rosetta-shim-contrib`；GitHub 会重定向旧名称，配置里写旧名称仍能解析。

ALCF 与 AskSage 是在 0.14.0 开发周期中引入的，从未出现在任何稳定版的内置集合中；Argo 则自
v0.6.3 起一直作为内置 shim 发布。三者均已在 0.14.0 离开核心。OpenCode 免费通道在 0.14 之后
离开核心，因为上游门禁的变化与发布周期无关——其实测状态见
[OpenCode](providers/opencode.md#public-free-lane)。独立包注册相同的规范 shim
名称，因此提供方的 `shim` 值无需改动 —— 新增的只是源声明。

**在卡片上安装服务方。** **网关 → Shims → 可安装** 按源分组，每个源发布的服务方各有一张卡片，
带服务方的成熟度、版本与标签（见[在管理面板中管理源](#panel)）。**安装**会把 `<source>:<vendor>` 加入
`extensions.install`。手工声明各个包：

| 包 | `extensions.install` 条目 |
|----|---------------------|
| ALCF | `argonne:alcf` |
| Argo | `argonne:argo` |
| AskSage | `argonne:asksage` |
| 免费端点 | `contrib:tag:tier:free` |
| Open Design | `contrib:opendesign` |

**更新。** 已安装的服务方只有在其索引列出本 core 能运行的更新版本时才会前进。服务方卡片写出已安装版本与最新
的可安装版本；已固定的服务方用 **更新到 X**，或重新读取索引即可应用。在 shell 里，`llm-rosetta ext update` 会为每个扩展安装最新的兼容版本。网关把每个
已安装服务方与其源的索引比较，并在该服务方的行上给出结论。

**CI 让源列表与已发布的仓库同步。** `scripts/dev/check_shim_catalog.py` 列出该账号发布的
`llm-rosetta-ext-*` 仓库（`llm-rosetta-shim-*` 是已知的旧名称），与网关已知的源（`SHIM_SOURCES`）对比，并在缺少某个仓库或它已迁移时
打印可直接粘贴的条目。它随每次推送在 `shim-catalog` CI 任务中运行，发现漂移即以非零状态退出。

旧拼写**不再**解析到 shim：`argo--openai_chat`、`argo--anthropic` 和
`argo--openai_responses` 是内置 shim 的别名，独立包只注册规范名称。仍写旧值的配置会在加载时
以 retired-names 错误失败，错误信息写出规范 shim 名称、需要声明的 `extensions.install` 项，以及
改写配置的 `llm-rosetta gateway migrate` 命令；参见 [迁移到 0.14](migrating-to-0.14.md#retired-names)。
