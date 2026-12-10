---
title: 迁移到 0.14
---

# 迁移到 0.14

!!! warning "0.14.0 已移除 `shims.presets`"
    本页记录的是 0.14。其中提到的 `shims.presets`、`shims.include`、`shims.exclude`、`shims.remotes` 与 `shims.paths` 键在 0.14.0 中不再被读取，配置里带着其中任何一个都会在加载时被拒绝。请改在 `extensions.install` 中声明服务方（`argonne:alcf`、`argonne:argo`、`argonne:asksage`、`contrib:tag:tier:free`、`contrib:opendesign`），并运行 `llm-rosetta gateway migrate --config <path>` 改写文件。见[已移除的键](shims.md#retired-keys)。

0.14.0 移除了 0.13.0 为过渡保留一个版本的已弃用导入路径与类别名（epic [#919](https://github.com/Oaklight/llm-rosetta/issues/919)）。被移除的名字会以普通的 `ImportError`、`ModuleNotFoundError` 或 `AttributeError` 失败；[retired-names](#retired-names) 诊断只覆盖提供方、shim 与模型类型名称，不覆盖 Python 导入路径。本页列出已移除的内容、替代写法，以及仍然可用的部分。要改写网关配置和数据库，请使用 [`llm-rosetta gateway migrate`](#llm-rosetta-migrate)；[升级流程](#upgrade-recipe)给出了步骤顺序。

截至 [已移除的 helper 模块、网关存根与 `tool_ops` 别名](#removed-shims) 的各行已针对 `origin/master`（commit `756f084169`）核对。从 [已移除的 facade](#removed-facades) 起的各行已针对 PR [#1656](https://github.com/Oaklight/llm-rosetta/pull/1656) 的 head（commit `0a8c0be374`）核对：每个被移除的名字导入失败或抛出异常，每个替代写法都能导入。

## 已移除的转换器包 {#removed-converter-packages}

| 已移除的导入路径 | 改用 |
| --- | --- |
| `llm_rosetta.converters.openai_chat` | `llm_rosetta.converters.llm.chat_completions` |
| `llm_rosetta.converters.openai_responses` | `llm_rosetta.converters.llm.open_responses` |
| `llm_rosetta.converters.anthropic` | `llm_rosetta.converters.llm.messages` |
| `llm_rosetta.converters.google_genai` | `llm_rosetta.converters.llm.google_generate` |
| `llm_rosetta.converters.google_generate` | `llm_rosetta.converters.llm.google_generate` |
| `llm_rosetta.converters.google_interactions` | `llm_rosetta.converters.llm.google_interactions` |
| `llm_rosetta.converters.embedding` | `llm_rosetta.converters.embeddings` |

`google_generate` 与 `google_interactions` 两行是旧的顶层位置，同名模块现在位于 `converters.llm` 之下。子模块路径跟随其包：`converters.openai_chat.converter` 变为 `converters.llm.chat_completions.converter`。

## 已移除的类名 {#removed-class-names}

| 已移除的名字 | 改用 |
| --- | --- |
| `OpenAIChatConverter` | `ChatCompletionsConverter` |
| `AnthropicConverter` | `MessagesConverter` |
| `GoogleGenAIConverter` | `GoogleGenerateConverter` |
| `GoogleConverter` | `GoogleGenerateConverter` |

这四个名字已从 `llm_rosetta`、`llm_rosetta.converters`、`llm_rosetta.converters.llm` 以及规范包（`converters.llm.chat_completions`、`converters.llm.messages`、`converters.llm.google_generate`）中移除。替代名从相同位置导入。`ChatCompletionsConverter` 与 `MessagesConverter` 也从 `llm_rosetta.converters.llm.<format>` 导出。

## 已移除的 ops 与 stream-context 别名 {#removed-ops-aliases}

| 已移除的名字 | 改用 |
| --- | --- |
| `OpenAIChatConfigOps`、`OpenAIChatContentOps`、`OpenAIChatMessageOps`、`OpenAIChatToolOps` | `converters.llm.chat_completions` 中的 `ChatCompletions*Ops` |
| `AnthropicConfigOps`、`AnthropicContentOps`、`AnthropicMessageOps`、`AnthropicToolOps` | `converters.llm.messages` 中的 `Messages*Ops` |
| `OpenAIResponsesConfigOps` | `OpenResponsesConfigOps` |
| `OpenAIResponsesContentOps` | `OpenResponsesContentOps` |
| `OpenAIResponsesMessageOps` | `OpenResponsesMessageOps` |
| `OpenAIResponsesToolOps` | `OpenResponsesToolOps` |
| `OpenAIResponsesStreamContext` | `OpenResponsesStreamContext` |

`OpenResponses*` 位于 `llm_rosetta.converters.llm.open_responses`。`OpenAIResponsesConverter` 是真实的类（Open Responses 转换器的 OpenAI profile），**没有**被移除。

## 已移除的 helper 模块、网关存根与 `tool_ops` 别名 {#removed-shims}

在 [#1647](https://github.com/Oaklight/llm-rosetta/pull/1647) 中移除。这些 shim 曾声明保留到 0.16.0，现在 0.14.0 即移除。导入已移除的路径会抛 `ModuleNotFoundError`。

| 已移除的导入路径 | 改用 |
| --- | --- |
| `llm_rosetta.converters.base.helpers.cache_breakpoints` | `llm_rosetta.ir.primitives.cache_breakpoints` |
| `llm_rosetta.converters.base.helpers.image_limit` | `llm_rosetta.ir.primitives.image_limit` |
| `llm_rosetta.converters.base.helpers.system_message_hoist` | `llm_rosetta.ir.primitives.system_message_hoist` |
| `llm_rosetta_gateway.auth` | `llm_rosetta_gateway.middleware.auth` |
| `llm_rosetta_gateway.headers` | `llm_rosetta_gateway.middleware.headers` |
| `llm_rosetta_gateway.embeddings` | `llm_rosetta_gateway.pipelines.embeddings` |
| `llm_rosetta_gateway.migrations` | `llm_rosetta_gateway.maintenance.migrations` |

| 已移除的 `llm_rosetta.tool_ops` 函数 | 改用 |
| --- | --- |
| `to_openai_chat` | `to_chat_completions` |
| `from_openai_chat` | `from_chat_completions` |
| `to_openai_responses` | `to_open_responses` |
| `from_openai_responses` | `from_open_responses` |
| `to_anthropic` | `to_messages` |
| `from_anthropic` | `from_messages` |

`tool_ops.to_provider` 及其他以 provider 为键的函数不再接受旧的 provider 拼写（`openai_chat`、`anthropic`、`google-genai`，以及[提供方类型](#provider-types)表中的其余名字）。它们抛 `ValueError`，消息会写出替代名，例如 `'openai_chat' was renamed to 'chat_completions' in 0.14 and the old spelling is no longer accepted (use 'chat_completions')`。

## 已移除的 facade（P4） {#removed-facades}

在 [#1648](https://github.com/Oaklight/llm-rosetta/pull/1648) 中移除。每个模块都只是右侧规范模块的星号再导出。它们在 0.13.0 中都不存在，因此没有已发布的导入路径被破坏；导入其中任何一个都会抛出 `ModuleNotFoundError`（`ImportError` 的子类）。

| 已移除的导入路径 | 改用 |
| --- | --- |
| `llm_rosetta.converters.base.helpers.tool_group` | `llm_rosetta.ir.primitives.tool_group` |
| `llm_rosetta.converters.base.helpers.truncate` | `llm_rosetta.ir.primitives.truncate` |
| `llm_rosetta.converters.base.tools.call_unwind` | `llm_rosetta.ir.primitives.call_unwind` |
| `llm_rosetta.converters.base.tools.allowed_tools` | `llm_rosetta.ir.tools.allowed_tools` |
| `llm_rosetta.converters.base.tools.batch` | `llm_rosetta.ir.tools.batch` |
| `llm_rosetta.converters.base.tools.call_id` | `llm_rosetta.ir.tools.call_id` |
| `llm_rosetta.converters.base.tools.error_marker` | `llm_rosetta.ir.tools.error_marker` |
| `llm_rosetta.converters.base.tools.intrinsic` | `llm_rosetta.ir.tools.intrinsic` |
| `llm_rosetta.converters.base.tools.orphan_fix` | `llm_rosetta.ir.tools.orphan_fix` |
| `llm_rosetta.converters.base.tools.strict_mode` | `llm_rosetta.ir.tools.strict_mode` |
| `llm_rosetta_gateway.middleware.sanitize` | `llm_rosetta_gateway.observability.sanitize` |

`from llm_rosetta.converters.base.tools import batch`、`intrinsic` 以及 `helpers.tool_group` 现在会抛出 `ImportError`：这三者是模块属性，不是包 `__init__` 导出的名字。`converters.base.helpers` 与 `converters.base.tools` 自己导出的名字不变。星号再导出过去连带泄露、但包 `__init__` 从未导出的名字（`ToolGroup`、`group_tools`、`tool_call_group`、`report_loss`、`report_drop`、`ToolChoice`、`ToolRef`、`truncate_with_digest`、`history_native_calls`、`UNANSWERED_TOOL_CALL`）现在只能从 `llm_rosetta.ir.*` 下导入。

## 已移除的名称别名（P5） {#removed-name-aliases}

在 PR [#1656](https://github.com/Oaklight/llm-rosetta/pull/1656) 中移除。别名表已删除；已退役的提供方类型或 shim 名称不会再被翻译，而是经由 [retired-names](#retired-names) 表抛出错误，写出替代名称，并以迁移命令结尾。

| 已移除的名字 | 改用 |
| --- | --- |
| `llm_rosetta.provider_names`（模块） | 直接传规范名称；不再有需要规范化的步骤 |
| `canonical_provider_name`、`canonical_shim_name`、`normalize_provider_name` | 从 [retired-names](#retired-names) 表中查规范名称 |
| `warn_legacy_provider_names`、`warn_legacy_shim_names` | 无；退役名称会直接抛错 |
| `LEGACY_PROVIDER_ALIASES`、`LEGACY_SHIM_ALIASES` | `llm_rosetta.retired_names.RETIRED_NAMES` |
| `legacy_names`（含 `llm_rosetta.api` 中的导出） | `llm_rosetta.retired_names.RETIRED_NAMES` |
| `ProviderType` 中的旧成员 | 规范格式名 |

这些名字已从 `llm_rosetta`、`llm_rosetta.api` 与 `llm_rosetta.fidelity` 中移除。会抛错的边界有：`get_converter_for_provider`、`ConversionPipeline`、`convert`、`convert_response`、embedding 转换器、`ProviderShim`、`provider.yaml` 的 format，以及网关配置。

网关在加载配置时不再改写退役名称，因此仍写着退役名称的配置无法启动。错误信息写出文件与键名，安装了网关时以迁移命令结尾，例如：

```text
llm-rosetta-gateway: error: config.jsonc: providers.p.type: 'openai_chat' was renamed to 'chat_completions' in 0.14 and the old spelling is no longer accepted (use 'chat_completions'); run 'llm-rosetta gateway migrate --config <path>' (add --write to apply), see the migration guide (https://llm-rosetta.readthedocs.io/en/latest/guide/migrating-to-0.14/)
```

`llm-rosetta gateway migrate` 随网关发行版提供。在只装了 core 的环境中（没有 `llm-rosetta-gateway` 的库），退役名称错误改以 `see the migration guide (<url>)` 结尾，因为那里没有该命令可运行。该句子是 `llm_rosetta.retired_names.MIGRATE_HINT`。

进程以退出码 1 结束，不打印 traceback。在代码里，该异常是 `RetiredConfigName`（`ValueError` 的子类），消息格式为 `<配置文件>: <json 路径>: <retired-names 消息>`。

拒绝发生在任何写入之前。`config_version` 较旧的配置如果同时写有退役名称，不会被改写，也不会生成 `.pre-migration.bak`：在你运行迁移命令之前，文件保持原样。按 face 的 shim 值（`embeddings_shim`、`decisions_shim`，以及 `embeddings:` 块内的同名键）与 `shim:` 一样被检查：`openai`、`openai_chat` 这类退役值会带着路径 `providers.<name>.embeddings_shim` 报错。拼写错误但不是退役名称的值不给改名提示，并把该端点当作未知 shim 禁用。

## 已移除的 shim 声明（P6） {#removed-shim-declarations}

在 PR [#1656](https://github.com/Oaklight/llm-rosetta/pull/1656) 中移除。`ProviderShim(...)` 会抛出写明替代写法的 `TypeError`，loader 会拒绝仍使用旧键的 `provider.yaml`。

| 已移除的 `ProviderShim` 关键字 | 改用 |
| --- | --- |
| `base` | `format` |
| `from_transforms` | `pre_ir_transforms` |
| `to_transforms` | `post_ir_transforms` |
| `default_base_url` | `connection=ConnectionConfig(base_url=...)` |
| `default_api_key_env` | `connection=ConnectionConfig(api_key_env=...)` |
| `models_path`、`default_path`、`model_id_field` | `connection=ConnectionConfig(<同名>=...)` |
| `supports_custom_tools` | `tools=ToolsConfig(custom_tools=...)` |
| `max_tool_description_length` | `tools=ToolsConfig(max_description_length=...)` |
| `tool_search_mode` | `tools=ToolsConfig(search_mode=...)` |
| `multimodal_tool_result` | `tools=ToolsConfig(multimodal_result=...)` |

| 已移除的 `provider.yaml` 键 | 改用 |
| --- | --- |
| `base:` | `format:` 与 `model_type:` |
| `default_base_url:` | `connection.base_url` |
| `default_api_key_env:` | `connection.api_key_env` |
| 写在顶层的连接键（`base_url`、`models_path`、`default_path`、`model_id_field`、`auth_header`、`keyless`、`token_command`，以及 `ConnectionConfig` 的其他字段） | 放到 `connection:` 下的同名键 |
| `supports_custom_tools`、`max_tool_description_length`、`tool_search_mode`、`multimodal_tool_result`、`tool_groups`、`intrinsic_tools` | `tools.custom_tools`、`tools.max_description_length`、`tools.search_mode`、`tools.multimodal_result`、`tools.tool_groups`、`tools.intrinsic_tools` |
| 导出 `from_transforms` / `to_transforms` 的 `transforms.py` | `pre_ir_transforms` / `post_ir_transforms` |

```yaml
# 之前
name: deepseek
format: chat_completions
default_base_url: https://api.deepseek.com
default_api_key_env: DEEPSEEK_API_KEY

# 之后
name: deepseek
model_type: llm
format: chat_completions
connection:
  base_url: https://api.deepseek.com
  api_key_env: DEEPSEEK_API_KEY
```

同一步骤中移除的其他内容：

| 已移除的名字 | 改用 |
| --- | --- |
| `llm_rosetta.shims.provider_shim.resolve_base`（以及 `llm_rosetta.resolve_base`） | `resolve_format` |
| `llm_rosetta.shims.transforms`（模块） | `llm_rosetta.contracts.transform` |
| `llm_rosetta.ir.tools.fix_orphaned_tool_calls_ir` | `normalize_tool_pairing` |
| `GoogleInteractionsToolOps.ir_function_call_to_p`、`ir_function_result_to_p` | `ir_tool_call_to_p`、`ir_tool_result_to_p` |

`ProviderShim` 的三个只读属性曾为读取方保留，PR [#1661](https://github.com/Oaklight/llm-rosetta/pull/1661) 将其移除。读取其中任何一个都会抛 `AttributeError` 并写出替代项：

| 已移除的属性 | 改用 |
| --- | --- |
| `ProviderShim.base` | `ProviderShim.format` |
| `ProviderShim.default_path` | `ProviderShim.connection.default_path` |
| `ProviderShim.max_tool_description_length` | `ProviderShim.tools.max_description_length` |

管理面板的 shim 编辑器现在用 loader 自己的检查来校验保存的 `provider.yaml`，因此对 `base:` 给出与 loader 相同的拒绝信息。

## 已移除的模型类型写法（P7） {#removed-model-type-spellings}

在 PR [#1656](https://github.com/Oaklight/llm-rosetta/pull/1656) 中移除。`retired_names.ALIASES_ENABLED` 与模型类型别名辅助项（`LEGACY_MODEL_TYPES`、`canonical_model_type`、`legacy_model_type`）已删除：retired-names 表的每一行都会抛错，没有开关。模型类型名称是 `llm`、`embeddings`、`rerank` 与 `decisions`。

已退役的模型类型会在以下位置失败，并写出替代名称与迁移命令：类型化转换器注册表与管道、`ProviderShim(model_type=...)`、`provider.yaml` 的 `model_type` 及其 `embedding:` 块、用量读取器、保真度检查器、配置中的 `type:` 与 `capabilities:`、管理面板的模型编辑器，以及 `/models` 上的 `?type=`（HTTP 400）。

网关配置加载器不再读取下列键；每一项都会在加载时失败，并写出替代它的键名。

| 已移除的配置键 | 改用 |
| --- | --- |
| `embedding_providers` | `embeddings_providers` |
| `embedding_models` | `embeddings_models` |
| `default_embedding_format` | `default_embeddings_format` |
| 提供方的 `embedding_format`、`embedding_path`、`embedding_shim`、`embedding_enabled`，或其 `embedding:` 块 | `embeddings_format`、`embeddings_path`、`embeddings_shim`、`embeddings_enabled`，或 `embeddings:` 块 |
| `decision_*` 与 `default_decision_*` 对应项 | `decisions_*` 与 `default_decisions_*` |
| 模型的 `"type": "embedding"` / `"decision"`，或 `capabilities` 中的这种写法 | `"embeddings"` / `"decisions"` |

带版本号的 `config_version` 迁移仍会升级比当前版本更旧的文档，因为它们通过 retired-names 表读取历史写法。只有已经处于当前版本的文档才会因旧写法被拒绝。以当前名称书写的段（`embeddings_providers`、`rerank_providers`）仍然可读。

## 用量账本中的退役标签（P8） {#ledger-tags}

在 PR [#1656](https://github.com/Oaklight/llm-rosetta/pull/1656) 中移除。`openai_chat`、`openai_responses`、`anthropic` 与 `google` 不再是 `STANDARD_SHAPES` 或 `ADDITIVE_CACHE_STANDARDS`（`llm_rosetta.contracts.usage`）的行。用量词汇表只列当前标准：`chat_completions`、`open_responses`、`messages`、`google_generate`。

以退役标签写入的数据库行不会被误读，也不会让网关无法启动。对这样的行，`shape_for` 返回 `None`，`cache_is_additive` 返回 `False`，因此启动时的总量修复会保持该行总量为旧写入方存下的值。`backfill_total_tokens` 记录一条警告，写出这类行的数量、退役标签和命令 `llm-rosetta gateway migrate --db`。运行该命令即可改写标签，见[下文](#llm-rosetta-migrate)。

## 扩展契约迁入 `llm_rosetta.contracts` {#contracts-home}

在 PR [#1659](https://github.com/Oaklight/llm-rosetta/pull/1659)（issue [#1657](https://github.com/Oaklight/llm-rosetta/issues/1657)）中变更。宿主或 shim 作者所依赖的模块现在集中在一个包 `llm_rosetta.contracts` 中；见 [core 接口](../api/index.md#the-core-surface)。旧路径中只有 `llm_rosetta.routing`、`llm_rosetta.capabilities` 与 `llm_rosetta.shims.provider_shim` 在 0.13.0 中发布过，而 0.14.0 连这三个兼容路径也移除了，因此下表所有路径都无法解析。其余路径只存在于 0.14 开发版，从来没有转发模块。

| 旧路径 | 新路径 | 旧路径的处理 |
| --- | --- | --- |
| `llm_rosetta.transforms`（含 `.body` 与 `.ir`） | `llm_rosetta.contracts.transform` | 已移除 |
| `_NamedTransform`、`_NamedIRTransform` | `llm_rosetta.contracts.transform.NamedTransform`、`NamedIRTransform` | 已改名；新名字是公开的 |
| `llm_rosetta.shims.auth_exchange` | `llm_rosetta.contracts.auth` | 已移除 |
| `llm_rosetta.shims.quota_probe` | `llm_rosetta.contracts.quota` | 已移除 |
| `llm_rosetta.observability.usage`（及其子模块） | `llm_rosetta.contracts.usage`（只导入包本身） | 已移除。`llm_rosetta.observability` 本身上的用量名字仍可解析，指向 `contracts.usage` 中的对象。 |
| `llm_rosetta.routing` | `llm_rosetta.contracts.routing` | 0.14.0 移除。在 0.13.0 中它是转发 `ProviderType`、`ResolvedRoute`、`Router` 的兼容模块。 |
| `llm_rosetta.capabilities` | `ProviderShim`、`ReasoningCapability`：`llm_rosetta.contracts.shim`。`ConversionContext`：`llm_rosetta.converters.base`。能力 pass 在转换管道内部运行，没有公开路径。 | 0.14.0 移除。在 0.13.0 中它是转发 0.13.0 十二个名字的兼容模块。 |
| `llm_rosetta.types.ir.extensions` | `llm_rosetta.ir.model.extensions_experimental` | 0.14.0 移除。在 0.13.0 中它是转发十个 0.13.0 名字的兼容模块（它在 0.13.0 中已被弃用）。 |
| `llm_rosetta.shims.providers`（0.13.0 的 loader） | `load_providers`、`get_model_list_transform`、`register_shim`：`llm_rosetta.api`。`load_providers_from_dir`：`llm_rosetta.shims`。`ProviderShim`、`ReasoningCapability`：`llm_rosetta.contracts.shim`。`register_model_list_transform`、`ModelListTransform`：没有公开位置（由 shim 在 `transforms.py` 中导出 `model_list_transform`）。 | 0.13.0 兼容转发模块，转发八个 0.13.0 名字（PR [#1668](https://github.com/Oaklight/llm-rosetta/pull/1668)）。每个名字第一次被访问时曾发出 `DeprecationWarning`，导入包本身不发。0.14.0 移除。 |
| `llm_rosetta.capabilities.description_limit`、`.enforcement`、`.intrinsic_history`、`.tool_names` | 无：这些 pass 是内部实现（`llm_rosetta.ir.passes`） | 已移除 |
| 从 `llm_rosetta.shims.provider_shim` 导入的 `ProviderShim`、`ConnectionConfig`、`ToolsConfig`、`ReasoningCapability`、`VendorManifest`、`QuotaDeclaration`、`BatchDeclaration`、`SoftErrorPattern`、`TYPE_PARAM_KEYS` 及字面量类型 | `llm_rosetta.contracts.shim` | 这些再导出在 0.14.0 移除；请改从 `llm_rosetta.contracts.shim` 导入同一批对象。注册表函数（`register_shim`、`get_shim`、`list_shims` 等）仍在 `llm_rosetta.shims.provider_shim`。 |
| `llm_rosetta.api` 中的 `SURFACE_VERSION` | `llm_rosetta.contracts.SURFACE_VERSION` | `llm_rosetta.api` 再导出同一个对象；无需修改 |

shim 包的 `transforms.py`、`auth.py` 与 `quota.py` 只能从 `llm_rosetta.contracts` 导入；见 [shim 可以导入什么](shims.md#what-a-shim-may-import)。

shim 包要和 core 一起升级。shim 包（`alcf`、`argo`、`asksage`、`free`、`opendesign`）不在 PyPI 上：网关通过 `extensions.install` 从它们的 GitHub 仓库安装（见 [shim 指南](shims.md)）。为更早的 0.14 开发版构建的副本会导入已经不存在的 `llm_rosetta.transforms` 或 `llm_rosetta.shims.auth_exchange`；加载器会跳过这个包，并记录一条 WARNING，写明缺失的模块并提示升级 shim 包，网关则在没有这些 shim 的情况下运行。升级 core 后，请在管理面板中该包的卡片上更新它，或刷新安装条目。

`llm-rosetta gateway migrate --scan`（PR [#1658](https://github.com/Oaklight/llm-rosetta/pull/1658)）把对本表中已移除路径的导入报告为 `import` 条目，并写出替代路径。只有在已安装的 core 中无法解析的路径才会被报告。本表中的每个路径现在都无法解析，所以扫描会报告它找到的每一个。要直接在源码中查找：

```bash
grep -rnE "llm_rosetta\.(transforms|shims\.(auth_exchange|quota_probe)|observability\.usage|routing|capabilities)\b|\b_Named(IR)?Transform\b" .
```

本节各行已针对 PR #1659 的 head（commit `cdc6354af3`，版本 `0.14.0.dev35`）核对：每个已移除路径都没有模块 spec，每个新路径都能导入。

## 迁往 contrib 的 shim 提供方 {#moved-to-contrib}

有 15 个提供方离开 core，迁入
[contrib 扩展仓库](https://github.com/Oaklight/llm-rosetta-ext-contrib)
（[#1660](https://github.com/Oaklight/llm-rosetta/issues/1660)）；决定谁留在 core 的规则见
[Shim 归属](shim-placement.md)。多数 shim 名称没有变；四个 0.13 裸名后来改为带格式限定的名称，
迁移命令会改写它们：

| 提供方 | Shim 名称 | 离开 core 的原因 |
|--------|-----------|------------------|
| `opencode` | `opencode--chat_completions`、`opencode--messages`、`opencode--open_responses`（额度探测 `opencode_go`） | 订阅通道 |
| `openai_chatgpt` | `openai_chatgpt--open_responses`（额度探测 `openai_codex`） | OAuth（Sign in with ChatGPT） |
| `antigravity` | `antigravity--acp` | agent CLI 通道 |
| `kilo`、`openrouter`、`groq`、`nvidia`、`siliconflow`、`modelscope` | `kilo--chat_completions`；`openrouter--chat_completions`、`--messages`、`--open_responses`、`--rerank`；`groq--chat_completions`；`nvidia--chat_completions`；`siliconflow--chat_completions`、`--embedding`、`--rerank`；`modelscope--chat_completions` | 聚合商与托管端点 |
| `zhipu`、`zai`、`xai`、`qwen`、`moonshot`、`volcengine` | `zhipu--chat_completions`、`zhipu--embedding`、`--rerank`；`zai--chat_completions`、`--messages`、`--embedding`、`--rerank`；`xai--chat_completions`；`qwen--chat_completions`；`moonshot--chat_completions`；`volcengine--chat_completions`、`--open_responses`、`--embedding` | 先在 contrib 起步、具备晋升资格的模型服务方 |

**网关。** 配置中引用了上述 shim 之一——提供方的 `type:` / `shim:` / 键名、类型化端点
（`embeddings_shim`、`embeddings: {shim}` 块）、旧式 `<type>_providers` 条目，或
`quota.probe: openai_codex`——**不会**再被网关自动安装：这个隐式安装是扩展拆分刚推出时
加的一个出于善意的向后兼容垫片，现已撤销。请自行声明 `extensions.install: ["<vendor>"]`，
或运行 `llm-rosetta ext install <vendor>`。已禁用提供方的引用同样计入扫描，因此重新启用
该提供方时，只要你已经声明了安装，就能找到对应服务方。`openai--*` 提供方上的
`quota.probe: openai_codex` 会解析到 `openai_chatgpt` 现在携带的探测——前提是已安装。
没有声明安装时，网关每次 apply 都会记录一条 WARNING，列出每个被引用但未注册的服务方、
它发布在哪个源，以及能解决它的安装命令或 `extensions.install` 条目——并建议如果该配置条目
已不再需要，不如直接删除。这条文案，经由
`llm_rosetta_gateway.shims.catalog.external_vendor()`，也正是管理面板上 provider 列表
显示 `missing_external_shim` 时用的同一句话，不论该服务方是从 core 搬出去的（本表），
还是本来就在外部（`alcf`、`argo`、`asksage`、`opendesign`、免费层组——两张表各自保留
自己的数据，但共用这一处查询与这一条警告）。你自己声明的 `extensions.install` 条目不受影响：
它仍按原来的方式解析，针对已声明或默认的源；`shims.disabled` 开关、manifest 里没有该
服务方、或安装失败，仍然会被点名为原因。只经由类型化端点（`embeddings_shim:
siliconflow--embedding`）丢失的提供方，会以同样的措辞禁用该端点。在 `shims.strict:
true` 下，安装失败与任何源失败一样会中止加载。

**库。** `get_converter_for_provider("opencode--chat_completions")` 以及 shim 指向已迁移提供方的
`ConversionPipeline` 会抛出 `ValueError`，其中写明扩展仓库 `llm-rosetta-ext-contrib`。不经网关使用这些
shim 时，把该服务方作为扩展安装：`llm-rosetta ext install <vendor>`。`llm_rosetta` 在导入时加载已安装的扩展；之后再安装时，调用 `llm_rosetta.extensions.load_extensions()` 来拾取。
这张表是 `llm_rosetta.retired_names.MOVED_VENDORS`。

**`llm-rosetta gateway migrate`。** `--config` 会把裸名 `xai`、`qwen`、`zhipu`、`moonshot`
改写成对应的限定 shim 名称，并添加相应的 `extensions.install` 选择器。`--scan` 仍把每个
已迁移的名字报告为 `note`——包括探测 id `openai_codex` 与 `opencode_go`，以及作为完整
`type`/`shim` 值、提供方键名或 `install` 条目出现的这些裸名——
（“now in the contrib extension repository; install it with `llm-rosetta ext install
<vendor>` or declare extensions.install”），不计入退出码。

## 已退役的扩展路径 {#retired-extension-paths}

0.14.0 用[扩展](extensions.md)取代了 0.13 的插件机制（epic [#1703](https://github.com/Oaklight/llm-rosetta/issues/1703)）。移除了什么、该怎么做：

| 已移除 | 改用 |
|---------|-------------|
| `llm_rosetta.shim_providers` entry point 组和 `register_shims` 可调用对象 | 带 `plugin.yaml` 的扩展文件夹，以 `llm_rosetta_ext.<id>` 导入，并使用 `llm_rosetta.extensions` entry point 组。`llm-rosetta ext new <id>` 生成脚手架；`llm-rosetta ext migrate` 把旧的 shim 目录树移到目录树契约上。仍在已退役组里声明 entry point 的包不会运行；`llm-rosetta ext doctor` 与 `llm-rosetta gateway migrate` 会报告它，并指向 `ext new`。 |
| `shims.paths` 以及目录可以携带的 `shims.yaml` | 装进扩展目录的扩展文件夹，或在 `extensions.sources` 里列出的扩展索引。带有非空 `shims.paths` 的配置会在加载时被拒绝。 |
| 脚手架的外部“包外壳”（`shims new --package`：`pyproject.toml`、entry point、CI、README） | `llm-rosetta ext new`，它写出文件夹、`plugin.yaml` 和 `pyproject.toml`。 |
| 作为 `dist` 分支上 `manifest.json` 发布的 manifest 源（`llm_rosetta.contracts.shim_manifest`） | 扩展索引 `index.json`，每个版本一个 wheel（`llm_rosetta.contracts.extension` 以及 `llm_rosetta.api`：`load_index`、`install_from_index`）。 |
| `llm-rosetta-gateway shims new`、`shims check`、`shims migrate` | `llm-rosetta ext new`、`ext check`、`ext migrate`；内置 shim 用 `scripts/dev/new_shim.py`。 |

从配置里去掉某个源或整个 `shims` 段时，已安装的扩展仍保持已安装；选择决定的是安装什么和保持更新什么，而不是加载什么。

## 命令面 {#command-surface}

网关发行版只提供一个控制台脚本 `llm-rosetta-gateway`。其余命令由 `llm-rosetta` 分发器（core）运行；见 [CLI 参考](../gateway/cli.md)。

| 之前 | 现在 |
|--------|-----|
| `llm-rosetta-usage` | `llm-rosetta gateway usage` |
| `llm-rosetta-migrate` | `llm-rosetta gateway migrate` |
| `llm-rosetta-gateway set-password` | `llm-rosetta gateway password`（旧写法仍被接受） |
| `python -m llm_rosetta_gateway` | `llm-rosetta serve` 或 `llm-rosetta-gateway` |

旧的顶层名称没有转发。`llm-rosetta-gateway [选项]` 仍会启动服务器，`llm-rosetta-gateway <verb>` 仍会运行网关的动词。

## 0.14.0 移除 {#removed-in-0140}

这九个 0.13.0 转发器已不存在：导入其中任何一个都会抛 `ModuleNotFoundError`，对 `llm_rosetta.shims.provider_shim` 上数据类名字的访问会抛 `AttributeError`。它们列在 `llm_rosetta/_tiers.py`（`REMOVED`）中，因此公开 API 差异会把每一个都记录为已确认的移除：

- `llm_rosetta.auto_detect`（已按内容拆分；`detect_provider`、`get_converter_for_provider`、`convert`、`convert_response` 和 `ProviderType` 都可以从 `llm_rosetta` 导入）
- `llm_rosetta.capabilities`、`llm_rosetta.routing`
- `llm_rosetta.converters.base.context`
- `llm_rosetta.types.ir`（及 `.extensions`），替代位置是 `llm_rosetta.ir.model`
- `llm_rosetta.shims.provider_shim`（数据类的再导出）和 `llm_rosetta.shims.providers`（按名称）
- `llm_rosetta.gateway`、`llm_rosetta.observability`（按名称）

在网关一侧，非空的 `shims.presets`、`include`、`exclude`、`remotes` 或 `paths` 会在加载时被拒绝，错误中写明 “removed in 0.14.0”；`llm-rosetta gateway migrate --config <path>` 会改写文件。

## 在代码中查找旧名字 {#find-old-names}

```bash
grep -rnE "converters\.(openai_chat|openai_responses|anthropic|google_genai|google_generate|google_interactions|embedding)\b|\b(OpenAIChat|Anthropic)(Converter|(Config|Content|Message|Tool)Ops)\b|\bGoogle(GenAI)?Converter\b|\bOpenAIResponses(Config|Content|Message|Tool)Ops\b|\bOpenAIResponsesStreamContext\b" .
```

## 仍然可用的部分 {#still-works}

- **持久化的内部键**不会改名：`provider_metadata` 标签 `openai_chat`、`google`、`anthropic`，转换器标签，原生工具定义，以及已提交的基准基线，有意保留旧写法。
- **已退役的提供方、shim 与模型类型名称**（见下节）不再解析。它们会抛错，错误信息写出替代名称。

## 已退役的名字 {#retired-names}

`llm_rosetta.retired_names.RETIRED_NAMES` 列出 37 个早先版本改过名的名字，每一行说明该名字变成了什么。这张表是错误表，不是别名表：每一行都会抛 `ValueError`，不做任何翻译，例如：

```text
'openai_chat' was renamed to 'chat_completions' in 0.14 and the old spelling is no longer accepted (use 'chat_completions'); run 'llm-rosetta gateway migrate --config <path>' (add --write to apply), see the migration guide (https://llm-rosetta.readthedocs.io/en/latest/guide/migrating-to-0.14/)
```

对于已迁入外部包的 shim，消息还会写出需要声明的 `extensions.install` 选择器。每条退役名称错误都以迁移命令结尾（`retired_names.MIGRATE_HINT`），网关的配置检查也一样。

### 提供方类型与格式 {#provider-types}

提供方条目的 `type:` 值，以及 `convert()`、`ConversionPipeline`、`get_converter_for_provider` 的 `format` 参数。

| 旧名字 | 替代 |
| --- | --- |
| `google` | `google_generate` |
| `google-genai` | `google_generate` |
| `openai_chat` | `chat_completions` |
| `openai_responses` | `openai--open_responses` |
| `anthropic` | `messages` |
| `openai-chat` | `chat_completions` |
| `openai-responses` | `openai--open_responses` |
| `open-responses` | `open_responses` |
| `google-interactions` | `google_interactions` |

### Shim 名称 {#shim-names}

提供方条目的 `shim:` 值。`extensions.install` 一列是该 shim 已作为外部包发布时需要声明的选择器。

| 旧名字 | 替代 | `extensions.install` |
| --- | --- | --- |
| `openai` | `openai--chat_completions` |  |
| `deepseek` | `deepseek--chat_completions` |  |
| `google` | `google--google_generate` |  |
| `google_generate` | `google--google_generate` |  |
| `google_interactions` | `google--google_interactions` |  |
| `openai_responses` | `openai--open_responses` |  |
| `anthropic` | `anthropic--messages` |  |
| `argo--openai_chat` | `argo--chat_completions` | `argonne:argo` |
| `argo--openai_responses` | `argo--open_responses` | `argonne:argo` |
| `minimax--openai_chat` | `minimax--chat_completions` |  |
| `openrouter--openai_chat` | `openrouter--chat_completions` |  |
| `volcengine--openai_chat` | `volcengine--chat_completions` |  |
| `volcengine--openai_responses` | `volcengine--open_responses` |  |
| `argo--anthropic` | `argo--messages` | `argonne:argo` |
| `minimax--anthropic` | `minimax--messages` |  |
| `openrouter--anthropic` | `openrouter--messages` |  |
| `alcf--metis` | `alcf_metis--chat_completions` | `argonne:alcf` |
| `alcf--minerva` | `alcf_minerva--chat_completions` | `argonne:alcf` |
| `alcf--sophia` | `alcf_sophia--chat_completions` | `argonne:alcf` |
| `asksage--anthropic` | `asksage--messages` | `argonne:asksage` |
| `asksage--openai_chat` | `asksage--chat_completions` | `argonne:asksage` |
| `asksage--openai_responses` | `asksage--open_responses` | `argonne:asksage` |
| `moonshot` | `moonshot--chat_completions` | `contrib:moonshot` |
| `qwen` | `qwen--chat_completions` | `contrib:qwen` |
| `xai` | `xai--chat_completions` | `contrib:xai` |
| `zhipu` | `zhipu--chat_completions` | `contrib:zhipu` |

### 模型类型 {#model-types}

模型类型的写法跟随其端点。

| 旧名字 | 替代 |
| --- | --- |
| `embedding` | `embeddings` |
| `decision` | `decisions` |

## `llm-rosetta gateway migrate` {#llm-rosetta-migrate}

`llm-rosetta gateway migrate` 是 `llm-rosetta-gateway` 发行版的命令（早先的 0.14 开发版把它作为控制台脚本 `llm-rosetta gateway migrate` 发布，该脚本已移除）。它改写网关配置中的退役名称，改写 `gateway.db` 中持久化的标签，并扫描源码中的退役名称。它只读取 `llm_rosetta.retired_names`，因此别名表删除后仍可使用；它从不猜测：无法映射的名称会被报告，并原样保留。

```bash
llm-rosetta gateway migrate --config config.jsonc                  # 试运行：输出 diff 与报告
llm-rosetta gateway migrate --config config.jsonc --write          # 先做 .bak 副本，再改写
llm-rosetta gateway migrate --db /var/lib/llm-rosetta --write      # gateway.db，或其所在目录
llm-rosetta gateway migrate --config config.jsonc --check          # 有待改写项时退出码为 3
llm-rosetta gateway migrate --scan src/                            # 仅提示，不修改任何文件
```

`--config`、`--db` 与 `--scan` 可重复使用。三者都不给时，命令会查找网关的配置文件。

**配置。** 编辑在文本层面进行：被改写名称之外的注释、键顺序与排版保持不变。它改写已退役的 `type:` 与 `shim:` 值、模型的 `type:` 与 `capabilities:` 项、`embedding_*` 与 `decision_*` 的键和段（改为复数名），并在 shim 已迁入独立包时添加 `extensions.install` 项。它还会把已退役的 `shims.presets`、`include`、`exclude` 键改写成 `extensions.install` 选择器和 `shims.disabled`；`remotes` 或 `paths` 条目没有对应的改写，只会被报告。例如 `"type": "openai_chat"` 变为 `"type": "chat_completions"`，`"shim": "argo--openai_chat"` 变为 `"argo--chat_completions"` 并添加 `"extensions": {"install": ["argonne:argo"]}`，`embedding_providers` 变为 `embeddings_providers`。

**数据库。** 它改写 `request_log.source_provider`、`request_log.target_provider`、`error_dumps.source_provider` 与 `error_dumps.target_provider` 中的退役标签：退役的格式名，以及值 `embedding`（改为 `embeddings`）。它还把 `metrics.counters.by_source_provider["embedding"]` 合并进 `embeddings`。`by_target_provider` 中的 `embedding` 键只作为注记报告、不改写（`--json` 报告把注记列在 `notes` 下，与 `items` 分开），`request_log.model_type` 不变。写入在备份之后的一个事务中完成，另一个进程占用该文件时命令拒绝执行（`--force` 可覆盖）。改写是幂等的。在一份生产规模数据库的副本上（268275 行 `request_log`，775 行 `error_dumps`），334 行标记为 `embedding` 的数据在两列中都变成了 `embeddings`，行数、token 总和、未触及列的校验和以及 `integrity_check` 均未变化，第二次运行没有写入任何内容。

持久化的内部键有意保持原样：`provider_metadata` 标签、转换器标签、原生工具定义与已提交的基线。你没有迁移的数据库行不是错误；网关照常启动并记录一条警告（见 [P8](#ledger-tags)）。

**`--check` 与首次启动。** 网关会改写 `config_version` 低于当前版本的配置（注释不保留）。为避免工具处理完的配置被再次改写，当网关的加载期步骤除版本号外不会改变其他内容时，工具会写入 `config_version: 5`（工具写出的扁平 `embeddings_*` 键仍可读取；网关只在迁移时才把它们折叠成块）。当这些步骤会重构文档时，工具报告一条 `pending` 项，`--check` 以退出码 `3` 结束；只有网关能运行这些步骤。没有 `config_version` 的配置不做预测。

**模式。** 默认是试运行。`--write` 应用改写，并先做副本：`<file>.bak`，该名称已被占用时为 `<file>.bak-<时间戳>`。`--check` 是试运行，有待改写项时以退出码 `3` 结束，供 CI 使用。`--json` 输出机器可读的报告。

**`--scan`。** 扫描只做提示。每条发现都是对退役名称的文本提及，不证明它被使用，输出为 `mentions ... (advisory)` 而不是“无法映射”。同一次运行中同时作为 `--config` 目标的文件会被跳过，因为 `--config` 会改写它。它报告路径下 `.py`、`.json`、`.jsonc`、`.yaml` 与 `.yml` 文件中的退役名称，不修改任何文件。它只保留在任何位置都已退役的字符串：当前格式 `google_generate` 与 `google_interactions`，以及作为 shim 的裸服务方词 `openai`、`google`、`anthropic`，都不会被报告。带引号的字符串是匹配项，不是证明；`"anthropic"` 可能是你自己的变量。

**退出码。**

| 退出码 | 含义 |
| --- | --- |
| `0` | 无事可做，或全部已映射。注记（工具有意保留的项，例如 `by_target_provider` 键）不计入，因此完成后的 `--db` 迁移退出码为 `0`。 |
| `1` | 有项目需要人工处理：存在无法映射的项，或任何 `--scan` 提及。 |
| `2` | 命令无法运行：文件不可读、解析错误、数据库被运行中的进程占用，或数据库被其他写入方锁定（`--force` 只跳过打开文件检查，不跳过 SQLite 锁；信息为一行，指明该锁）。 |
| `3` | `--check` 发现有待改写项，或有只有网关能运行的加载期迁移。 |

## 路径与 ROOT {#paths}

0.14.0 让每个安装只有一个 ROOT：Linux 为 `$XDG_DATA_HOME/llm-rosetta`（或 `~/.local/share/llm-rosetta`），macOS 为 `~/Library/Application Support/llm-rosetta`，Windows 为 `%LOCALAPPDATA%\llm-rosetta`，容器内为 `/config`。`LLM_ROSETTA_HOME` 可以整体移动它；`LLM_ROSETTA_EXTENSIONS_DIR` 与 `LLM_ROSETTA_TOOLS_DIR` 仍然只指定这两个目录。

配置文件是 `<ROOT>/config.jsonc`。布局迁移之后，网关不再搜索 `./config.jsonc`、`~/.config/llm-rosetta-gateway/config.jsonc` 或 `~/.llm-rosetta-gateway/config.jsonc`；`--config` 仍然可以指向任何文件。第一次 `serve` 会把 pre-ROOT 安装搬进 ROOT 并写入 `state/migrated.json`，只运行一次。搬迁内容：

- 旧配置文件，第一个 `config.jsonc` 优先；冲突归档到 `state/migration-conflicts/<UTC>/`
- `data/keys.db` 与 `data/gateway.db`，连同 SQLite 边车文件
- `data/acp/` → `data/lanes/`，`shims-cache/` → `cache/`
- `data/extensions/` 与 `data/tools/` 移到 ROOT，成为 `data` 的同级目录
- `tunnel/profile.json` → `data/tunnel/`；控制套接字不移动

`llm-rosetta gateway migrate` 是另一个命令：它改写已退役的名称，不移动文件。见[路径与 ROOT](../gateway/paths.md)。

## 升级流程 {#upgrade-recipe}

1. 停止网关。`llm-rosetta gateway migrate --db` 会拒绝被运行中的进程占用的数据库。
2. 备份配置文件与数据目录（`gateway.db`）。`--write` 也会保留 `.bak` 副本，但自己做的备份不依赖该命令。
3. 试运行：`llm-rosetta gateway migrate --config <config> --db <数据目录>`。阅读 diff 与报告。退出码 `1` 或 `2` 需要先人工处理再继续。
4. 写入：`llm-rosetta gateway migrate --config <config> --db <数据目录> --write`。
5. 启动网关。仍含退役名称的配置会在启动时以一行 `llm-rosetta-gateway: error: ...` 终止，其中写出文件与键名。
6. 可选：运行 `llm-rosetta gateway migrate --scan <你的代码>` 并阅读结果。库调用方、shim 包与脚本不会被该命令改写。

## core 接口 {#core-surface}

0.14.0 同时也是网关严格 core 接口的发布版本：网关只通过 `llm_rosetta.api` 与 `llm_rosetta.contracts` 导入 core，shim 只导入 `llm_rosetta.contracts`，`SURFACE_VERSION`（现为 `1`）只在移除时递增。导入其他 `llm_rosetta` 模块的宿主或 shim 作者不在该契约之内。参见 [core 接口](../api/index.md#the-core-surface)。
