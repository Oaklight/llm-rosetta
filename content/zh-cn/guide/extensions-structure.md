---
title: "扩展结构"
---


## 仓库与扩展目录

两个扩展仓库采用相同的核心目录契约。以下为完整布局；可选组件仅在扩展提供对应能力时出现。

```text
README.md  README_en.md  README_zh.md  HANDOVER.md  AGENTS.md  CONTRIBUTING.md
skills/                  给编码代理的指引(new-extension、review-extension)
scripts/                 仓库级检查;argo-tunnel.py 是隧道的单文件生成副本
.github/workflows/       CI
packages/
  <id>/                  一个扩展;文件夹即包
    pyproject.toml       自己的名称和版本;可用 pip 安装
    plugin.yaml          id、name、version、maturity、requires、provides、summary(英/中)
    README.md            指向 README_en.md 的符号链接
    README_en.md  README_zh.md   中英文文档,互相链接
    __init__.py          文件夹即包(导入名为 llm_rosetta_ext.<id>,PEP 420 命名空间包)
    provider.yaml        厂商清单(connection、logo、group、group_label、fields)——永远不是 shim
    <type>/              每种模型类型一个目录:llm/、embeddings/、rerank/、decisions/ …
      provider.yaml      该类型唯一的 lane——如果后来出现第二个 lane,则移到:
      <format>/          每种 wire 格式一个 lane 目录(chat_completions、messages、open_responses …)
        provider.yaml    这个 lane
        transforms.py    字段级转换(可选)
    auth.py              可选的凭证交换(厂商根目录;叶子可覆盖)
    quota.py             可选的额度探针 PROBES(厂商根目录或叶子)
    model_utils.py       可选的共享模型列表助手(保留名)
    transport/           可选的 lane 代码;transport/__init__.py 暴露 TRANSPORTS
    commands.py          可选命令，导出 COMMANDS
    tests/
```

核心加载器强制的规则:

1. 厂商目录永远不是 shim:它的 `provider.yaml` 是清单,lane 都在它下面。给它加 `name`/`model_type`/`format` 会让它变成叶子,下面的所有 lane 都会加载失败。
2. 类型目录一定存在,即使该类型只有一个 lane(`llm/provider.yaml`)。只有当该类型出现第二个 lane 时才出现 `<format>/` 这一层;第一个 lane 会在第二个加入时移入 `<type>/<format>/`。`llm-rosetta ext new` 会自动完成这个移动。
3. `auth.py` 和 `quota.py` 作为独立模块执行:只能用标准库,不能用相对导入。`transforms.py` 可以用相对导入。
4. `llm_rosetta_ext` 是 PEP 420 命名空间:顶层不能有 `__init__.py`,扩展之间不互相导入——只用标准库和 `llm_rosetta.contracts.*`。

[ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib) · [ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne)

## `plugin.yaml` { #plugin-yaml }

清单按 `llm_rosetta/contracts/extension_manifest.schema.json` 校验，宿主在导入扩展的任何一行代码之前就会读取它。core 无法运行某个扩展时，会用一句话跳过它，而不是在导入时失败。

```yaml
id: acme
name: Acme
version: 0.1.0
maturity: experimental        # experimental | beta | stable
requires:
  surface: 1                  # 必须等于 core 的 SURFACE_VERSION
  ir: 1                       # 不得超过 core 的 IR_VERSION
provides:
  shims: [acme--chat_completions]
  transports: [acme_cli]
  commands:
    hello:
      en: "Say hello"
      zh: "打个招呼"
summary:
  en: "Acme extension for llm-rosetta."
  zh: "llm-rosetta 的 Acme 扩展。"
```

| 键 | 含义 |
|-----|---------|
| `id`、`name`、`version`、`maturity`、`requires`、`provides` | 必填。`provides` 至少要列出 `shims`、`transports`、`commands` 之一。 |
| `provides.shims` | shim 名称：id 本身、`<id>--<name>`，或 `<id>_<lane>--<name>`。 |
| `provides.transports` | 扩展实现的 transport id。shim 的 `connection.transport` 先解析为自己所属扩展的 transport，其次是宿主内置的，最后是 `requires.extensions` 中所列扩展的 transport。 |
| `provides.commands` | 扩展新增的动词，每个带一行按语言给出的摘要（必须有 `en`）。`llm-rosetta <id> <verb>` 运行它；id 中的下划线写作连字符。 |
| `requires.extensions` | 本扩展所引用 transport 的其他扩展的 id。 |
| `external` | 扩展驱动但不自带的程序（`name`、`check`、`minimum`、`install_hint`，以及 `install`：[`ext install-cli`](#external-programs) 依据的精确版本安装说明）；`ext doctor` 会报告它们。 |
| `platforms` | `linux`、`darwin`、`windows` 的子集。 |
| `tags`、`homepage`、`summary` | 列表展示用的元数据。 |

兼容性只有两个比较：`requires.surface` 等于 `SURFACE_VERSION`，且 `requires.ir` 不超过 `IR_VERSION`，再加上 `platforms`。见[版本常量](../api/index/../#version-constants)。
## 各类别的含义 { #what-each-kind-means }

| 类别 | 加载器读取 | 由谁注册 |
|------|------------------|---------------|
| `shims` | shim 目录树：`provider.yaml` 文件及 `auth.py` / `quota.py` / `transforms.py` 附属文件。目录树契约见[提供方 Shim](shims/#declarative-provider-directory)。 | shim 层 |
| `transports` | `llm_rosetta_ext.<id>.transport`，其中暴露 `TRANSPORTS`，即 transport id 到工厂的映射。 | 网关 |
| `commands` | `llm_rosetta_ext.<id>.commands`，其中暴露 `COMMANDS`，即动词到可调用对象的映射。 | 命令行 |

core 只管理包。`provides` 各类别的含义属于拥有该类别的那一层，该层为这个类别注册一个处理器（`register_kind_handler`）。首次加载之后才注册的处理器，会应用到已经加载的扩展上。有问题的扩展会被跳过并点名，不会影响其他扩展。
