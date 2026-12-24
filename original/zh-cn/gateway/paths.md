---
title: 路径与 ROOT
---

# 路径与 ROOT

网关安装写入的所有内容都位于同一个目录：**ROOT**。pip 安装、原生二进制和容器解析出同一套布局，因此备份、安装扩展和迁移只需要记一个目录。

## 默认 ROOT

| 平台 | 默认位置 |
| --- | --- |
| Linux | `$XDG_DATA_HOME/llm-rosetta`；未设置该变量时为 `~/.local/share/llm-rosetta` |
| macOS | `~/Library/Application Support/llm-rosetta` |
| Windows | `%LOCALAPPDATA%\llm-rosetta`，通常为 `C:\Users\<用户>\AppData\Local\llm-rosetta` |
| 容器 | `/config`；镜像设置 `LLM_ROSETTA_HOME=/config` |

`LLM_ROSETTA_HOME` 整体移动 ROOT；相对路径以当前目录为基准。两个更早的变量只指定单个目录，而不是 ROOT：`LLM_ROSETTA_EXTENSIONS_DIR` 和 `LLM_ROSETTA_TOOLS_DIR`。普通安装不设置这两个变量。

默认选数据目录而不是 `~/.config`，因为目录树的大部分是运行状态：`tools/` 下的 agent CLI 与 Node.js、`extensions/` 下的 wheel、SQLite 数据库、厂商登录档案和缓存。dotfiles 与备份工具通常整体同步 `~/.config`，却跳过 `~/.local/share`；把运行时和保存的凭据放进 `~/.config` 会把它们一并复制进文本配置备份。运维唯一手改的文件 `config.jsonc` 位于 ROOT 顶层；用 `--config` 可以把它放到任何位置。

## 各目录的内容

```text
<ROOT>/
  config.jsonc            配置；`gateway init` 写入这里
  extensions/             已安装的扩展 wheel
  tools/                  `ext install-cli` 安装的 agent CLI
    bin/                  它们的入口链接；启动时位于 PATH 最前
  data/                   需要备份
    keys.db               网关 API key
    gateway.db            请求日志与指标（SQLite，WAL）
    lanes/<provider>/     每条 lane 一个 agent 档案；权限 0700
    tunnel/               tunnel 配置（`profile.json`）
  state/                  运行状态；可以删除
    tunnel/               tunnel 控制套接字
    run/
    locks/                布局、安装与 shim 源锁
  cache/                  可重新生成
    manifests/            shim 源索引与安装记录
```

- `data/` 是需要备份的部分：数据库、厂商登录档案和 tunnel 配置。
- `state/` 与 `cache/` 可以删除；网关会重建它们并重新生成缓存。
- `data/lanes/` 下的档案以 `0700` 创建，文件以 `0600` 创建，因为它们保存厂商登录材料。
- `server.data_dir` 为单个配置覆盖数据目录；相对路径以配置文件为基准，默认值为 `<ROOT>/data`。ROOT 不随 `--config` 移动。
- `shims.cache_dir` 覆盖 shim 缓存；相对路径以配置文件为基准，默认值为 `<ROOT>/cache`。

## 查看实际路径

`llm-rosetta gateway paths` 打印解析后的路径；`--json` 供脚本使用：

```text
$ llm-rosetta gateway paths
root        /home/ada/.local/share/llm-rosetta
config      /home/ada/.local/share/llm-rosetta/config.jsonc
extensions  /home/ada/.local/share/llm-rosetta/extensions
tools       /home/ada/.local/share/llm-rosetta/tools
data        /home/ada/.local/share/llm-rosetta/data
state       /home/ada/.local/share/llm-rosetta/state
cache       /home/ada/.local/share/llm-rosetta/cache
lanes       /home/ada/.local/share/llm-rosetta/data/lanes
locks       /home/ada/.local/share/llm-rosetta/state/locks

migrated    yes  (/home/ada/.local/share/llm-rosetta/state/migrated.json)
```

`--json` 还会列出已设置的环境变量。`migrated` 表示 pre-ROOT 布局是否已经搬迁；标记不存在只是事实，不是错误。该命令不会创建任何目录。

## 配置发现

未指定 `--config` 时，网关只读取 `<ROOT>/config.jsonc`。它不再搜索当前工作目录或 pre-ROOT 位置：布局迁移会把那些文件搬进 ROOT（见下文）。显式 `--config` 仍然可以指向任何文件，放在 dotfiles 里的配置就通过这种方式使用。

## 从 pre-ROOT 安装升级

0.14.0 在第一次 `serve` 时（包括 `llm-rosetta-gateway` 快捷方式）把 0.13.x 安装搬进 ROOT 一次。它持有 `state/locks/layout.lock`，写入 `state/migrated.json`，之后再启动不会改变任何内容。

| pre-ROOT 位置 | ROOT 内 |
| --- | --- |
| `~/.config/llm-rosetta-gateway/`、`~/.llm-rosetta-gateway/`、`$XDG_CONFIG_HOME/llm-rosetta/` | 合并进来；同名文件归档到 `state/migration-conflicts/<UTC>/` |
| `config.jsonc` 以及代理配置（`argo.jsonc`、`asksage.jsonc`、`config.argoapi.jsonc`） | ROOT 的 `config.jsonc`；第一个 `config.jsonc` 优先 |
| `./config.jsonc` | 复制到 `<ROOT>/config.jsonc`，原文件保留 |
| `data/keys.db`、`data/gateway.db` | `data/`，连同 `-wal` / `-shm` / `-journal` 边车文件 |
| `data/acp/` | `data/lanes/`——旧配置目录和旧容器卷里的 `data/acp` 都如此 |
| `data/extensions/`、`data/tools/` | `extensions/`、`tools/`（`data` 的同级，而不是子目录） |
| `shims-cache/`、`$XDG_CACHE_HOME/llm-rosetta/shims/` | `cache/` |
| `tunnel/profile.json` | `data/tunnel/profile.json` |
| `tunnel/` 控制套接字 | 不移动；归档到冲突目录，因为套接字无法移动，下一次启动会创建自己的套接字 |

冲突一律归档，绝不覆盖。无法读取的目录树会记录为错误并继续执行；服务器仍然启动。标记阻止第二次完整运行；ROOT 内的两个旧名字仍会在每次启动时检查（见下文），移动过程也不会删除无法放置的文件。

Docker 卷就是 ROOT。pre-ROOT 镜像写出的卷会把 `data/acp` 和 `shims-cache` 直接放在 `/config` 下；第一次启动会把它们移到 `data/lanes` 和 `cache`。这项检查在已经带有标记的卷上也会运行，因此早期 0.14 开发镜像写出的卷不会留下旧名字。

## 与 `gateway migrate` 的区别

`llm-rosetta gateway migrate` 改写配置、数据库或源码中 0.14.0 已退役的**名称**。它不移动文件；上文的布局迁移是自动且独立的。`gateway init` 把模板写到 `<ROOT>/config.jsonc`；第一次 `serve` 创建布局的其余部分。
