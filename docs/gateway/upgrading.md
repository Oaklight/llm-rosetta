---
title: 升级
---

# 升级网关

网关是独立的发行包 `llm-rosetta-gateway`，依赖转换核心 `llm-rosetta`。两者从同一个仓库构建、共用同一个版本号，因此"哪些版本配套"只有一个答案：相同版本号。

## 版本策略

- **1.0 之前保持同步版本号。** 发布 `v0.15.0` 即同时发布 `llm-rosetta 0.15.0` 与 `llm-rosetta-gateway 0.15.0`；发布流程会拒绝两个 `__version__` 与 tag 不一致的情况。
- **同 minor 兼容。** 网关声明 `llm-rosetta>=0.14.0.dev0,<0.15`：核心的 patch 版本无需新网关即可被接受；核心升 minor 则需要配套的网关发布。下界的 `.dev0` 是为了让 TestPyPI 上的 dev 配对能够解析；正式的 `0.14.0` 发布时会去掉它（`>=0.14.0,<0.15`），以免已发布的网关从 PyPI 拉到开发版核心。
- **dev 构建**（`0.14.0.devN`）发布到 TestPyPI。请按精确版本同时安装两个包，因为 `gateway` extra 不锁定配对版本：

  ```bash
  pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    llm-rosetta==0.14.0.devN llm-rosetta-gateway==0.14.0.devN
  ```

  为 dev 构建的 Docker 镜像使用该预发布版本号作为标签（`0.14.0.devN-dev`；`:dev` 跟随最新）。它们用于验证发布线，不用于生产。

## 0.14.0：ROOT 布局

0.14.0 把配置文件、扩展、agent CLI、数据库、lane 档案与缓存放到同一个按用户划分的 ROOT 下 —— Linux 为 `$XDG_DATA_HOME/llm-rosetta`，macOS 为 `~/Library/Application Support/llm-rosetta`，Windows 为 `%LOCALAPPDATA%\llm-rosetta`，容器内为 `/config`。`LLM_ROSETTA_HOME` 可以整体移动它。

第一次启动会把 0.13.x 安装迁移进 ROOT 并写入 `state/migrated.json`；之后的启动不再改变任何内容。此后网关不再搜索 `./config.jsonc` 或旧的 `~/.config` 位置，因此已有配置会被搬走，而不是仍在原处读取。pre-ROOT 镜像写出的容器卷也会在第一次启动时清理 `data/acp` 与 `shims-cache`。第一次以 0.14.0 启动前请备份 ROOT；`data/` 是无法重建的部分。见[路径与 ROOT](paths.md)。

## 用 Docker 升级

镜像内两个包版本相同，因此升级镜像就是升级整套——不需要第二步。

```bash
docker pull oaklight/llm-rosetta-gateway:0.15.0-python
docker compose pull && docker compose up -d
```

- 生产环境请固定到精确 tag；`:latest-python` 会跟随最新发布，适合测试机，生产上容易出乎意料。
- 生产环境不要使用开发版本标签：它指向预发布，而不是一对正式发布。

## 用 pip 升级

```bash
pip install -U "llm-rosetta[gateway]"    # 网关 + 其兼容的核心
pip install -U llm-rosetta-gateway       # 只升网关；核心只在区间要求时才动
pip install -U llm-rosetta               # 只升核心（库用户）
```

`llm-rosetta[gateway]` 是一个发行周期的元包别名：它解析出网关包，再由网关拉取它测试过的核心版本。因此"升级整套"的惯用命令是第一条。

如果当初只安装了网关，单独升级它就够了：pip 会解析出网关区间允许的最新核心。单独升级核心在网关区间接受时是安全的；若不被接受，pip 会报冲突，而不会配出从未测试过的组合。

## 确认实际运行的版本

```bash
llm-rosetta-gateway --version
# llm-rosetta-gateway 0.15.0 (llm-rosetta 0.15.0)
```

```bash
curl -s http://localhost:8765/health | jq .versions
# {"gateway": "0.15.0", "core": "0.15.0"}
```

启动 banner 会打印同一对版本号；管理面板的 **设置** 中显示网关版本，两者不一致时会追加 `· core v…`。

## 回滚

- **pip：** 显式安装一对版本，避免解析器留下"新核心 + 旧网关"：

  ```bash
  pip install "llm-rosetta-gateway==0.14.0" "llm-rosetta==0.14.0"
  ```

- **Docker：** 把镜像 tag 改回去即可；镜像同时携带两个包，回滚是原子的。

配置文件不随包版本管理：网关在加载时会把旧配置迁移到当前结构（并在旁边保留 `.pre-migration.bak`）。如果要回滚到迁移之前的构建，请先确认升级时留下的备份。
