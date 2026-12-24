---
title: "网关集成"
---


## 网关与扩展 { #the-gateway-and-extensions }

网关的 `extensions` 段负责从扩展索引中选择要安装的内容，并可整体关闭某个扩展；单个 shim 用 `shims.disabled` 关闭。见[外部 Shim 源](../gateway/configuration/#external-shim-sources)。已安装的扩展无论 `extensions.install` 是否仍选中它都会加载。core 已经注册的 shim 名称优先：不会被替换，扩展的状态会说明是哪个持有者占用了该名称。已迁出 core 的服务方，在配置里提到它的 shim 时会被自动安装（见[迁移到 0.14](migrating-to-0.14/#moved-to-contrib)）。

扩展可以新增命令：`llm-rosetta <id> <verb>`（例如 `llm-rosetta-gateway argo tunnel` 通过网关入口到达同一个区域）。`ext`、`help`、`gateway` 和 `serve` 这几个名字不能用作扩展 id。
## 另见

- [添加扩展](../contributing/adding-an-extension/)：`ext new`、`ext check`、`ext migrate` 与目录树契约。
- [提供方 Shim](shims/)：shims 类别的详细说明。
- [Shim 的放置与成熟度](shim-placement/)：哪些内容在 core，哪些在扩展仓库。
