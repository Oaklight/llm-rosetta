---
title: 扩展
---

# 扩展

**扩展**（extension）是所有不随 core 一起发布的内容的可安装单元：一组提供方 shim、一个连接网关没有内置客户端的通道的 transport、供 `llm-rosetta` 命令行使用的命令，或者三者的任意组合。一个扩展就是一个文件夹，清单文件 `plugin.yaml` 与代码放在一起，文件夹以 `llm_rosetta_ext.<id>` 的名字导入。

扩展取代了 0.13 的插件机制：`llm_rosetta.shim_providers` entry point 组、网关的本地 shim 目录（`shims.paths`、`shims.yaml`）以及脚手架的“包外壳”均已移除，见[迁移到 0.14](migrating-to-0.14.md#retired-extension-paths)。

## 内容索引

- [扩展结构](extensions-structure.md)
  <a id="the-folder"></a>
  [文件夹](extensions-structure.md#the-folder)
  <a id="plugin-yaml"></a>
  [`plugin.yaml`](extensions-structure.md#plugin-yaml)
  <a id="what-each-kind-means"></a>
  [各类别的含义](extensions-structure.md#what-each-kind-means)
- [安装与管理](extensions-install.md)
  <a id="where-extensions-live"></a>
  [扩展装在哪里](extensions-install.md#where-extensions-live)
  <a id="installing"></a>
  [安装](extensions-install.md#installing)
- [网关集成](extensions-gateway.md)
  <a id="the-gateway-and-extensions"></a>
  [网关与扩展](extensions-gateway.md#the-gateway-and-extensions)
  <a id="另见"></a>
  [另见](extensions-gateway.md#另见)
