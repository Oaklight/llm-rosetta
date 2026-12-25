---
title: "提供方 Shim"
---



LLM-Rosetta 只有四个**转换器**——每种 API 标准一个（OpenAI Chat、OpenAI Responses、Anthropic、Google）。但实际的 LLM 提供方远不止这四家（DeepSeek、xAI、Qwen、Moonshot……），它们大多跟着某一标准走，只有一些字段级别的差异。

**Shim 层**就是用来处理这些差异的。一个 shim 本质上是一张身份卡：声明这个提供方用哪个转换器、默认连接到哪里，以及需要做哪些字段级的**转换规则（transforms）**。

## 内容索引

- [架构与生命周期](shims-architecture/)
  <a id="架构"></a>
  [架构](shims-architecture/#架构)
  <a id="shim-生命周期"></a>
  [Shim 生命周期](shims-architecture/#shim-生命周期)
- [可用 Shim](shims-catalogue/)
  <a id="plugin-shims"></a>
  [扩展 Shim](shims-catalogue/#plugin-shims)
  <a id="内置-shim"></a>
  [内置 Shim](shims-catalogue/#内置-shim)
  <a id="argo-shim"></a>
  [Argo Shim](shims-catalogue/#argo-shim)
- [配置与能力](shims-configuration/)
  <a id="reasoning-configuration"></a>
  [推理配置](shims-configuration/#reasoning-configuration)
  <a id="能力标志"></a>
  [能力标志](shims-configuration/#能力标志)
  <a id="tool-call-dialects"></a>
  [文本工具调用的救援与渲染](shims-configuration/#tool-call-dialects)
  <a id="request-constraints"></a>
  [请求约束](shims-configuration/#request-constraints)
- [转换规则](shims-transforms/)
  <a id="转换规则transforms"></a>
  [转换规则（Transforms）](shims-transforms/#转换规则transforms)
- [使用 Shim](shims-usage/)
  <a id="使用-shim"></a>
  <a id="网关集成"></a>
  [网关集成](shims-usage/#网关集成)
- [开发 Shim](shims-development/)
  <a id="注册自定义-shim"></a>
  [注册自定义 Shim](shims-development/#注册自定义-shim)

<!-- section-nav:start -->

## 本节内容

- **架构与生命周期**
  - [Shims Architecture](/guide/shims-architecture/)
  - [Shim 架构](/guide/shims-architecture-structure/)
  - [Shim 生命周期](/guide/shims-architecture-lifecycle/)
- **Shim 目录**
  - [Shims Catalogue](/guide/shims-catalogue/)
  - [扩展与内置 Shim](/guide/shims-catalogue-sources/)
- [配置与能力](/guide/shims-configuration/)
- [转换规则](/guide/shims-transforms/)
- [使用 Shim](/guide/shims-usage/)
- [开发 Shim](/guide/shims-development/)

<!-- section-nav:end -->
