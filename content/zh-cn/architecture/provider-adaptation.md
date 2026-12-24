---
title: "服务方适配"
---


Converter 负责协议结构，Shim 负责服务方差异。两者不应与实际网络或进程传输混合。

## 设计边界

Shim 声明提供方身份、协议、连接默认值及转换规则。Converter 处理协议结构，Transport 负责 I/O。详细目录布局与声明规则见 [Shim 架构](../guide/shims-architecture-structure/)，扩展注册见[扩展系统](extensions/)。

![provider-boundaries](/assets/zh-cn/images/provider-boundaries.svg)

## 格式与服务方身份

多个服务方可以使用同一种协议，但模型标识、参数和认证方式不同。转换器按格式选择，服务方身份则提供适配所需的额外上下文，避免为每个服务方重复实现完整的协议转换器。

## 适配职责

| 组件 | 负责 | 不负责 |
|---|---|---|
| Converter | 请求、响应和流式表示 | 凭据及网络 I/O |
| Shim | 服务方声明、能力和适配 | 通用协议转换 |
| Transform | 在声明的边界修改数据 | 连接生命周期 |
| Transport | 上游调用及资源生命周期 | 跨格式语义 |

服务方专属选项应保持在其作用域内。能够跨格式一致表达的语义应由 IR 承载。目标协议无法表达的字段可能需要转换警告，而不是构造虚假的等价字段。

## 扩展边界

转换库无需加载服务方扩展即可工作。网关结合格式选择与服务方配置，解析所需的 shim 和 transport。这种分离支持离线转换和独立的协议行为测试。

具体声明与配置参见 [Shim 结构](../guide/shims-architecture-structure/)及[服务方配置](../gateway/configuration-providers/)。
