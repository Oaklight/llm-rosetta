---
title: "系统概览"
---


Rosetta 将 API 格式转换、服务方适配、上游传输和网关运行时分离。转换库可以独立使用，网关在其上提供模型路由和 HTTP 接入。

![整体架构](/assets/zh-cn/images/architecture.svg)

## 分层设计

核心库提供 IR、协议转换和扩展契约。可选的 shim 与扩展层提供服务方适配。网关通过公开接口和契约使用核心库，并负责路由、认证、上游调用和运行状态。

这种分层允许转换库独立使用，也允许服务方与 transport 扩展独立演进。

- [中间表示](ir/)
- [转换管线](pipeline/)
- [服务方适配](provider-adaptation/)
- [传输架构](transport/)
- [网关架构](gateway/)
- [扩展体系](extensions/)

<!-- section-nav:start -->

## 本节内容

- [中间表示](/zh-cn/architecture/ir/)
- [转换管线](/zh-cn/architecture/pipeline/)
- [服务方适配](/zh-cn/architecture/provider-adaptation/)
- [传输架构](/zh-cn/architecture/transport/)
- [网关架构](/zh-cn/architecture/gateway/)
- [扩展体系](/zh-cn/architecture/extensions/)

<!-- section-nav:end -->
