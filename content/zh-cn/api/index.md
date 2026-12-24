---
title: "API 参考"
---


## 公开接口

库用户使用 USER 层公开接口；宿主与扩展作者使用 EXTENSION 层。未列入公开层级的模块属于内部实现。

- [Converters](converters/)
- [Typed pipelines](typed-pipelines/)
- [IR types](types/)
- [Batch](batch/)
- [Tool operations](tool-ops/)
- [Host API](public-api/)
- [Transport contracts](transport-contracts/)
- [Extension contracts](extension-contracts/)
- [Quota and usage](quota-contracts/)
- [Routing and capabilities](routing-contracts/)
- [Authentication](auth-contracts/)
- [Shims and transforms](shims/)
- [Gateway Admin API](admin/)
- [Gateway Observability API](observability/)

## 版本常量 {#version-constants}

::: llm_rosetta.contracts

<!-- section-nav:start -->

## 本节内容

- **网关 API**
  - **Admin API**
    - [概览](/api/admin/)
    - [认证与 Key](/api/admin-auth/)
    - [配置 API](/api/admin-config/)
    - [可观测性与错误](/api/admin-observability/)
    - [维护与性能分析](/api/admin-maintenance/)
    - [模型测试](/api/admin-testing/)
  - **可观测性 API**
    - [概览](/api/observability/)
    - [指标与性能分析](/api/observability-metrics/)
    - [请求记录](/api/observability-requests/)
    - [持久化与保留](/api/observability-persistence/)
    - [操作日志](/api/observability-operations/)
    - [错误转储](/api/observability-errors/)
    - [用量账本](/api/observability-usage/)
- **库 API**
  - [公开 API](/api/public-api/)
  - [IR 类型](/api/types/)
  - [类型化转换管线](/api/typed-pipelines/)
  - [推理能力配置](/api/reasoning/)
  - [转换器](/api/converters/)
  - [批处理](/api/batch/)
  - [Tool Ops](/api/tool-ops/)
  - [Shims](/api/shims/)
  - [工具函数](/api/utils/)
- **扩展契约**
  - [Transport 契约](/api/transport-contracts/)
  - [扩展契约](/api/extension-contracts/)
  - [额度与用量契约](/api/quota-contracts/)
  - [路由与能力契约](/api/routing-contracts/)
  - [认证契约](/api/auth-contracts/)

<!-- section-nav:end -->
