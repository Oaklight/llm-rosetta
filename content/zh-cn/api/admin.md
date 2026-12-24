---
title: "Admin API 参考"
---



网关在 `/admin/api/` 路径下提供内置 REST API，为
[管理面板](../gateway/admin-panel/)提供数据支持，也可供脚本或外部工具直接调用。
除特别说明外，所有端点均返回 JSON。

!!! tip "基础路径"
    以下所有端点均相对于网关监听地址，例如
    `http://localhost:8765`。

---

## 内容索引

- [认证与 Key](admin-auth/)
  <a id="认证"></a>
  [认证](admin-auth/#认证)
  <a id="api-key-management"></a>
  [API Key 管理](admin-auth/#api-key-management)
- [配置 API](admin-config/)
  <a id="配置管理"></a>
  [配置管理](admin-config/#配置管理)
- [可观测性与错误](admin-observability/)
  <a id="可观测性"></a>
  [可观测性](admin-observability/#可观测性)
  <a id="错误转储"></a>
  [错误转储](admin-observability/#错误转储)
- [维护与性能分析](admin-maintenance/)
  <a id="maintenance"></a>
  [维护](admin-maintenance/#maintenance)
  <a id="profiling"></a>
  [性能分析](admin-maintenance/#profiling)
- [模型测试](admin-testing/)
  <a id="模型测试"></a>
  <a id="通用错误格式"></a>
  [通用错误格式](admin-testing/#通用错误格式)

<!-- section-nav:start -->

## 本节内容

- [认证与 Key](/zh-cn/api/admin-auth/)
- [配置 API](/zh-cn/api/admin-config/)
- [可观测性与错误](/zh-cn/api/admin-observability/)
- [维护与性能分析](/zh-cn/api/admin-maintenance/)
- [模型测试](/zh-cn/api/admin-testing/)

<!-- section-nav:end -->
