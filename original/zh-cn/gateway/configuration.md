---
title: 配置
---

# 配置

网关的配置文件格式详解。

!!! tip "配置重载"
    网关**不会**自动监视配置文件。改了配置后，要么重启进程，要么通过[管理面板](admin-panel.md) / [Admin API](../api/admin.md) 操作——管理界面的改动会热重载并自动写回配置文件。

## 内容索引

- [提供方](configuration-providers.md)
  <a id="提供方"></a>
  <a id="extension-installs"></a>
  [扩展安装](configuration-providers.md#extension-installs)
  <a id="embedding-提供方"></a>
  [Embedding 提供方](configuration-providers.md#embedding-提供方)
  <a id="rerank-提供方"></a>
  [Rerank 提供方](configuration-providers.md#rerank-提供方)
  <a id="decision-提供方"></a>
  [Decision 提供方](configuration-providers.md#decision-提供方)
- [路由](configuration-routing.md)
  <a id="模型路由"></a>
  [模型路由](configuration-routing.md#模型路由)
  <a id="circuit-breaker"></a>
  [熔断器](configuration-routing.md#circuit-breaker)
  <a id="路由环路检测"></a>
  [路由环路检测](configuration-routing.md#路由环路检测)
  <a id="软错误检测"></a>
  [软错误检测](configuration-routing.md#软错误检测)
  <a id="保真度验证"></a>
  [保真度验证](configuration-routing.md#保真度验证)
- [认证与访问控制](configuration-authentication.md)
  <a id="gateway-api-keys"></a>
  [网关 API Key](configuration-authentication.md#gateway-api-keys)
  <a id="admin-panel-security"></a>
  [管理面板安全](configuration-authentication.md#admin-panel-security)
  <a id="限流"></a>
  [限流](configuration-authentication.md#限流)
  <a id="trusted-proxies"></a>
  [可信代理](configuration-authentication.md#trusted-proxies)
- [连接配置](configuration-connectivity.md)
  <a id="代理配置"></a>
  [代理配置](configuration-connectivity.md#代理配置)
  <a id="unix-域套接字"></a>
  [Unix 域套接字](configuration-connectivity.md#unix-域套接字)
  <a id="outbound-connectivity"></a>
  [出站连接](configuration-connectivity.md#outbound-connectivity)
- [运行时](configuration-runtime.md)
  <a id="request-body-size"></a>
  [请求体大小](configuration-runtime.md#request-body-size)
  <a id="tool-search"></a>
  [工具搜索](configuration-runtime.md#tool-search)
  <a id="batch"></a>
  [批处理](configuration-runtime.md#batch)
  <a id="deferred-startup"></a>
  [延迟启动](configuration-runtime.md#deferred-startup)
  <a id="错误转储保留"></a>
  [错误转储保留](configuration-runtime.md#错误转储保留)
  <a id="调试选项"></a>
  [调试选项](configuration-runtime.md#调试选项)
  <a id="请求追踪"></a>
  [请求追踪](configuration-runtime.md#请求追踪)
  <a id="健康检查端点"></a>
  [健康检查端点](configuration-runtime.md#健康检查端点)
- [配置示例](configuration-example.md)
  <a id="完整示例"></a>
  [完整示例](configuration-example.md#完整示例)
