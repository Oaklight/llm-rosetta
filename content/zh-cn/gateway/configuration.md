---
title: "配置"
---



网关的配置文件格式详解。

!!! tip "配置重载"
    网关**不会**自动监视配置文件。改了配置后，要么重启进程，要么通过[管理面板](admin-panel/) / [Admin API](../api/admin/) 操作——管理界面的改动会热重载并自动写回配置文件。

## 内容索引

- [提供方](configuration-providers/)
  <a id="提供方"></a>
  <a id="extension-installs"></a>
  [扩展安装](configuration-providers/#extension-installs)
  <a id="embedding-提供方"></a>
  [Embedding 提供方](configuration-providers/#embedding-提供方)
  <a id="rerank-提供方"></a>
  [Rerank 提供方](configuration-providers/#rerank-提供方)
  <a id="decision-提供方"></a>
  [Decision 提供方](configuration-providers/#decision-提供方)
- [路由](configuration-routing/)
  <a id="模型路由"></a>
  [模型路由](configuration-routing/#模型路由)
  <a id="circuit-breaker"></a>
  [熔断器](configuration-routing/#circuit-breaker)
  <a id="路由环路检测"></a>
  [路由环路检测](configuration-routing/#路由环路检测)
  <a id="软错误检测"></a>
  [软错误检测](configuration-routing/#软错误检测)
  <a id="保真度验证"></a>
  [保真度验证](configuration-routing/#保真度验证)
- [认证与访问控制](configuration-authentication/)
  <a id="gateway-api-keys"></a>
  [网关 API Key](configuration-authentication/#gateway-api-keys)
  <a id="admin-panel-security"></a>
  [管理面板安全](configuration-authentication/#admin-panel-security)
  <a id="限流"></a>
  [限流](configuration-authentication/#限流)
  <a id="trusted-proxies"></a>
  [可信代理](configuration-authentication/#trusted-proxies)
- [连接配置](configuration-connectivity/)
  <a id="代理配置"></a>
  [代理配置](configuration-connectivity/#代理配置)
  <a id="unix-域套接字"></a>
  [Unix 域套接字](configuration-connectivity/#unix-域套接字)
  <a id="outbound-connectivity"></a>
  [出站连接](configuration-connectivity/#outbound-connectivity)
- [运行时](configuration-runtime/)
  <a id="request-body-size"></a>
  [请求体大小](configuration-runtime/#request-body-size)
  <a id="tool-search"></a>
  [工具搜索](configuration-runtime/#tool-search)
  <a id="batch"></a>
  [批处理](configuration-runtime/#batch)
  <a id="deferred-startup"></a>
  [延迟启动](configuration-runtime/#deferred-startup)
  <a id="错误转储保留"></a>
  [错误转储保留](configuration-runtime/#错误转储保留)
  <a id="调试选项"></a>
  [调试选项](configuration-runtime/#调试选项)
  <a id="请求追踪"></a>
  [请求追踪](configuration-runtime/#请求追踪)
  <a id="健康检查端点"></a>
  [健康检查端点](configuration-runtime/#健康检查端点)
- [配置示例](configuration-example/)
  <a id="完整示例"></a>
  [完整示例](configuration-example/#完整示例)

<!-- section-nav:start -->

## 本节内容

- **服务方**
  - [Configuration Providers](/zh-cn/gateway/configuration-providers/)
  - [LLM 提供方](/zh-cn/gateway/configuration-providers-llm/)
  - [扩展安装](/zh-cn/gateway/configuration-providers-extensions/)
  - [Embedding、Rerank 与 Decision](/zh-cn/gateway/configuration-providers-other/)
- **路由**
  - [Configuration Routing](/zh-cn/gateway/configuration-routing/)
  - [模型路由](/zh-cn/gateway/configuration-routing-models/)
  - [故障转移与验证](/zh-cn/gateway/configuration-routing-resilience/)
- [认证与访问控制](/zh-cn/gateway/configuration-authentication/)
- [连接配置](/zh-cn/gateway/configuration-connectivity/)
- [运行时](/zh-cn/gateway/configuration-runtime/)
- [配置示例](/zh-cn/gateway/configuration-example/)

<!-- section-nav:end -->
