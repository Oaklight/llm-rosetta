---
title: "扩展体系"
---


扩展可提供 Shim、Transport 和 CLI 命令。清单声明扩展能力，注册表解析组件归属，网关在构建对应通道时加载传输。

参见[扩展管理](../guide/extensions/)和[扩展开发](../contributing/adding-an-extension/)。

![extension-lifecycle](/assets/zh-cn/images/extension-lifecycle.svg)

## 发现与注册

扩展清单描述扩展身份及其提供的组件类型。扩展管理负责发现、安装和加载，组件专属处理器负责注册对象。清单本身并不是转换器或 transport。

| 组件类型 | 用途 |
|---|---|
| Shims | 服务方声明与适配 |
| Transports | 替代上游 I/O |
| CLI commands | 扩展命令行功能 |

## 宿主边界

核心契约定义扩展作者需要实现的接口，网关通过这些接口使用注册组件。添加服务方或 transport 无需修改网关源码。

安装使扩展可被发现，配置决定网关使用哪个服务方和 transport。两者相互独立，安装扩展并不会自动将请求路由给它。

## 开发流程

通过 ext new 生成脚手架，实现声明的组件，使用 ext check 校验包，再安装到目标环境。参见[扩展开发](../contributing/adding-an-extension/)和[自定义 Transport](../gateway/custom-transports/)。
