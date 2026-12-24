---
title: "传输架构"
---


网关通过 UpstreamTransport 契约访问上游。HTTP、ACP 和扩展提供的传输共享这一边界；传输返回目标格式的响应或解析后的流式数据块。缺失的传输不会静默回退到 HTTP。

参见[自定义传输](../gateway/custom-transports/)。

![transport-boundary](/assets/zh-cn/images/transport-boundary.svg)

## 契约与生命周期

Transport 接收服务方信息、URL、目标格式请求体和可选请求头。工厂可以接收超时参数。网关根据服务方连接配置解析 transport；未知 transport 会报错，而非隐式回退到 HTTP。

| 操作 | 返回 |
|---|---|
| send | 包含状态、响应体、原始内容和可选元数据的 UpstreamResponse |
| send_streaming | 产生已解析字典的 UpstreamStream |
| close | 释放 transport 资源 |

流契约还提供 read_error 和 close。消费结束时应关闭流，包括提前终止的情况。CLI transport 可以管理子进程，HTTP transport 可以管理网络资源，两者都无需实现转换管线。

## 可选能力

模型发现、连通性探测、token 计数和 lane 额度报告属于可选能力，使网关能够利用 transport 特有功能，而不将其作为基本请求执行的必备条件。

## 配置与隔离

connection.transport 决定 transport 选择，provider_info.transport_options 传递专属选项。扩展负责校验自己的选项，并在不依赖网关内部实现的情况下实现契约。

注册和安装参见[自定义 Transport](../gateway/custom-transports/)。
