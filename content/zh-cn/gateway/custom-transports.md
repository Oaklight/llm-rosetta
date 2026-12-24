---
title: "自定义传输（Custom Transports）"
---


网关内置 HTTP 和 ACP 传输。扩展可以提供其他传输实现，例如通过本地 CLI、持久进程或专用 SDK 访问模型，而无需修改网关。

## 转换与传输的边界

```mermaid
flowchart LR
    A[Client] --> B[Gateway]
    B --> C[Converter]
    C --> D[Transport]
    D --> E[Upstream]
```

Converter 处理 API 格式；Shim 声明服务方的格式、连接方式及适配规则；Transport 负责实际 I/O，并返回该格式的响应或流式数据块。

## 创建扩展

```bash
llm-rosetta ext new acme --provides shims,transports
```

```text
transport/
├── __init__.py
└── transport.py
```

生成的传输类实现 `llm_rosetta.contracts.transport.UpstreamTransport`，无需导入 Gateway 包。

## 实现接口

| 方法 | 职责 |
|---|---|
| `send(provider_info, url, body, *, extra_headers=None)` | 异步返回 `UpstreamResponse` |
| `send_streaming(provider_info, url, body, *, extra_headers=None)` | 异步返回 `UpstreamStream` |
| `close()` | 异步释放连接、进程等资源 |

`UpstreamResponse` 包含 `status_code`、`body`、`raw_content` 和可选的 `meta`。流对象实现异步迭代、`read_error()` 和 `close()`，输出解析后的字典，而不是原始 SSE 字节。

## 注册与选择

```python
# transport/__init__.py
from .transport import AcmeTransport

TRANSPORTS = {"acme": AcmeTransport}
```

```yaml
# provider.yaml (connection fragment)
connection:
  transport: acme
```

传输 ID 必须与扩展清单及注册表一致。工厂接受可选的 `timeout` 参数。服务方配置中的传输选项通过 `provider_info.transport_options` 传递，由传输实现负责验证。

## 可选能力

| 方法 | 用途 |
|---|---|
| `probe_provider` | 连通性测试 |
| `list_models` | 模型发现 |
| `count_tokens` | Token 计数 |
| `record_lane_reading` / `lane_reading` | 通道额度记录与读取 |

## 检查与安装

```bash
llm-rosetta ext check packages/acme
```

构建并安装扩展后，重新加载网关配置。如果指定的传输不存在，网关会明确报错，不会静默回退到 HTTP。

参见[扩展开发](../contributing/adding-an-extension/)、[扩展管理](../guide/extensions/)和[Provider Shims](../guide/shims/)。
