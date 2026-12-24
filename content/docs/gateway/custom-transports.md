---
title: "Custom Transports"
---


The gateway ships HTTP and ACP transports. Extensions can provide additional transports to reach models through a local CLI, persistent process or specialized SDK without modifying the gateway.

## Conversion and transport

```mermaid
flowchart LR
    A[Client] --> B[Gateway]
    B --> C[Converter]
    C --> D[Transport]
    D --> E[Upstream]
```

A converter handles API formats. A shim declares the provider format, connection settings and adaptations. A transport performs I/O and returns responses or streaming chunks in the selected format.

## Create an extension

```bash
llm-rosetta ext new acme --provides shims,transports
```

```text
transport/
├── __init__.py
└── transport.py
```

The generated class implements `llm_rosetta.contracts.transport.UpstreamTransport` without importing the gateway package.

## Implement the contract

| Method | Responsibility |
|---|---|
| `send(provider_info, url, body, *, extra_headers=None)` | Asynchronously return an `UpstreamResponse` |
| `send_streaming(provider_info, url, body, *, extra_headers=None)` | Asynchronously return an `UpstreamStream` |
| `close()` | Asynchronously release connections, processes and other resources |

`UpstreamResponse` carries `status_code`, `body`, `raw_content` and optional `meta`. A stream implements asynchronous iteration, `read_error()` and `close()`, yielding parsed dictionaries rather than raw SSE bytes.

## Register and select a transport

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

The transport ID must match the extension manifest and registry. The factory accepts an optional `timeout` argument. Lane-specific options are passed through `provider_info.transport_options`; the transport validates them.

## Optional capabilities

| Method | Purpose |
|---|---|
| `probe_provider` | Connectivity checks |
| `list_models` | Model discovery |
| `count_tokens` | Token counting |
| `record_lane_reading` / `lane_reading` | Lane allowance recording and reading |

## Check and install

```bash
llm-rosetta ext check packages/acme
```

Build and install the extension, then reload the gateway configuration. If the selected transport is missing, the gateway reports an explicit error rather than silently falling back to HTTP.

See [extension authoring](../contributing/adding-an-extension/), [extension management](../guide/extensions/) and [provider shims](../guide/shims/).
