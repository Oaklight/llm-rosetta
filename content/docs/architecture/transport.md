---
title: "Transport architecture"
---


The gateway reaches upstreams through the UpstreamTransport contract. HTTP, ACP and extension-provided transports share this boundary. A transport returns target-format responses or parsed streaming chunks. Missing transports do not silently fall back to HTTP.

See [Custom transports](../gateway/custom-transports/).

![transport-boundary](/assets/en/images/transport-boundary.svg)

## Contract and lifecycle

A transport receives provider information, a URL, a target-format request body and optional extra headers. The factory may accept a timeout. The gateway resolves the transport selected by the provider connection; an unknown transport is an error rather than an implicit HTTP fallback.

| Operation | Result |
|---|---|
| send | UpstreamResponse with status, body, raw content and optional metadata |
| send_streaming | UpstreamStream yielding parsed dictionaries |
| close | Release transport resources |

The stream contract also provides read_error and close. Consumers must close streams when processing ends, including early termination. A CLI transport can own subprocess resources while an HTTP transport owns network resources; neither needs to implement the conversion pipeline.

## Optional capabilities

Model discovery, connectivity probes, token counting and lane allowance reporting are optional capabilities. They let the gateway use transport-specific facilities without making them mandatory for basic request execution.

## Configuration and isolation

Transport selection comes from connection.transport. Transport-specific options are supplied through provider_info.transport_options. The extension validates its own options and implements the contract without depending on gateway internals.

See [custom transport implementation](../gateway/custom-transports/) for registration and installation.
