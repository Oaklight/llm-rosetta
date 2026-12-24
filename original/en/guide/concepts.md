---
title: Core Concepts
---

# Core Concepts

Rosetta separates API formats from model providers. A format defines the structure of requests and responses; a provider may implement one or more formats.

## Intermediate representation

Converters translate between each API format and a shared intermediate representation (IR). Adding a format requires a converter for that format, rather than an adapter for every existing format.

![API formats and IR](../images/ir-formats.svg)

## Converters and shims

A converter handles the structure of an API format. A shim describes provider-specific behavior, including field transforms, capabilities and connection settings.

## Choosing an interface

| Interface | Use |
| --- | --- |
| `convert()` | Convert a payload in one call |
| `ConversionPipeline` | Reuse a configured conversion pipeline |
| Raw converters | Work directly with the IR |
| `tool_ops` | Convert tool definitions independently |
| Gateway | Route HTTP requests and convert responses |

The library leaves network calls to your application. The gateway makes those calls on behalf of clients.

See [IR types](ir-types.md), [converters](converters.md) and [provider shims](shims.md).
