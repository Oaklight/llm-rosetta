---
title: "Provider adaptation"
---


Converters handle protocol structure; shims handle provider differences. Neither responsibility should be confused with network or process I/O.

## Design boundaries

A shim declares provider identity, wire format, connection defaults and transforms. Converters handle protocol structure; transports perform I/O. See [shim architecture](../guide/shims-architecture-structure/) for the directory layout and declaration rules, and [extension system](extensions/) for registration.

![provider-boundaries](/assets/en/images/provider-boundaries.svg)

## Format versus provider identity

Several providers can expose the same wire format while accepting different model identifiers, parameters or authentication mechanisms. A converter is selected by format; provider identity supplies the additional context needed for adaptation. This avoids duplicating a complete protocol converter for every service.

## Adaptation responsibilities

| Component | Owns | Does not own |
|---|---|---|
| Converter | Request, response and stream representation | Credentials and network I/O |
| Shim | Provider declarations, capabilities and adaptations | Generic protocol conversion |
| Transform | Targeted changes to data at declared boundaries | Connection lifecycle |
| Transport | Upstream calls and resource lifecycle | Cross-format semantics |

Provider-specific options should remain scoped to the provider. Common semantics belong in IR when they can be represented consistently across formats. A field that cannot be represented in the destination may require a conversion warning rather than a fabricated equivalent.

## Extension boundary

The conversion library can operate without loading provider extensions. The gateway combines format selection with provider configuration and resolves the required shim and transport. This separation permits offline conversion and independent tests of protocol behavior.

For concrete declarations and configuration, see [shim structure](../guide/shims-architecture-structure/) and [provider configuration](../gateway/configuration-providers/).
