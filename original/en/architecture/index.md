# System overview

Rosetta separates API conversion, provider adaptation, upstream transport and the gateway runtime. The conversion library works independently; the gateway adds model routing and HTTP access.

![System architecture](../images/architecture.svg)

## Layered design

The core library provides IR, protocol conversion and extension contracts. Optional shim and extension layers provide provider adaptation. The gateway consumes the core through its public API and contracts, adding routing, authentication, upstream execution and runtime state.

This separation supports standalone conversion and independently evolving provider and transport extensions.

- [Intermediate representation](ir.md)
- [Conversion pipeline](pipeline.md)
- [Provider adaptation](provider-adaptation.md)
- [Transport architecture](transport.md)
- [Gateway architecture](gateway.md)
- [Extension system](extensions.md)
