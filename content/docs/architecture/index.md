---
title: "System overview"
---


Rosetta separates API conversion, provider adaptation, upstream transport and the gateway runtime. The conversion library works independently; the gateway adds model routing and HTTP access.

![System architecture](/assets/en/images/architecture.svg)

## Layered design

The core library provides IR, protocol conversion and extension contracts. Optional shim and extension layers provide provider adaptation. The gateway consumes the core through its public API and contracts, adding routing, authentication, upstream execution and runtime state.

This separation supports standalone conversion and independently evolving provider and transport extensions.

- [Intermediate representation](ir/)
- [Conversion pipeline](pipeline/)
- [Provider adaptation](provider-adaptation/)
- [Transport architecture](transport/)
- [Gateway architecture](gateway/)
- [Extension system](extensions/)

<!-- section-nav:start -->

## In this section

- [Intermediate representation](/docs/architecture/ir/)
- [Conversion pipeline](/docs/architecture/pipeline/)
- [Provider adaptation](/docs/architecture/provider-adaptation/)
- [Transport architecture](/docs/architecture/transport/)
- [Gateway architecture](/docs/architecture/gateway/)
- [Extension system](/docs/architecture/extensions/)

<!-- section-nav:end -->
