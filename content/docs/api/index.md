---
title: "API Reference"
---


## Public interfaces

Library users use the public USER tier. Hosts and extension authors use the EXTENSION tier. Modules outside these declared tiers are internal implementation details.

- [Converters](converters/)
- [Typed pipelines](typed-pipelines/)
- [IR types](types/)
- [Batch](batch/)
- [Tool operations](tool-ops/)
- [Host API](public-api/)
- [Transport contracts](transport-contracts/)
- [Extension contracts](extension-contracts/)
- [Quota and usage](quota-contracts/)
- [Routing and capabilities](routing-contracts/)
- [Authentication](auth-contracts/)
- [Shims and transforms](shims/)
- [Gateway Admin API](admin/)
- [Gateway Observability API](observability/)

## Version constants {#version-constants}

::: llm_rosetta.contracts

<!-- section-nav:start -->

## In this section

- **Gateway API**
  - **Admin API**
    - [Overview](/api/admin/)
    - [Authentication and keys](/api/admin-auth/)
    - [Configuration API](/api/admin-config/)
    - [Observability and errors](/api/admin-observability/)
    - [Maintenance and profiling](/api/admin-maintenance/)
    - [Model testing](/api/admin-testing/)
  - **Observability API**
    - [Overview](/api/observability/)
    - [Metrics and profiling](/api/observability-metrics/)
    - [Request records](/api/observability-requests/)
    - [Persistence and retention](/api/observability-persistence/)
    - [Operations log](/api/observability-operations/)
    - [Error dumps](/api/observability-errors/)
    - [Usage ledger](/api/observability-usage/)
- **Library API**
  - [Public API](/api/public-api/)
  - [IR Types](/api/types/)
  - [Typed conversion pipelines](/api/typed-pipelines/)
  - [Reasoning Capability](/api/reasoning/)
  - [Converters](/api/converters/)
  - [Batch](/api/batch/)
  - [Tool Ops](/api/tool-ops/)
  - [Shims](/api/shims/)
  - [Utilities](/api/utils/)
- **Extension contracts**
  - [Transport contracts](/api/transport-contracts/)
  - [Extension contracts](/api/extension-contracts/)
  - [Quota and usage contracts](/api/quota-contracts/)
  - [Routing and capabilities](/api/routing-contracts/)
  - [Authentication contracts](/api/auth-contracts/)

<!-- section-nav:end -->
