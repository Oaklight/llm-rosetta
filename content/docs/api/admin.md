---
title: "Admin API Reference"
---



The gateway ships a built-in REST API under `/admin/api/` that powers the
[Admin Panel](../gateway/admin-panel/) and can be consumed by scripts or
external tooling.  All endpoints return JSON unless otherwise noted.

!!! tip "Base path"
    Every endpoint below is relative to the gateway's listen address, e.g.
    `http://localhost:8765`.

---

## Contents

- [Authentication and keys](admin-auth/)
  <a id="authentication"></a>
  [Authentication](admin-auth/#authentication)
  <a id="api-key-management"></a>
  [API Key Management](admin-auth/#api-key-management)
- [Configuration API](admin-config/)
  <a id="configuration"></a>
  [Configuration](admin-config/#configuration)
- [Observability and errors](admin-observability/)
  <a id="observability"></a>
  [Observability](admin-observability/#observability)
  <a id="error-dumps"></a>
  [Error Dumps](admin-observability/#error-dumps)
- [Maintenance and profiling](admin-maintenance/)
  <a id="maintenance"></a>
  [Maintenance](admin-maintenance/#maintenance)
  <a id="profiling"></a>
  [Profiling](admin-maintenance/#profiling)
- [Model testing](admin-testing/)
  <a id="model-testing"></a>
  [Model Testing](admin-testing/#model-testing)
  <a id="common-error-format"></a>
  [Common error format](admin-testing/#common-error-format)

<!-- section-nav:start -->

## In this section

- [Authentication and keys](/docs/api/admin-auth/)
- [Configuration API](/docs/api/admin-config/)
- [Observability and errors](/docs/api/admin-observability/)
- [Maintenance and profiling](/docs/api/admin-maintenance/)
- [Model testing](/docs/api/admin-testing/)

<!-- section-nav:end -->
