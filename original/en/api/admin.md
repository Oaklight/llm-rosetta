---
title: Admin API
---

# Admin API Reference

The gateway ships a built-in REST API under `/admin/api/` that powers the
[Admin Panel](../gateway/admin-panel.md) and can be consumed by scripts or
external tooling.  All endpoints return JSON unless otherwise noted.

!!! tip "Base path"
    Every endpoint below is relative to the gateway's listen address, e.g.
    `http://localhost:8765`.

---

## Contents

- [Authentication and keys](admin-auth.md)
  <a id="authentication"></a>
  [Authentication](admin-auth.md#authentication)
  <a id="api-key-management"></a>
  [API Key Management](admin-auth.md#api-key-management)
- [Configuration API](admin-config.md)
  <a id="configuration"></a>
  [Configuration](admin-config.md#configuration)
- [Observability and errors](admin-observability.md)
  <a id="observability"></a>
  [Observability](admin-observability.md#observability)
  <a id="error-dumps"></a>
  [Error Dumps](admin-observability.md#error-dumps)
- [Maintenance and profiling](admin-maintenance.md)
  <a id="maintenance"></a>
  [Maintenance](admin-maintenance.md#maintenance)
  <a id="profiling"></a>
  [Profiling](admin-maintenance.md#profiling)
- [Model testing](admin-testing.md)
  <a id="model-testing"></a>
  [Model Testing](admin-testing.md#model-testing)
  <a id="common-error-format"></a>
  [Common error format](admin-testing.md#common-error-format)
