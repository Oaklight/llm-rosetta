---
title: Configuration
---

# Configuration

This page covers the gateway's configuration file format in detail.

!!! tip "Configuration reload"
    The gateway does **not** watch the config file for changes. To apply changes, either restart the gateway process or use the [Admin Panel](admin-panel.md) / [Admin API](../api/admin.md) — changes made through the admin interface are hot-reloaded without restart and persisted back to the config file.

## Contents

- [Providers](configuration-providers.md)
  <a id="providers"></a>
  <a id="extension-installs"></a>
  [Extension Installs](configuration-providers.md#extension-installs)
  <a id="embedding-providers"></a>
  [Embedding Providers](configuration-providers.md#embedding-providers)
  <a id="rerank-providers"></a>
  [Rerank Providers](configuration-providers.md#rerank-providers)
  <a id="decision-providers"></a>
  [Decision Providers](configuration-providers.md#decision-providers)
- [Routing](configuration-routing.md)
  <a id="model-routing"></a>
  [Model Routing](configuration-routing.md#model-routing)
  <a id="circuit-breaker"></a>
  [Circuit Breaker](configuration-routing.md#circuit-breaker)
  <a id="routing-loop-detection"></a>
  [Routing Loop Detection](configuration-routing.md#routing-loop-detection)
  <a id="soft-error-detection"></a>
  [Soft Error Detection](configuration-routing.md#soft-error-detection)
  <a id="fidelity-verification"></a>
  [Fidelity Verification](configuration-routing.md#fidelity-verification)
- [Authentication](configuration-authentication.md)
  <a id="gateway-api-keys"></a>
  [Gateway API Keys](configuration-authentication.md#gateway-api-keys)
  <a id="admin-panel-security"></a>
  [Admin Panel Security](configuration-authentication.md#admin-panel-security)
  <a id="rate-limiting"></a>
  [Rate Limiting](configuration-authentication.md#rate-limiting)
  <a id="trusted-proxies"></a>
  [Trusted Proxies](configuration-authentication.md#trusted-proxies)
- [Connectivity](configuration-connectivity.md)
  <a id="proxy-configuration"></a>
  [Proxy Configuration](configuration-connectivity.md#proxy-configuration)
  <a id="unix-domain-socket"></a>
  [Unix Domain Socket](configuration-connectivity.md#unix-domain-socket)
  <a id="outbound-connectivity"></a>
  [Outbound Connectivity](configuration-connectivity.md#outbound-connectivity)
- [Runtime](configuration-runtime.md)
  <a id="request-body-size"></a>
  [Request Body Size](configuration-runtime.md#request-body-size)
  <a id="tool-search"></a>
  [Tool Search](configuration-runtime.md#tool-search)
  <a id="batch"></a>
  [Batch](configuration-runtime.md#batch)
  <a id="deferred-startup"></a>
  [Deferred Startup](configuration-runtime.md#deferred-startup)
  <a id="error-dump-retention"></a>
  [Error Dump Retention](configuration-runtime.md#error-dump-retention)
  <a id="debug-options"></a>
  [Debug Options](configuration-runtime.md#debug-options)
  <a id="request-tracing"></a>
  [Request Tracing](configuration-runtime.md#request-tracing)
  <a id="health-check-endpoints"></a>
  [Health Check Endpoints](configuration-runtime.md#health-check-endpoints)
- [Configuration example](configuration-example.md)
  <a id="full-example"></a>
  [Full Example](configuration-example.md#full-example)
