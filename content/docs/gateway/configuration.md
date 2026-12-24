---
title: "Configuration"
---



This page covers the gateway's configuration file format in detail.

!!! tip "Configuration reload"
    The gateway does **not** watch the config file for changes. To apply changes, either restart the gateway process or use the [Admin Panel](admin-panel/) / [Admin API](../api/admin/) — changes made through the admin interface are hot-reloaded without restart and persisted back to the config file.

## Contents

- [Providers](configuration-providers/)
  <a id="providers"></a>
  <a id="extension-installs"></a>
  [Extension Installs](configuration-providers/#extension-installs)
  <a id="embedding-providers"></a>
  [Embedding Providers](configuration-providers/#embedding-providers)
  <a id="rerank-providers"></a>
  [Rerank Providers](configuration-providers/#rerank-providers)
  <a id="decision-providers"></a>
  [Decision Providers](configuration-providers/#decision-providers)
- [Routing](configuration-routing/)
  <a id="model-routing"></a>
  [Model Routing](configuration-routing/#model-routing)
  <a id="circuit-breaker"></a>
  [Circuit Breaker](configuration-routing/#circuit-breaker)
  <a id="routing-loop-detection"></a>
  [Routing Loop Detection](configuration-routing/#routing-loop-detection)
  <a id="soft-error-detection"></a>
  [Soft Error Detection](configuration-routing/#soft-error-detection)
  <a id="fidelity-verification"></a>
  [Fidelity Verification](configuration-routing/#fidelity-verification)
- [Authentication](configuration-authentication/)
  <a id="gateway-api-keys"></a>
  [Gateway API Keys](configuration-authentication/#gateway-api-keys)
  <a id="admin-panel-security"></a>
  [Admin Panel Security](configuration-authentication/#admin-panel-security)
  <a id="rate-limiting"></a>
  [Rate Limiting](configuration-authentication/#rate-limiting)
  <a id="trusted-proxies"></a>
  [Trusted Proxies](configuration-authentication/#trusted-proxies)
- [Connectivity](configuration-connectivity/)
  <a id="proxy-configuration"></a>
  [Proxy Configuration](configuration-connectivity/#proxy-configuration)
  <a id="unix-domain-socket"></a>
  [Unix Domain Socket](configuration-connectivity/#unix-domain-socket)
  <a id="outbound-connectivity"></a>
  [Outbound Connectivity](configuration-connectivity/#outbound-connectivity)
- [Runtime](configuration-runtime/)
  <a id="request-body-size"></a>
  [Request Body Size](configuration-runtime/#request-body-size)
  <a id="tool-search"></a>
  [Tool Search](configuration-runtime/#tool-search)
  <a id="batch"></a>
  [Batch](configuration-runtime/#batch)
  <a id="deferred-startup"></a>
  [Deferred Startup](configuration-runtime/#deferred-startup)
  <a id="error-dump-retention"></a>
  [Error Dump Retention](configuration-runtime/#error-dump-retention)
  <a id="debug-options"></a>
  [Debug Options](configuration-runtime/#debug-options)
  <a id="request-tracing"></a>
  [Request Tracing](configuration-runtime/#request-tracing)
  <a id="health-check-endpoints"></a>
  [Health Check Endpoints](configuration-runtime/#health-check-endpoints)
- [Configuration example](configuration-example/)
  <a id="full-example"></a>
  [Full Example](configuration-example/#full-example)

<!-- section-nav:start -->

## In this section

- **Providers**
  - [Configuration Providers](/docs/gateway/configuration-providers/)
  - [LLM providers](/docs/gateway/configuration-providers-llm/)
  - [Extension installation](/docs/gateway/configuration-providers-extensions/)
  - [Embedding, rerank and decision](/docs/gateway/configuration-providers-other/)
- **Routing**
  - [Configuration Routing](/docs/gateway/configuration-routing/)
  - [Model routing](/docs/gateway/configuration-routing-models/)
  - [Failover and verification](/docs/gateway/configuration-routing-resilience/)
- [Authentication](/docs/gateway/configuration-authentication/)
- [Connectivity](/docs/gateway/configuration-connectivity/)
- [Runtime](/docs/gateway/configuration-runtime/)
- [Configuration example](/docs/gateway/configuration-example/)

<!-- section-nav:end -->
