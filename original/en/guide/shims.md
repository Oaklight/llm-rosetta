---
title: Provider Shims
---

# Provider Shims

LLM-Rosetta has one **converter** per API standard: `chat_completions`, `open_responses`, `messages`, `google_generate`, `google_interactions` and the upstream-only `acp` lane. But the LLM ecosystem has many more *providers* (DeepSeek, xAI, Qwen, Moonshot, …) that follow one of those standards with minor variations.

The **shim layer** bridges this gap. A shim is a lightweight identity card that declares which converter a provider uses, along with connection defaults and optional **transforms** that adapt request/response fields to match the provider's dialect.

## Contents

- [Architecture and lifecycle](shims-architecture.md)
  <a id="architecture"></a>
  [Architecture](shims-architecture.md#architecture)
  <a id="shim-lifecycle"></a>
  [Shim Lifecycle](shims-architecture.md#shim-lifecycle)
- [Available shims](shims-catalogue.md)
  <a id="plugin-shims"></a>
  [Extension Shims](shims-catalogue.md#plugin-shims)
  <a id="built-in-shims"></a>
  [Built-in Shims](shims-catalogue.md#built-in-shims)
  <a id="argo-shims"></a>
  [Argo Shims](shims-catalogue.md#argo-shims)
- [Configuration and capabilities](shims-configuration.md)
  <a id="reasoning-configuration"></a>
  [Reasoning Configuration](shims-configuration.md#reasoning-configuration)
  <a id="capability-flags"></a>
  [Capability Flags](shims-configuration.md#capability-flags)
  <a id="request-constraints"></a>
  [Request Constraints](shims-configuration.md#request-constraints)
- [Transforms](shims-transforms.md)
  <a id="transforms"></a>
- [Using shims](shims-usage.md)
  <a id="using-shims"></a>
  [Using Shims](shims-usage.md#using-shims)
  <a id="gateway-integration"></a>
  [Gateway Integration](shims-usage.md#gateway-integration)
- [Developing shims](shims-development.md)
  <a id="registering-custom-shims"></a>
  [Registering Custom Shims](shims-development.md#registering-custom-shims)
