---
title: "Provider Shims"
---



LLM-Rosetta has one **converter** per API standard: `chat_completions`, `open_responses`, `messages`, `google_generate`, `google_interactions` and the upstream-only `acp` lane. But the LLM ecosystem has many more *providers* (DeepSeek, xAI, Qwen, Moonshot, …) that follow one of those standards with minor variations.

The **shim layer** bridges this gap. A shim is a lightweight identity card that declares which converter a provider uses, along with connection defaults and optional **transforms** that adapt request/response fields to match the provider's dialect.

## Contents

- [Architecture and lifecycle](shims-architecture/)
  <a id="architecture"></a>
  [Architecture](shims-architecture/#architecture)
  <a id="shim-lifecycle"></a>
  [Shim Lifecycle](shims-architecture/#shim-lifecycle)
- [Available shims](shims-catalogue/)
  <a id="plugin-shims"></a>
  [Extension Shims](shims-catalogue/#plugin-shims)
  <a id="built-in-shims"></a>
  [Built-in Shims](shims-catalogue/#built-in-shims)
  <a id="argo-shims"></a>
  [Argo Shims](shims-catalogue/#argo-shims)
- [Configuration and capabilities](shims-configuration/)
  <a id="reasoning-configuration"></a>
  [Reasoning Configuration](shims-configuration/#reasoning-configuration)
  <a id="capability-flags"></a>
  [Capability Flags](shims-configuration/#capability-flags)
  <a id="tool-call-dialects"></a>
  [Text tool-call rescue and rendering](shims-configuration/#tool-call-dialects)
  <a id="request-constraints"></a>
  [Request Constraints](shims-configuration/#request-constraints)
- [Transforms](shims-transforms/)
  <a id="transforms"></a>
- [Using shims](shims-usage/)
  <a id="using-shims"></a>
  [Using Shims](shims-usage/#using-shims)
  <a id="gateway-integration"></a>
  [Gateway Integration](shims-usage/#gateway-integration)
- [Developing shims](shims-development/)
  <a id="registering-custom-shims"></a>
  [Registering Custom Shims](shims-development/#registering-custom-shims)

<!-- section-nav:start -->

## In this section

- **Architecture and lifecycle**
  - [Shims Architecture](/guide/shims-architecture/)
  - [Shim architecture](/guide/shims-architecture-structure/)
  - [Shim lifecycle](/guide/shims-architecture-lifecycle/)
- **Shim catalogue**
  - [Shims Catalogue](/guide/shims-catalogue/)
  - [Extension and built-in shims](/guide/shims-catalogue-sources/)
- [Configuration and capabilities](/guide/shims-configuration/)
- [Transforms](/guide/shims-transforms/)
- [Using shims](/guide/shims-usage/)
- [Developing shims](/guide/shims-development/)

<!-- section-nav:end -->
