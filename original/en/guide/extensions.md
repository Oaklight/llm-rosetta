---
title: Extensions
---

# Extensions

An **extension** is the installable unit of everything that does not ship in core: a set of provider shims, a transport that reaches a lane the gateway has no built-in client for, commands for the `llm-rosetta` command line, or any combination. An extension is one folder with a manifest, `plugin.yaml`, beside its code. The folder is imported as `llm_rosetta_ext.<id>`.

Extensions replace the 0.13 plugin mechanisms. The `llm_rosetta.shim_providers` entry-point group, the gateway's local shim directories (`shims.paths`, `shims.yaml`) and the scaffolder's "package shell" are gone; see [Migrating to 0.14](migrating-to-0.14.md#retired-extension-paths).

## Contents

- [Extension structure](extensions-structure.md)
  <a id="the-folder"></a>
  [The folder](extensions-structure.md#the-folder)
  <a id="pluginyaml"></a>
  [`plugin.yaml`](extensions-structure.md#pluginyaml)
  <a id="what-each-kind-means"></a>
  [What each kind means](extensions-structure.md#what-each-kind-means)
- [Installing and managing](extensions-install.md)
  <a id="where-extensions-live"></a>
  [Where extensions live](extensions-install.md#where-extensions-live)
  <a id="installing"></a>
  [Installing](extensions-install.md#installing)
- [Gateway integration](extensions-gateway.md)
  <a id="the-gateway-and-extensions"></a>
  [The gateway and extensions](extensions-gateway.md#the-gateway-and-extensions)
  <a id="see-also"></a>
  [See also](extensions-gateway.md#see-also)
