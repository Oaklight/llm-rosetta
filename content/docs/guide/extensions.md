---
title: "Extensions"
---



An **extension** is the installable unit of everything that does not ship in core: a set of provider shims, a transport that reaches a lane the gateway has no built-in client for, commands for the `llm-rosetta` command line, or any combination. An extension is one folder with a manifest, `plugin.yaml`, beside its code. The folder is imported as `llm_rosetta_ext.<id>`.

Extensions replace the 0.13 plugin mechanisms. The `llm_rosetta.shim_providers` entry-point group, the gateway's local shim directories (`shims.paths`, `shims.yaml`) and the scaffolder's "package shell" are gone; see [Migrating to 0.14](migrating-to-0.14/#retired-extension-paths).

## Contents

- [Extension structure](extensions-structure/)
  <a id="the-folder"></a>
  [The folder](extensions-structure/#the-folder)
  <a id="pluginyaml"></a>
  [`plugin.yaml`](extensions-structure/#pluginyaml)
  <a id="what-each-kind-means"></a>
  [What each kind means](extensions-structure/#what-each-kind-means)
- [Installing and managing](extensions-install/)
  <a id="where-extensions-live"></a>
  [Where extensions live](extensions-install/#where-extensions-live)
  <a id="installing"></a>
  [Installing](extensions-install/#installing)
- [Gateway integration](extensions-gateway/)
  <a id="the-gateway-and-extensions"></a>
  [The gateway and extensions](extensions-gateway/#the-gateway-and-extensions)
  <a id="see-also"></a>
  [See also](extensions-gateway/#see-also)

<!-- section-nav:start -->

## In this section

- [Extension structure](/docs/guide/extensions-structure/)
- [Installing and managing](/docs/guide/extensions-install/)
- [Gateway integration](/docs/guide/extensions-gateway/)

<!-- section-nav:end -->
