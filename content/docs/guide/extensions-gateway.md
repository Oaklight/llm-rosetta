---
title: "Gateway integration"
---


## The gateway and extensions

The gateway's `extensions` section selects what to install from extension indexes and switch off as a whole; `shims.disabled` switches off one shim. See [External shim sources](../gateway/configuration/#external-shim-sources). An extension that is installed loads whether or not `extensions.install` still selects it. A shim name that core already registers wins: it is not replaced, and the extension's status says which owner holds the name. A vendor that moved out of core is installed by itself when a config names its shim ([Migrating to 0.14](migrating-to-0.14/#moved-to-contrib)).

An extension can add commands: `llm-rosetta <id> <verb>` (for example `llm-rosetta-gateway argo tunnel` reaches the same area through the gateway entry). The names `ext`, `help`, `gateway` and `serve` are reserved against extension ids.
## See also

- [Adding an extension](../contributing/adding-an-extension/): `ext new`, `ext check`, `ext migrate`, the tree contract.
- [Provider Shims](shims/): the shim kind in detail.
- [Shim Placement and Maturity](shim-placement/): what lives in core and what in an extension repository.
