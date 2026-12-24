---
title: "Extension system"
---


Extensions can provide shims, transports and CLI commands. Manifests declare capabilities, registries resolve component ownership, and the gateway loads transports when building their lanes.

See [extension management](../guide/extensions/) and [extension authoring](../contributing/adding-an-extension/).

![extension-lifecycle](/assets/en/images/extension-lifecycle.svg)

## Discovery and registration

An extension manifest describes its identity and the kinds of components it provides. Extension management handles discovery, installation and loading; component-specific handlers register the provided objects. The manifest is not itself a converter or transport.

| Component kind | Purpose |
|---|---|
| Shims | Provider declarations and adaptations |
| Transports | Alternative upstream I/O |
| CLI commands | Additional command-line functionality |

## Host boundaries

The core contracts define the interfaces that extension authors implement. The gateway consumes registered components through those interfaces. An extension does not need to modify the gateway source to add a provider or transport.

Installation makes an extension available for discovery; configuration determines which provider and transport a gateway uses. These are separate steps, so installing an extension does not automatically route requests to it.

## Authoring workflow

Generate a scaffold with ext new, implement the declared components, validate the package with ext check, and install it into the target environment. See [extension authoring](../contributing/adding-an-extension/) and [custom transports](../gateway/custom-transports/).
