---
title: "Manage shims"
---


## Shims { #shims }

**Shims** sits under **Providers** in the rail, because a provider is a shim plus a credential. Three views of one catalogue:

| View | Holds |
|------|-------|
| **Installed** | Every registered shim, grouped by vendor — one card per vendor, one row per format — with its model type tag, the providers using it and a switch that declares it enabled or disabled |
| **Available** | Every vendor the manifest sources publish (`argonne`, `contrib`, or a URL source), grouped by source — one card per vendor with its maturity and state — with install, remove and pin actions |
| **Sources** | Where shims load from: the built-in switch, the manifest sources, and each source's state |

**The filter sees what is not installed yet.** The Installed view lists what this gateway runs, so a package one click away used to read as missing: searching `alcf` on a gateway running only Argo said *no shims*. A query that matches an uninstalled catalogue package now adds an **Available, not installed** section under the installed rows — the same package cards the Available view uses, ready to install without leaving the search. Without a query the section is absent, because it would then be the whole Available view.

A vendor's shims share one logo and one heading — a keyless pool is named for its product (`Kilo`, `OpenCode Zen`) and carries a **Free** chip beside **Ext**; a row stays one per shim, because enable, add-provider and the switch act on a shim. The filter box narrows by shim, vendor and format, and a vendor is LLM-first then alphabetical. A search also lists the source vendors it matches that are not installed, under *Available, not installed*, with the same cards the Available view draws.

**Add provider from a row.** The **+** on a shim row and **Add provider** on an Available vendor card open the provider form with the id suggested from the vendor (unique against the configured providers), the shim's own base URL, the shim selected, and the capability it serves ticked — an LLM shim in the type tree, any other in its endpoint section. The id rule and the capability tick live in one function, so every entry point lands in a form that can be saved.

**Sources** carries the top-level `shims` section (see [External Shim Sources](configuration/#external-shim-sources)): the knobs — cache directory, index freshness (`remote_ttl`) and fail-startup-on-a-bad-source. A vendor of a manifest source is installed from its card in **Available**, or ticked in the manifest-sources editor here. **Save** persists the section and re-applies it, so a source removed here stops loading without a restart; **Re-read manifests** fetches every index again. A source that fails is reported here without stopping the gateway. The legacy `presets`, `remotes` and `paths` keys are retired: the config loader refuses them and names the replacement (`extensions.install`, `extensions.sources`, or a proper extension folder).

**Available.** One section per manifest source, with its repository link, then one card per vendor it publishes ([manifest sources](../guide/shims/#manifest-sources)). A card is a disclosure, closed by default: its head carries the vendor's mark and name, a **Free** chip for a keyless pool, the maturity and the state (*installed*, *selected*, *available*, *skipped*, *failed*), then the version and shim count; the body names the release, whether its `requires` matches this core, a pin, the tags, the shims (each loaded one with its enable switch), and the entry that selects or excludes the vendor. The name and the mark come from the release record's `label` and `logo` (the record the gateway would install, a pinned one when a pin holds); without them the installed vendor's own `group_label` and `logo` are used, then the vendor key and its initials. **Install** removes an exclusion of the vendor and adds `<source>:<vendor>` only when nothing else installs it. **Remove** never refuses: it drops the vendor's own entries and, when a tag, a `*`, or a shared entry would still install it, writes `!<source>:<vendor>`. A dropped pin is named in the toast. A pinned vendor offers **Update to X** and **Follow latest**, an unpinned installed one **Pin this version**; a pin replaces an earlier pin rather than adding a second. A vendor the gateway installed because a provider names one of its shims names those providers (*Installed for the providers that use it: kilo-paid*) and offers no **Remove**: no config entry carries it. The trust warning is on every card that is not installed yet: a vendor installs code, not a manifest.

**Loaded shims.** The installed view lists every shim that runs, grouped by the source it came from; a shim stopped by `shims.disabled` stays, since its switch lives there. Each group head carries the source's state, version, count and any failure. A shim registered by an installed package that has no `provider.yaml` for the walk to find is filed under the distribution that provides it, carries the **Ext** badge like a source-installed one, and is read-only for the same reason. Every definition is read-only here: a built-in ships inside the package, and an installed extension is a fetched artifact that the next update would overwrite. A shim can also be **disabled** and re-enabled through `shims.disabled` — a declaration rather than a deletion, so the same definition comes back. The reason a definition is read-only is on the row.

**Vendor manifests.** A `<vendor>/provider.yaml` with no identity is a vendor manifest: the connection defaults every shim below it inherits, field by field. The inventory draws it as its own row above the shims it feeds, labelled `manifest`. Opening it shows the file beside an inheritance panel — one row per field, and one per header because `headers` merges per key — naming the shims that inherit the field and the ones that override it. While the text is edited the panel re-runs the merge against every leaf, marks the fields the edit touches and counts the shims whose effective values would change, so a `base_url` edit shows that it reaches every leaf which does not declare its own. Saving writes the file, reloads the shim sources, and names the shims whose effective values changed. An edit is validated against the manifest shape of the provider schema, so a file that grows a `name` is refused instead of becoming a shim; a manifest from a built-in or remote source is read-only with the same reason a shim there carries. A manifest is not a shim: it has no name, and it never appears in a provider picker.

![Shims page — installed](/assets/en/gateway/images/admin-shims.png)

!!! warning
    An installed extension runs third-party Python (`transforms.py`, a
    transport) at load time. Only add sources you trust, and prefer pinning a
    version.
