---
title: "Extension structure"
---


## Repository and extension layout

Both extension repositories follow the same core layout contract. Optional components appear only when the extension provides the corresponding capability.

```text
README.md  README_en.md  README_zh.md  HANDOVER.md  AGENTS.md  CONTRIBUTING.md
skills/                  guidance for coding agents (new-extension, review-extension)
scripts/                 repo-level checks; argo-tunnel.py is the generated single-file copy of the tunnel
.github/workflows/       CI
packages/
  <id>/                  one extension; the folder is the package
    pyproject.toml       own name and version; pip installs it
    plugin.yaml          id, name, version, maturity, requires, provides, summary (en/zh)
    README.md            a symlink to README_en.md
    README_en.md  README_zh.md   English and Chinese docs, cross-linked
    __init__.py          the folder is the package (imported as llm_rosetta_ext.<id>, a PEP 420 namespace package)
    provider.yaml        vendor manifest (connection, logo, group, group_label, fields) — never a shim
    <type>/              one directory per model type: llm/, embeddings/, rerank/, decisions/ …
      provider.yaml      the lone lane of that type — or, once a second lane exists, the first moves down:
      <format>/          a lane directory per wire format (chat_completions, messages, open_responses, …)
        provider.yaml    the lane
        transforms.py    field-level transforms (optional)
    auth.py              optional credential exchange (vendor root; a leaf may override it)
    quota.py             optional allowance probe(s), PROBES (vendor root or a leaf)
    model_utils.py       optional shared model-list helper (reserved name)
    transport/           optional lane code; transport/__init__.py exposes TRANSPORTS
    commands.py          optional commands; exposes COMMANDS
    tests/
```

The rules the core loader enforces:

1. A vendor directory is never a shim: its `provider.yaml` is the manifest, and every lane sits below it. Adding `name`/`model_type`/`format` to it turns it into a leaf and breaks every lane below.
2. A type directory is always present, even for a single-lane type (`llm/provider.yaml`). A `<format>/` level appears only when that type holds more than one lane; the first lane moves into `<type>/<format>/` when the second arrives. `llm-rosetta ext new` does this move for you.
3. `auth.py` and `quota.py` are executed as standalone modules: standard library only, no relative imports. `transforms.py` may use relative imports.
4. `llm_rosetta_ext` is a PEP 420 namespace: never an `__init__.py` at its top level, and extensions never import each other — the standard library and `llm_rosetta.contracts.*` only.

[ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib) · [ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne)

## `plugin.yaml`

The manifest is checked against `llm_rosetta/contracts/extension_manifest.schema.json`, and the host reads it before it imports a line of the extension. A core that cannot run the extension skips it with one sentence instead of failing on import.

```yaml
id: acme
name: Acme
version: 0.1.0
maturity: experimental        # experimental | beta | stable
requires:
  surface: 1                  # must equal the core's SURFACE_VERSION
  ir: 1                       # must not exceed the core's IR_VERSION
provides:
  shims: [acme--chat_completions]
  transports: [acme_cli]
  commands:
    hello:
      en: "Say hello"
summary:
  en: "Acme extension for llm-rosetta."
```

| Key | Meaning |
|-----|---------|
| `id`, `name`, `version`, `maturity`, `requires`, `provides` | Required. `provides` must list at least one of `shims`, `transports`, `commands`. |
| `provides.shims` | Shim names: the id itself, `<id>--<name>`, or `<id>_<lane>--<name>`. |
| `provides.transports` | Transport ids the extension implements. A shim's `connection.transport` resolves to its own extension's transport first, then a host built-in, then a transport of an extension listed in `requires.extensions`. |
| `provides.commands` | Verbs the extension adds, each with a one-line summary per language (`en` required). `llm-rosetta <id> <verb>` runs one; underscores in the id are written as hyphens. |
| `requires.extensions` | Ids of other extensions whose transports this one names. |
| `external` | Programs the extension drives and does not ship (`name`, `check`, `minimum`, `install_hint`, and `install`, the exact-version install spec that [`ext install-cli`](#external-programs) follows); `ext doctor` reports them. |
| `platforms` | A subset of `linux`, `darwin`, `windows`. |
| `tags`, `homepage`, `summary` | Listing metadata. |

Compatibility is two comparisons: `requires.surface` equals `SURFACE_VERSION`, and `requires.ir` does not exceed `IR_VERSION`, plus `platforms`. See [The version constants](../api/index/../#version-constants).
## What each kind means

| Kind | The loader reads | Registered by |
|------|------------------|---------------|
| `shims` | The shim tree: `provider.yaml` files and the `auth.py` / `quota.py` / `transforms.py` sidecars. The tree contract is in [Provider Shims](shims/#declarative-provider-directory). | The shim layer |
| `transports` | `llm_rosetta_ext.<id>.transport`, which exposes `TRANSPORTS`, a mapping of transport id to factory. | The gateway |
| `commands` | `llm_rosetta_ext.<id>.commands`, which exposes `COMMANDS`, a mapping of verb to callable. | The command line |

Core manages packages only. What a `provides` kind means belongs to the layer that owns it, and that layer registers a handler for the kind (`register_kind_handler`). A handler registered after the first load is applied to the extensions already loaded. A bad extension is skipped and named, and never stops the others.
