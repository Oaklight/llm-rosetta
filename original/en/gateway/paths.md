---
title: Paths and the ROOT
---

# Paths and the ROOT

Everything a gateway install writes lives under one directory: the **ROOT**. A pip install, a native binary and the container resolve the same layout, so a backup, an extension install and a migration all have one directory to name.

## The default ROOT

| Platform | Default |
| --- | --- |
| Linux | `$XDG_DATA_HOME/llm-rosetta`, or `~/.local/share/llm-rosetta` when the variable is unset |
| macOS | `~/Library/Application Support/llm-rosetta` |
| Windows | `%LOCALAPPDATA%\llm-rosetta`, usually `C:\Users\<user>\AppData\Local\llm-rosetta` |
| Container | `/config`; the image sets `LLM_ROSETTA_HOME=/config` |

`LLM_ROSETTA_HOME` moves the ROOT; a relative value is anchored at the current directory. Two older variables still name one directory rather than the ROOT: `LLM_ROSETTA_EXTENSIONS_DIR` and `LLM_ROSETTA_TOOLS_DIR`. An ordinary install leaves both unset.

The default is a data directory, not `~/.config`, because most of the tree is runtime state: agent CLIs and Node.js under `tools/`, wheels under `extensions/`, SQLite databases, vendor login stores and caches. Dotfiles and backup tools commonly sync `~/.config` in full and skip `~/.local/share`, which would copy the runtime and the stored credentials into a text-config backup. The one file an operator edits, `config.jsonc`, stays at the ROOT root; `--config` keeps it anywhere else.

## What lives where

```text
<ROOT>/
  config.jsonc            the configuration; `gateway init` writes it here
  extensions/             installed extension wheels
  tools/                  agent CLIs installed by `ext install-cli`
    bin/                  their entry links; first on PATH at startup
  data/                   back this up
    keys.db               gateway API keys
    gateway.db            request log and metrics (SQLite, WAL)
    lanes/<provider>/     one agent profile per lane; mode 0700
    tunnel/               tunnel profile (`profile.json`)
  state/                  runtime state; safe to delete
    tunnel/               tunnel control socket
    run/
    locks/                layout, install and shim-source locks
  cache/                  regenerable
    manifests/            shim-source indexes and install records
```

- `data/` is what to back up: the databases, the vendor login stores and the tunnel profile.
- `state/` and `cache/` may be deleted; the gateway recreates them and rebuilds the cache.
- Profiles under `data/lanes/` are created with mode `0700`, and their files with `0600`, because they hold vendor sign-in material.
- `server.data_dir` overrides the data directory for one config; a relative value is resolved against the config file, and the default is `<ROOT>/data`. The ROOT does not follow `--config`.
- `shims.cache_dir` overrides the shim cache; a relative value is resolved against the config file, and the default is `<ROOT>/cache`.

## Show the paths

`llm-rosetta gateway paths` prints the resolved paths; `--json` is for scripts:

```text
$ llm-rosetta gateway paths
root        /home/ada/.local/share/llm-rosetta
config      /home/ada/.local/share/llm-rosetta/config.jsonc
extensions  /home/ada/.local/share/llm-rosetta/extensions
tools       /home/ada/.local/share/llm-rosetta/tools
data        /home/ada/.local/share/llm-rosetta/data
state       /home/ada/.local/share/llm-rosetta/state
cache       /home/ada/.local/share/llm-rosetta/cache
lanes       /home/ada/.local/share/llm-rosetta/data/lanes
locks       /home/ada/.local/share/llm-rosetta/state/locks

migrated    yes  (/home/ada/.local/share/llm-rosetta/state/migrated.json)
```

`--json` also lists the environment variables that are set. `migrated` reports whether the pre-ROOT layout has been moved; a missing marker is a fact, not an error. The command creates nothing.

## Configuration discovery

Without `--config`, the gateway reads `<ROOT>/config.jsonc`. It no longer searches the working directory or the pre-ROOT locations: the layout migration moves those files into the ROOT (below). An explicit `--config` still names any file, which is how a config kept in dotfiles is used.

## Upgrading from a pre-ROOT install

0.14.0 moves a 0.13.x installation into the ROOT once, at the first `serve` (the `llm-rosetta-gateway` shortcut included). It takes `state/locks/layout.lock`, writes `state/migrated.json`, and a later start changes nothing.

| Pre-ROOT | In the ROOT |
| --- | --- |
| `~/.config/llm-rosetta-gateway/`, `~/.llm-rosetta-gateway/`, `$XDG_CONFIG_HOME/llm-rosetta/` | merged in; a colliding file is archived under `state/migration-conflicts/<UTC>/` |
| `config.jsonc` and the proxy configs (`argo.jsonc`, `asksage.jsonc`, `config.argoapi.jsonc`) | `config.jsonc` at the ROOT; the first `config.jsonc` wins |
| `./config.jsonc` | copied to `<ROOT>/config.jsonc`, and left in place |
| `data/keys.db`, `data/gateway.db` | `data/`, with their `-wal` / `-shm` / `-journal` sidecars |
| `data/acp/` | `data/lanes/` — in a legacy config directory and in an old container volume's `data/acp` alike |
| `data/extensions/`, `data/tools/` | `extensions/`, `tools/` (siblings of `data`, not children) |
| `shims-cache/`, `$XDG_CACHE_HOME/llm-rosetta/shims/` | `cache/` |
| `tunnel/profile.json` | `data/tunnel/profile.json` |
| `tunnel/` control sockets | not moved; archived under the conflict directory, because a socket cannot be moved and the next start creates its own |

A collision is archived, never overwritten. A tree that cannot be read is recorded as an error and the run continues; the server still starts. The marker prevents a second full run; the two old names inside the ROOT are still checked on every start (below), and a move never deletes a file it could not place.

The Docker volume is the ROOT. A volume written by a pre-ROOT image carries `data/acp` and `shims-cache` directly under `/config`; the first start moves them to `data/lanes` and `cache`. That check also runs on a volume that already carries the marker, so a volume written by an early 0.14 development image does not keep the old names.

## Not the same as `gateway migrate`

`llm-rosetta gateway migrate` rewrites **names** retired in 0.14.0 in a config, a database or source code. It does not move files; the layout migration above is automatic and separate. `gateway init` writes the template at `<ROOT>/config.jsonc`; the first `serve` creates the rest of the layout.
