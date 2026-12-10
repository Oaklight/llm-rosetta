---
title: Upgrading
---

# Upgrading the gateway

The gateway is its own distribution, `llm-rosetta-gateway`. It depends on the
conversion core, `llm-rosetta`. Both are built from one repository and share a
version number, so "which versions go together" has one answer: the same one.

## Version policy

- **Lockstep until 1.0.** A release `v0.15.0` publishes `llm-rosetta 0.15.0`
  and `llm-rosetta-gateway 0.15.0`. The release workflow refuses a tag whose
  two `__version__` values disagree.
- **Same-minor compatibility.** The gateway declares
  `llm-rosetta>=0.14.0.dev0,<0.15`: core patch releases are accepted without a
  new gateway, while a new core minor line requires a matching gateway release.
  The `.dev0` lower bound exists so a dev pair on TestPyPI resolves; the final
  `0.14.0` release drops it (`>=0.14.0,<0.15`), so a released gateway cannot
  pull a development core from PyPI.
- **Dev builds** (`0.14.0.devN`) go to TestPyPI. Install both packages by exact
  version, because the `gateway` extra does not pin its pair:

  ```bash
  pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    llm-rosetta==0.14.0.devN llm-rosetta-gateway==0.14.0.devN
  ```

  A Docker image built for one is tagged with that pre-release version
  (`0.14.0.devN-dev`; `:dev` follows the newest). They are for testing the
  release line, not for production.

## 0.14.0: the ROOT layout

0.14.0 puts the config file, extensions, agent CLIs, databases, lane profiles and caches under one per-user ROOT — `$XDG_DATA_HOME/llm-rosetta` on Linux, `~/Library/Application Support/llm-rosetta` on macOS, `%LOCALAPPDATA%\llm-rosetta` on Windows, and `/config` in the container. `LLM_ROSETTA_HOME` moves it as a whole.

The first start migrates a 0.13.x installation into the ROOT and writes `state/migrated.json`; later starts change nothing. The gateway no longer searches `./config.jsonc` or the old `~/.config` locations after that, so an existing config is moved rather than read where it was. A container volume written by a pre-ROOT image is cleaned of `data/acp` and `shims-cache` at the first start as well. Back up the ROOT before the first 0.14.0 start; `data/` is the part that cannot be rebuilt. See [Paths and the ROOT](paths.md).

## Upgrade with Docker

The image installs both packages at the same version, so upgrading the image
upgrades the core with it — there is no second step.

```bash
docker pull oaklight/llm-rosetta-gateway:0.15.0-python
docker compose pull && docker compose up -d
```

- Pin an exact tag in production. `:latest-python` follows the newest release;
  it is convenient for a test box and surprising in production.
- Never run a development tag in production: it names a pre-release, not a
  released pair.

## Upgrade with pip

```bash
pip install -U "llm-rosetta[gateway]"    # gateway + its compatible core
pip install -U llm-rosetta-gateway       # gateway; core moves only if the range requires it
pip install -U llm-rosetta               # core only (library users)
```

`llm-rosetta[gateway]` is a one-release meta alias: it resolves the gateway
package and lets the gateway pull the core version it was tested against. The
idiomatic "upgrade the whole stack" command is therefore the first one.

If you installed the gateway on its own, upgrading it is enough: pip resolves
the newest core the gateway's range allows. Upgrading the core on its own is
safe while the gateway's range accepts it; if it does not, pip reports the
conflict instead of producing a pair that was never tested.

## Check what you run

```bash
llm-rosetta-gateway --version
# llm-rosetta-gateway 0.15.0 (llm-rosetta 0.15.0)
```

```bash
curl -s http://localhost:8765/health | jq .versions
# {"gateway": "0.15.0", "core": "0.15.0"}
```

The startup banner prints the same pair, and **Settings** in the admin panel
shows the gateway version — with `· core v…` appended when the two differ.

## Rolling back

- **pip:** install the pair explicitly, so the resolver cannot keep a newer
  core with an older gateway:

  ```bash
  pip install "llm-rosetta-gateway==0.14.0" "llm-rosetta==0.14.0"
  ```

- **Docker:** change the image tag back. The image carries both packages, so
  the rollback is atomic.

Configuration files are not versioned by the package: the gateway migrates an
older config on load (and keeps a `.pre-migration.bak` beside it), so a
rollback to a build that predates a migration is the case to check before
downgrading — keep the backup the upgrade left behind.
