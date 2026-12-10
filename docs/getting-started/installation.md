---
title: Installation
---

# Installation

!!! info "Requirements"
    Python **≥ 3.10** is required. On Python 3.11+ the core has no third-party runtime dependency; Python 3.10 adds only `typing_extensions`, the standard library's `typing` backport.

## Library

```bash
pip install llm-rosetta
```

## Gateway

### pip

```bash
pip install llm-rosetta-gateway
```

The gateway is published as its own distribution and depends on a compatible
`llm-rosetta` core. `pip install "llm-rosetta[gateway]"` still works as a
transitional alias that installs both.

The gateway has **zero external runtime dependencies** — it uses vendored stdlib-only modules for HTTP server and client.

### Docker

Three image variants are available on [DockerHub](https://hub.docker.com/r/oaklight/llm-rosetta-gateway):

| Tag | Base | Size | Use case |
|-----|------|------|----------|
| `:<ver>` / `latest` | Alpine + binary | ~21 MB | Default, smallest |
| `:<ver>-glibc` | debian:trixie-slim + binary | ~100 MB | glibc-only environments |
| `:<ver>-python` | python:alpine + pip | ~80 MB | Need pip extensions; also runs `ext install-cli` |

No image carries Node.js or an agent CLI: `llm-rosetta ext install-cli <id>` installs them into `/config/tools`, so they stay when the image changes ([External programs](../guide/extensions.md#external-programs)).

The mounted `/config` is the gateway's ROOT — `config.jsonc`, `extensions/`, `tools/`, `data/`, `state/` and `cache/`. See [Paths and the ROOT](../gateway/paths.md).

```bash
# Default (Alpine, recommended)
docker pull oaklight/llm-rosetta-gateway:latest

# Run with config volume
docker run -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway

# Custom UID/GID mapping
docker run --user $(id -u):$(id -g) -p 8765:8765 -v /path/to/config:/config oaklight/llm-rosetta-gateway
```

Or use Docker Compose — see `docker/docker-compose.yaml` in the repository. It mounts `./config` next to itself, so create `docker/config/` before the first start and give it to the uid the container runs as:

```bash
mkdir -p docker/config && sudo chown "${PUID:-1000}:${PGID:-1000}" docker/config
docker compose -f docker/docker-compose.yaml up -d
```

#### Building from source

The images above install released wheels. To run the gateway from a checkout
instead, `docker/docker-compose.source.yaml` builds `docker/Dockerfile.source`,
which installs both distributions (`packages/llm-rosetta` and
`packages/llm-rosetta-gateway`) straight from the working tree:

```bash
git clone https://github.com/Oaklight/llm-rosetta.git
cd llm-rosetta
mkdir -p config   # the container runs as ${PUID:-1000} and cannot create it
docker compose -f docker/docker-compose.source.yaml up -d --build
```

Without Compose:

```bash
docker build -f docker/Dockerfile.source -t llm-rosetta-gateway:src .
mkdir -p config
docker run --user "$(id -u):$(id -g)" -p 8765:8765 -v "$PWD/config:/config" llm-rosetta-gateway:src
```

The source file mounts the repository's `config/`. Both compose files run the
container as `${PUID:-1000}:${PGID:-1000}` through Compose's `user:` directive:
the image declares `USER appuser` (uid 1000), `user:` replaces it, and nothing
else reads the pair. The bind-mounted `config/` must be writable by that same
uid — create it before the first start, and if your user id is not 1000, pass
it through:

```bash
PUID=$(id -u) PGID=$(id -g) docker compose -f docker/docker-compose.source.yaml up -d --build
```

Compose creates a missing bind-mount directory as `root`, and the first run
writes `config.jsonc` there, so a directory owned by a different uid stops the
container at startup: the entrypoint exits with one of two HOME errors —
`error: cannot create HOME=… as uid …` when it cannot create the directory,
`error: HOME=… exists but is not writable by uid …` when it exists but that
uid cannot write it — instead of letting the gateway fail later. The plain
`docker run` form does not read `PUID`; use `--user` there, as the example
above does.

A uid other than 1000 has no passwd entry in the image, so Docker leaves `HOME` at `/`, which the process cannot write. The source file passes `HOME=/config/home` for that case and the entrypoint creates it; the image file leaves it to the entrypoint, so an image built before this change keeps whatever `HOME` it had. The default uid keeps `/home/appuser` either way. This means a `PUID`/`PGID` other than 1000 needs an image that contains this entrypoint — an image published after this change; pair an older tag with a foreign uid and `HOME` stays at `/`. The Sign in with ChatGPT record lives under the data directory (`<ROOT>/data/shim-auth/<provider>`), so it lands under `config/` in the container; that is the second reason the directory must belong to the runtime uid. The shim archive cache is at `<ROOT>/cache` (`config/cache` in the container), whether or not `HOME` is writable.

The two files are separate entry points — `docker/docker-compose.yaml` runs the
published image, `docker/docker-compose.source.yaml` builds from the checkout —
and both publish port 8765, so run one at a time.

The release path is unchanged: `make build-docker` still builds
`docker/Dockerfile`, which installs wheels from `dist/` or PyPI.

### Extensions in the container and the binary

The image (and the compiled binary) has no separate `llm-rosetta` script and no pip. The gateway binary forwards the `ext` command, so an extension installs with the standard-library installer:

```bash
docker run --rm -v ./config:/config oaklight/llm-rosetta-gateway llm-rosetta-gateway ext install kilo_free
```

Both entrypoints set `LLM_ROSETTA_EXTENSIONS_DIR` to `/config/extensions` unless you set it, so installed extensions (and the vendors the gateway installs by itself at start) live in the config volume and survive the container. The directory must be writable by the container's uid, like `HOME`; the entrypoint exits with one line naming the directory and the uid when it is not. A run that replaces the entrypoint with `--entrypoint` gets no default. The entrypoints write the config template only when the server starts: `ext`, `init`, `add`, `gateway usage` and a shell do not create `config.jsonc`. See [Extensions](../guide/extensions.md).

The compiled binary is built with Nuitka; `make build-binary-musl` builds the musl (Alpine) binary in a `python:3.12-alpine` container and pins Nuitka to 4.2.1, because 4.4 stops the Alpine build before it compiles anything. Inside a binary, `ext check` skips the wheel check ("pip is not available").

## Development

```bash
git clone https://github.com/Oaklight/llm-rosetta.git
cd llm-rosetta
pip install -e "packages/llm-rosetta[conformance]" -e packages/llm-rosetta-gateway
```
