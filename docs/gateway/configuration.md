---
title: Configuration
---

# Configuration

This page covers the gateway's configuration file format in detail.

!!! tip "Configuration reload"
    The gateway does **not** watch the config file for changes. To apply changes, either restart the gateway process or use the [Admin Panel](admin-panel.md) / [Admin API](../api/admin.md) — changes made through the admin interface are hot-reloaded without restart and persisted back to the config file.

## Providers

Each provider entry requires an `api_key`, `base_url`, and optionally a `type` specifying the API standard:

```jsonc
"providers": {
  "my-openai":   { "type": "chat_completions",      "api_key": "sk-...",     "base_url": "https://api.openai.com/v1" },
  "my-anthropic": { "type": "messages",        "api_key": "sk-ant-...", "base_url": "https://api.anthropic.com" },
  "my-google":   { "type": "google_generate",            "api_key": "AIza...",    "base_url": "https://generativelanguage.googleapis.com" }
}
```

Provider names are user-defined strings (e.g. `"my-openai"`, `"prod-claude"`). The `type` field specifies which API standard to use.

Available types: `chat_completions`, `open_responses`, `messages`, `google_generate`, `google_interactions`.

### Using Shims

Instead of `type`, you can use a `shim` field to reference a registered provider shim. A shim is a lightweight identity card that declares which base API standard a provider uses, along with connection defaults and field-level transforms.

```jsonc
"providers": {
  "my-deepseek":   { "shim": "deepseek--chat_completions",   "api_key": "${DEEPSEEK_API_KEY}" },
  "my-volcengine": { "shim": "volcengine--chat_completions",  "api_key": "${VOLCENGINE_API_KEY}", "base_url": "https://ark.cn-beijing.volces.com/api/v3" }
}
```

When `shim` is specified:

- The **base type** is resolved automatically (e.g. `deepseek--chat_completions` → `chat_completions`)
- **Default `base_url`** and **`api_key` env var** are populated from the shim if not set in config
- **Field-level transforms** are applied during request/response conversion (e.g. Volcengine's shim strips `logprobs` and `top_logprobs` fields that its API does not support)

Built-in shims: `openai--chat_completions`, `openai--open_responses`, `anthropic--messages`, `google--google_generate`, `deepseek--chat_completions`, `volcengine--chat_completions`.

You can also register custom shims programmatically via `register_shim()`.

### Provider groups { #provider-groups }

`provider_groups` declares one account shared by several LLM channels. A group
is one credential scope: its key, token command, sign-in exchange or key ring
lives on the group, while each channel owns its shim, endpoint, models path and
lane settings. The loader compiles each channel to the runtime provider id
`<group>/<channel>`; models route to those compiled ids, and the grouped
document remains the only thing the admin edits. An absent `provider_groups`
section changes nothing for a flat `providers` config.

```jsonc
{
  "extensions": { "install": ["argonne:argo"] },
  "provider_groups": {
    "argo": {
      "label": "Argo",
      "api_key": "${ARGO_API_KEY}",
      "models_path": "/v1/models",
      "channels": {
        "claude": { "shim": "argo--messages" },
        "gpt": { "shim": "argo--open_responses" },
        "gemini": {
          "shim": "argo--chat_completions",
          "base_url": "https://apps.inside.anl.gov/argoapi/gemini",
          "models_path": "/gemini/models"
        }
      }
    }
  },
  "models": {
    "claude-sonnet": {
      "providers": [{"name": "argo/claude", "upstream_model": "claude-sonnet-4-5"}]
    }
  }
}
```

A group may declare `label`, `logo`, `logo_dark`, `models_path`, the shared
credential keys (`api_key`, `auth_fields`, `token_command`,
`token_command_env`, `token_refresh_interval`), `proxy`, `quota`,
`key_affinity`, its `channels`, and optional non-LLM endpoint faces. A channel
may declare `shim` or `type`, `base_url`, `models_path`, `url_template`,
`stream_url_template`, `enabled`, `timeout`, `proxy`, `session_header`,
`transport`, `transport_options`, `lane` / `acp` / `acp_argv` / `acp_env`,
`circuit_breaker`, `supports_custom_tools`, `hoist_system_messages`,
`preflight_token_count`, `max_tool_description_length` and
`allow_permission_widening`. A channel may not carry a credential key; naming
one is refused with an error telling you to set it on the group. Group and
channel ids use letters, digits, `.`, `_` and `-` (starting with a letter or
digit) and must not collide with each other or with a flat provider.

Worked ALCF example — three clusters under one Globus sign-in supplied by the
`alcf` extension's `auth.py` exchange:

```jsonc
{
  "extensions": { "install": ["argonne:alcf"] },
  "provider_groups": {
    "alcf": {
      "label": "ALCF",
      "channels": {
        "metis": { "shim": "alcf_metis--chat_completions" },
        "minerva": { "shim": "alcf_minerva--chat_completions" },
        "sophia": { "shim": "alcf_sophia--chat_completions" }
      }
    }
  },
  "models": {
    "inkling": {
      "providers": [
        {"name": "alcf/minerva", "upstream_model": "inkling-bf16"},
        {"name": "alcf/sophia", "upstream_model": "inkling-bf16"}
      ]
    }
  }
}
```

Combine both examples in one config by adding `"argonne:argo"` beside
`"argonne:alcf"` in `extensions.install`. Model ids shown here are illustrative;
use what the channels' **Fetch Models** action discovers. The admin's provider
group card and **Fetch all channels** workflow are described in
[Manage providers](admin-panel.md#provider-groups).

### External Shim Sources

Shims need not live inside the package. The top-level `extensions` section reads
**extension indexes** and installs vendors from them, so a shim set can be
maintained in its own repository and consumed without rebuilding the gateway
image. A source is an index (`index.json`) published by an extension
repository; an install is an [extension](../guide/extensions.md) wheel placed
in the extensions directory. The `shims` section keeps the per-shim switches
and cache settings.

```jsonc
"extensions": {
  // Extension indexes (catalogue ids or index URLs) and the vendors to
  // install from them: a vendor name, tag:<tag>, *, each optionally behind
  // "<source>:", or !<source>:<vendor> to exclude one. install without sources
  // reads contrib and argonne.
  "sources": ["contrib", "argonne"],
  "install": ["opendesign", "tag:tier:free", "argonne:*"],

  // Extension ids to switch off as a whole (the package stays installed).
  "disabled": ["claude"]
},
"shims": {
  // Shim names to switch off (the per-shim switch in the admin panel).
  "disabled": ["argo--messages"],

  "cache_dir": "./cache",   // optional; default <ROOT>/cache
  "remote_ttl": 86400,            // optional; index freshness (seconds)
  "strict": false                 // optional; true => a failed source aborts startup
}
```

These are the keys the gateway reads: `extensions.sources`,
`extensions.install`, `extensions.disabled`, `shims.disabled`,
`shims.cache_dir`, `shims.remote_ttl` and `shims.strict`.

!!! danger "Removed in 0.14.0"
    `shims.presets`, `shims.include`, `shims.exclude`, `shims.remotes` and
    `shims.paths` are no longer read, and the gateway no longer reads a
    `shims.yaml` from a directory. A config that still carries a non-empty one
    is **refused when it loads**, with
    `config: 'shims.<key>' was removed in 0.14.0: <advice>`. The refusal is in
    `load_gateway_config`, the runtime config builder; `load_config` returns the
    document unchanged so `migrate` can read and rewrite it. Run
    `llm-rosetta gateway migrate --config <path>` (dry run) and `--write` to
    rewrite `presets`, `include` and `exclude` into the new form; see
    [Retired keys](../guide/shims.md#retired-keys). A `remotes` entry (an
    explicit archive URL) and a `paths` directory have no rewrite: publish an
    extension index and list it in `extensions.sources`, or turn the directory into
    an [extension folder](../contributing/adding-an-extension.md) and install it
    into the extensions directory.

**Extension sources.** `sources` lists extension indexes: a catalogue id
(`contrib`, `argonne`), an index URL, or `{"url", "fallback", "token_env"}`. A
catalogue id resolves to the `releases/latest/download/index.json` of
`Oaklight/llm-rosetta-ext-contrib` or `Oaklight/llm-rosetta-ext-argonne`.
`install` selects vendors from them: `<vendor>`, `tag:<tag>` (matched whole,
e.g. `tag:tier:free`), `*`, each optionally behind `<source>:`; `!<vendor>` and
`!<source>:<vendor>` exclude a vendor and `<source>:<vendor>@<version>` pins
one. Per vendor the gateway installs the newest stable version whose
requirements match this core and interpreter (`surface` equal to
`SURFACE_VERSION`, `ir` not above `IR_VERSION`; a pre-release only when no
stable version is installable), downloads the wheel, checks its sha256 against
the index entry, and installs it into the extensions directory with core's
standard-library installer. It upgrades only when a newer installable version
appears. An entry that matches nothing in a source that answered is logged and
reported as a *not in the manifest* row. The index is reused for `remote_ttl`;
an unreachable source keeps the cached index and the last good install. Core
wins per shim: a shim name that core (or another owner) already registers is
not replaced, and the extension's status says which owner holds the name. See
[Manifest sources](../guide/shims.md#manifest-sources).

An installed extension loads whether or not `extensions.install` still selects it:
the selection decides what is installed and kept current, `shims.disabled`
what is switched off. Dropping a source or the whole `extensions` section does not
uninstall anything.

**Where extensions install.** The gateway installs into `<data dir>/extensions`.
When `LLM_ROSETTA_EXTENSIONS_DIR` is set it wins, and the `llm-rosetta ext`
commands read the same variable, so installing with them and serving from the
gateway meet in one place. The Docker images set it to `/config/extensions`.

**Standalone packages.** The ALCF, AskSage, Argo, free-endpoint and Open
Design shims ship outside core, in the `argonne` and `contrib` sources. Declare
a vendor with `extensions.install`: `argonne:alcf`, `argonne:argo`,
`argonne:asksage`, `contrib:tag:tier:free` (the free endpoints) and
`contrib:opendesign`. A provider config that still names one of these shims
without a declared source fails at startup with an error naming the vendor and
the `extensions.install` entry to add. A vendor that moved out of core is installed
by itself when a config names its shim.

**Cache and refresh.** Indexes and the install records are stored under
`cache_dir` (default `<ROOT>/cache`; a relative value is anchored at the config file) and
an index is reused for `remote_ttl` seconds. A warm cache covers a transport
failure, an HTTP error, a disk that cannot be written and an unset
`token_env`: the cached index is served and reported as stale. A `sha256`
mismatch is never masked, and an index whose `generated_at` is older than the
cached one never replaces it.

**Precedence.** On a shim-name collision core wins: built-ins first, then
installed extensions. An extension all of whose shims are held is skipped
before it is downloaded.

**Failure handling.** By default a bad source is logged, reported in the admin
panel, and skipped — the gateway still starts. Set `shims.strict: true` to abort
startup instead (an unknown `<source>:` qualifier in `install` is refused too).

**Programmatic use.** `llm_rosetta_gateway.apply_shim_sources(raw, config_path)`
applies a config dict; `create_app` also applies the section automatically.

!!! warning "Declared sources run code"
    An installed extension may ship a `transforms.py` or a transport, which is
    executed when the extension loads: the same trust level as `pip install`ing
    a package. An index is code execution at the trust level of the repository
    that publishes it. Only add sources you trust. The trust boundary is whoever
    can edit the config file.

### Non-LLM Endpoints

A provider entry can also serve embeddings, rerank, or decision traffic. Name the
dialect directly, or name a shim for that capability:

```jsonc
"providers": {
  // Explicit format: the path defaults to /v1/embeddings
  "openai": {
    "type": "openai",
    "api_key": "${OPENAI_API_KEY}",
    "embeddings_format": "openai"
  },
  // Endpoint shim: format, path and connection defaults come from the shim
  "acme-embed":  { "embeddings_shim": "acme--embedding" },
  "google-embed": { "embeddings_shim": "google--embedding" },
  "acme-rerank": { "rerank_shim": "acme--rerank", "rerank_path": "/v1/rerank" }
}
```

Each endpoint's settings also fit in one block named after it. The two
spellings are the same setting; the block is what the admin panel writes.

```jsonc
"providers": {
  // One account, two vendors: chat on one, embeddings on another.
  "frankenservice": {
    "type": "google_generate",
    "base_url": "https://generativelanguage.googleapis.com",
    "api_key": "${FRANKEN_KEY}",
    "embeddings": {
      "shim": "cohere--embedding",
      "base_url": "https://api.cohere.com/v2"
    }
  }
}
```

A provider entry is an **account**: one credential, one key ring, one refresh.
Each typed endpoint is a **face** of it and may stand on another vendor's host,
so `base_url` belongs to the face, not only to the entry. The block's fields are
`shim`, `format`, `path`, `enabled` and `base_url`.

The admin panel also stores a `preset` on the entry: the service the Basic
pane's **Provider preset** names (a shim name such as `openai--chat_completions`).
Nothing at runtime reads it. Each face still carries its own `shim`, because
the gateway infers no face from a vendor. The editor uses `preset` to fill a
face that has not been set by hand and to tell a face that follows the preset
from one set to another service; an entry without it opens on its LLM `type`.

`base_url` is a host, and `path` is the path on it — the request goes to
`base_url` + `path`. A version segment belongs in `path` (or in the shim's
default path), not in `base_url`: writing
`base_url: "https://api.cohere.com/v2"` with an endpoint path of
`/v1/embeddings` asks for `/v2/v1/embeddings`, which a real vendor answers with
a 404. The flat keys
`embeddings_format` / `embeddings_path` / `embeddings_shim` /
`embeddings_enabled` (and the `rerank_*` and `decisions_*` groups) still read,
and a load rewrites them into the block (`config_version` 5).

Precedence for each endpoint:

1. **shim**: the block's `shim` (or the flat `<type>_shim`); otherwise the
   provider-wide `shim` or `type` when that shim's `model_type` matches the
   endpoint
2. **format**: an explicit format beats the shim's format
3. **path**: an explicit path beats the shim's `connection.default_path` (used
   only when the effective format is the shim's), then the format's own default
   (Cohere uses `/v2/...`; Google's embedding path carries the model)
4. **host**: the endpoint's own `base_url`; otherwise the entry's `base_url`;
   otherwise the shim's `connection.base_url`. An endpoint that inherits the
   entry's host while no shim serving it declares that host is logged at
   startup, naming the hosts and the fix — that combination is almost always an
   entry written before the block existed, and it sends the endpoint to the
   wrong vendor. A dialect several vendors serve is not one vendor's host:
   `embeddings: {format: "openai"}` on SiliconFlow is accepted, because
   `siliconflow--embedding` serves it and declares SiliconFlow's host.
5. **credential**: the entry's (`base_url` / `api_key` defaults come from the
   shim). One entry is one credential; two vendors with two keys are two
   entries.

A `<type>_shim` that does not serve that capability is rejected at startup with
an error naming the shim's category. The gateway records each provider's
identity as the pair `(model_type, format)`; an LLM model routed to a provider
whose identity is `embeddings`, `rerank`, or `decisions` is rejected.

An endpoint declared on a `providers:` entry forwards **that entry's
credential**.  When the entry mints one — a `token_command`, or a shim whose
`auth.py` exchanges a stored record — the endpoint reads the same key ring the
chat lane uses, so one mint, one startup seed and one refresh loop serve every
endpoint of the provider, and a failed mint names its command and error on the
provider card instead of sending an empty credential upstream.  The quota state
is shared for the same reason: a credential a probe or a 429 demoted is skipped
by every endpoint, because the allowance belongs to the credential, not to the
endpoint.  An endpoint that receives a 401 re-mints once through the same
source and retries the request once; a second refusal is reported as it stands,
and a session-policy 401 — which needs a human sign-in — is never retried.

The sharing stops at measurement.  The endpoint does not poll the allowance,
so it takes no part in headroom weighting or in the "every credential is
spent" exclusion: it is excluded only by what the credential itself reports (a
demoted key, a provider block, or a rate-limit disable).

The legacy `embeddings_providers` / `rerank_providers` / `decisions_providers`
sections still load and are merged with the unified entries.  The pre-rename
spellings `embedding_providers` and `decision_providers` are no longer read: a
config that holds one fails at load and names the section that replaces it.  An entry in a legacy section has no `providers:` counterpart to
share a minted credential with, so one that mints stays disabled, with a reason
naming the section — move the provider to `providers:` to use it.

The model types are spelled `embeddings` and `decisions`, like the endpoints
they serve.  The config loader no longer reads the pre-rename spellings:
`embedding_format` / `embedding_path` / `embedding_shim` /
`embedding_enabled`, `default_embedding_format`, `embedding_models`,
`decision_format` / `decision_path` / `decision_shim`,
`default_decision_format`, a provider's `embedding:` or `decision:` block, or a
model tagged `"type": "embedding"` / `"type": "decision"`.  Each fails at load
with one `llm-rosetta-gateway: error: ...` line that names the file, the key
and its replacement, and exits 1.  `llm-rosetta gateway migrate --config <path>
--write` rewrites them; see [Migrating to 0.14](../guide/migrating-to-0.14.md#llm-rosetta-migrate).
A document older than the current `config_version` is still upgraded on load
(the original is kept beside it as `.pre-migration.bak`); only a document
already at the current version is rejected for an old spelling.

### Image Count Limits

Shims support `max_images` and `max_images_pattern` fields to enforce per-model image count limits:

| Field | Type | Description |
|-------|------|-------------|
| `max_images` | int | Maximum number of images allowed per request |
| `max_images_pattern` | str | Regex applied to the model name; the limit is only enforced for models whose names match the pattern |

When a request exceeds the limit, the oldest images are replaced with a text placeholder. If `max_images_pattern` is set, only matching model names are subject to the limit — others pass through unchanged.

**Example — the standalone Argo OpenAI shim:**

The Argo OpenAI shim declares `max_images: 50` with `max_images_pattern: "^(gpt|o\d)"`. This means:

- GPT and o-series models: truncated to 50 images
- Gemini and Claude models routed through the same provider: pass through unchanged

You can declare equivalent limits in a custom shim registered via `register_shim()`.

!!! tip "Resolution priority"
    The provider type resolution order is: `shim` → `type` → provider name (fallback).

!!! note "Backward compatibility"
    If both `shim` and `type` are omitted, the provider name itself is used as the type. A retired spelling in `shim` / `type` (e.g. `openai_chat`, `openai_responses`, `anthropic`, `google`, …) is rejected at startup with an error that names the file, the key and the replacement, and the gateway exits 1; it is no longer rewritten. Run `llm-rosetta gateway migrate --config <path> --write` to rewrite the config, see [Migrating to 0.14](../guide/migrating-to-0.14.md#retired-names).

### Enabling / Disabling Providers

Each provider supports an `enabled` field (default `true`). Disabled providers and their associated models are silently excluded from routing:

```jsonc
"my-openai": { "type": "chat_completions", "api_key": "sk-...", "base_url": "https://api.openai.com/v1", "enabled": false }
```

This is useful for temporarily taking a provider offline without deleting its configuration. The [admin panel](admin-panel.md) provides toggle switches for this.

### API Key Rotation

Each provider supports multiple API keys via comma-separated values. The gateway rotates through them in round-robin order:

```jsonc
"my-openai": { "type": "chat_completions", "api_key": "sk-key1,sk-key2,sk-key3", "base_url": "https://api.openai.com/v1" }
```

### Environment Variable Substitution

API keys support `${ENV_VAR}` syntax — values are read from environment variables at startup:

```jsonc
"my-openai": { "type": "chat_completions", "api_key": "${OPENAI_API_KEY}", "base_url": "https://api.openai.com/v1" }
```

### Dynamic Token Refresh (`token_command`)

For providers that use short-lived tokens (e.g. ALCF Inference Service with Globus OAuth), the gateway can run an external command to obtain and periodically refresh the API key:

```jsonc
"my-lane": {
  "shim": "vendor_lane--chat_completions",
  "token_command": ["python3", "/opt/vendor/token.py"],
  "token_refresh_interval": 3600
}
```

A shim can declare that command itself — `connection.token_command` in its `provider.yaml` — and then a provider needs no `token_command` at all. ALCF and AskSage ship theirs, so their providers are just `{"shim": "..."}`; a `token_command` you write on the provider still wins.

The provider type comes from `shim` — `type`, and then the provider's own key, are the
fallbacks. (`provider` is not a config key; a provider entry spelled that way never
resolved its shim.)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `token_command` | `list[str]` | — | Command argv; stdout is captured as the API key |
| `token_refresh_interval` | `int` | `3600` | Seconds between scheduled refreshes (minimum 60) |

When `token_command` is set:

1. The command runs **at startup** to seed the initial API key
2. A background task re-runs it every `token_refresh_interval` seconds
3. On upstream **401 responses**, the gateway triggers an immediate out-of-cycle refresh (debounced to avoid storms)
4. The command's stdout is used as the new key — comma-separated output is supported for multi-key round-robin

!!! note "`token_command` and `api_key` are mutually exclusive"
    If both are specified in the same provider entry, the gateway refuses to start. Use one or the other. A shim's `api_key_env` does not count as specifying a key: it is a *default* credential, and a configured command takes its place — so exporting `ALCF_API_KEY` next to a `token_command` provider is fine.

#### Exchanges that need code (`auth.py`)

`token_command` fits an exchange that is one program away. An OAuth profile does
not: the first sign-in is interactive, the refresh token rotates on every use,
and what the exchange keeps is a record rather than a string. A shim in that
position ships `auth.py` beside its `provider.yaml` and the gateway calls it
instead of a command — same startup seed, same background interval, same
reactive refresh after a `401`. Nothing changes in the provider config, so a
provider whose shim ships `auth.py` is still just `{"shim": "..."}`.

The two forms are alternatives: a shim declares one, and a `token_command` you
write on the provider outranks either. See
[Provider Shims](../guide/shims.md) for the module contract.

Until the exchange can produce a credential — for Sign in with ChatGPT, until a
human has signed in — the provider is reported as needing interactive setup in
its `token_status` and never sends a request upstream, rather than failing each
one with a `401`.

#### ALCF example with Docker

ALCF providers use Globus OAuth tokens, and the exchange ships inside the `alcf` extension (the `argonne` source; declare `extensions.install: ["argonne:alcf"]`), so only the token file needs mounting:

```yaml
# docker-compose.yaml
volumes:
  - ./config:/config
  - ~/.globus:/home/appuser/.globus              # Globus token file (rw for refresh)
```

Setup:

1. **Login on the host** (one-time): `python3 -m llm_rosetta_shim_alcf.providers.alcf.token --login`
2. **Start the container** with the volume mount above
3. **Add the provider** via the admin panel or `config.jsonc` — no `token_command` needed

The container runs as `${PUID:-1000}` (Compose's `user:` directive), so the mounted `~/.globus` must be writable by that uid for the refresh token to be updated in place.

### Per-Provider Proxy

Individual providers can use a specific proxy:

```jsonc
"my-anthropic": { "type": "messages", "api_key": "sk-ant-...", "base_url": "https://api.anthropic.com", "proxy": "http://proxy:8080" }
```

## Proxy Configuration

A global proxy can be set in the `server` section and applies to all providers unless overridden per-provider:

```jsonc
{
  "server": {
    "host": "0.0.0.0",
    "port": 8765,
    "proxy": "http://proxy.example.com:8080"
  }
}
```

Both HTTP and SOCKS5 proxies are supported:

```jsonc
// HTTP proxy
"proxy": "http://proxy.example.com:8080"

// SOCKS5 proxy (no auth)
"proxy": "socks5://proxy.example.com:1080"

// SOCKS5 proxy (with username/password)
"proxy": "socks5://username:password@proxy.example.com:1080"
```

The CLI `--proxy` flag overrides the config-level proxy for all providers.

## Unix Domain Socket

The gateway can listen on a Unix domain socket instead of TCP. This is useful for shared multi-user hosts (e.g. HPC login nodes) where `127.0.0.1` still exposes the service to all local users:

```jsonc
{
  "server": {
    "socket": "/run/user/1000/rosetta.sock"
  }
}
```

Or via CLI:

```bash
llm-rosetta-gateway --socket /run/user/$(id -u)/rosetta.sock
```

When `socket` is set, `host` and `port` are ignored. The socket file is:

- Created with **owner-only permissions** (`0600`) — other users on the host cannot connect
- **Automatically removed** on shutdown
- **Stale sockets cleaned up** on startup (if a previous instance crashed)

Combined with SSH `LocalForward`, this locks down the entire access chain end-to-end.

## Request Body Size

The inbound server accepts request bodies up to **50 MB** by default. A
deployment that forwards long tool-heavy conversations, or a document that
travels in a vision request, can raise the cap:

```jsonc
{
  "server": {
    "max_body_size": 100000000
  }
}
```

The value is in **bytes** and is the limit on the whole request body, applied
before parsing: a request above it is answered `413` and is not converted. The
floor is **1 MB** — a smaller value is clamped to it, because no provider
payload is that small and the value can only be a typo. A value that is not a
number is a load error naming the key, not a silent fallback to the default:
a deployment that thinks it raised the cap must not keep the old one.

## Model Routing

The `models` section maps model names to providers:

```jsonc
"models": {
  "gpt-4o": "my-openai",
  "claude-sonnet-4-20250514": "my-anthropic",
  "gemini-2.0-flash": "my-google"
}
```

When a request arrives with `"model": "claude-sonnet-4-20250514"`, the gateway looks up `my-anthropic` and forwards accordingly.

### Model Capabilities

Models can optionally declare capabilities using the dict format:

```jsonc
"models": {
  "gpt-4o": { "provider": "my-openai", "capabilities": ["text", "vision", "tools"] },
  "gemini-2.0-flash": { "provider": "my-google", "capabilities": ["text", "tools"] }
}
```

Available capabilities: `text`, `vision`, `tools`, `embedding`, `reasoning`. If not specified, defaults to `["text"]`. Note that `embedding` is mutually exclusive with `vision`/`tools`, and `reasoning` is mutually exclusive with `embedding`.

Capabilities are displayed in the [admin panel](admin-panel.md) and can be edited there.

### Routing Strategy

A multi-provider model chooses between its providers with a `routing` block:

```jsonc
"models": {
  "gpt-4o": {
    "providers": [
      {"name": "openai-prod", "weight": 5},
      {"name": "openai-backup", "weight": 1}
    ],
    "routing": {"strategy": "weighted", "affinity": "off", "sink": true}
  }
}
```

| Strategy | Description |
|----------|-------------|
| `weighted` | **(default)** Smooth nginx-style interleaving based on weights. Weights [5, 1] yield the sequence A A A A A B, not burst-then-switch. |
| `ordered` | The first eligible provider serves every request; the list order is the policy and weights are ignored. |
| `rotate` | Plain round-robin — every provider takes its turn, whatever its weight. |
| `least_used` | The provider that has served the fewest requests since the route was built. A process-local tie-breaker, not a load monitor. |
| `pace` | Weighted round-robin over the remaining allowance alone: the configured weight is ignored, and the provider with the most room left is spent first. |

Every strategy still applies the allowance weight (`weight × (0.25 + 0.75 × headroom)`); `pace` is
the one that drops the configured factor from that product.

A subscription lane with paid backups is `ordered`: list the subscription first and the paid providers after it, in the order they should be tried. Each request is served by the first lane that can take it, so a spent, blocked or rate-limited subscription hands over to the next one, and a model can list as many fallbacks as it needs. The Routing panel's rows show that order, and dragging a row writes it.

| Affinity | Description |
|----------|-------------|
| `off` | **(default)** Each request is chosen independently. |
| `session` | One client keeps one provider (weighted rendezvous on the client's key), preserving its prompt cache. Allowed only with `strategy: "weighted"`, because the identity replaces the per-request choice. |
| `turn`, `strict` | Not implemented yet. The load refuses them by name rather than accepting a value that would do nothing. |

| Field | Description |
|-------|-------------|
| `strategy` | One of the values above. |
| `affinity` | `off` or `session`. |
| `sink` | **(default `true`)** Whether a recent 429 orders this model's provider last. The provider's *disable* is process-wide; this only says whether the model cares about the milder sink. |
| `first_token_ms` | The first-token deadline in milliseconds. A streaming request whose provider sends no event within it is closed before anything reaches the client: the request moves to another provider when the model allows failover, otherwise it answers `504` naming the provider and the budget. Measured from the moment the upstream request is sent; each attempt gets its own. Unset means no deadline. |
| `rules` | Per-request rules, evaluated in order; the first match wins (see [Rules](#rules)). |

#### Rules

A rule moves one request within the model's own route:

```jsonc
"routing": {
  "rules": [
    {"when": {"images": true}, "use": "openrouter"},
    {"when": {"tokens_gte": 120000}, "use": "argo"},
    {"when": {"effort_gte": "high"}, "use": "argo"},
    {"when": {"agents": ["codex"]}, "use": "openrouter"},
    {"when": {"time": {"tz": "Asia/Shanghai", "from": "09:00", "to": "18:00"}}, "pause": "argo"}
  ]
}
```

| Condition | Holds when |
|:---|:---|
| `images` | The request carries (or, with `false`, does not carry) an image. |
| `tokens_gte` | The request's estimated input size is at least this many tokens. |
| `effort_gte` | The reasoning effort it asked for is at least this level, on the ladder `minimal < low < medium < high < xhigh < max`. A request that names no effort does not match. |
| `agents` | One of the names appears in the client's `x-rosetta-agent` tags or its `User-Agent`, case-insensitively. The value is a non-empty array. |
| `time` | The current time in `tz` falls in `[from, to)`; an overnight window (`from` later than `to`) wraps past midnight. |

Every condition in one `when` must hold, and an empty `when` always matches.

An action is exactly one of `use` (promote that provider for this request) or `pause` (drop it
for this request). The first matching rule wins; a request no rule matches falls through to the
strategy. A rule may only name a provider the model already lists — it promotes or drops a member,
never introduces one — and naming anyone else fails the load.

Rules run after the anchor is chosen, so they compose with the same-format tiers rather than
replacing them: a rule starts from the provider routing would have picked. A `use` rule whose
provider cannot serve this request is ignored, and the anchor stands.

A `pause` rule is a preference as well, not a veto. It drops the provider for the requests that
match, but when that would leave the route with no candidate at all, the anchor chosen before
the rules stands and still serves the request. This is why `pause p` on a model whose route lists
only `p` changes nothing: pausing never takes a provider offline. To stop a provider from serving,
remove it from the model's route, or switch the provider off.

Conditions read the request's **IR**, never the source body, so one rule means the same thing
whichever dialect the client spoke. Two facts are approximations and worth knowing:

- `tokens_gte` compares against the serialized IR's size divided by four, with image payloads
  excluded. The gateway has no tokenizer; treat the number as an order of magnitude.
- `agents` matches by substring because the agents do not agree on a spelling.

A model with no rules pays nothing for the feature: the IR is only built for rule evaluation when
the model has at least one.

An unknown key fails the config load, and the admin save reports the same message, because both
build the config through the same parser.

The pre-block spelling — a single `strategy` field beside the provider list — is still read:
`weighted_round_robin` means the defaults, and `affinity_round_robin` means `affinity: "session"`.
Naming both `strategy` and `routing` on one model is an error rather than a precedence rule.

Single-provider models ignore the block.

### Same-Format Preference

`server.prefer_same_format` (default `false`) biases provider selection toward the upstream that
already speaks the client's API format, so a multi-format model converts only when it has to.
Selection picks an **anchor** first — the provider routing would choose with the flag off, so the full
route's counters advance exactly as they would there — then realigns to the client's format within
that anchor, in tiers:

1. **Same shim and endpoint** as the anchor (usually the anchor itself). A shim fixes the format,
   so this tier only orders failover between identical endpoints.
2. **Same upstream account**, different format — the anchor's account also exposes the client's
   format, so the request stays on the same account instead of moving to another.
3. **Any provider** in the client's format.
4. Otherwise the anchor, converted through IR.

Account identity is derived, not declared. Two providers share an account when they carry the same
credential — the same `token_command`, or the same key value (a literal key and an env-resolved key
with the same value count as the same key). Only a hash of the credential is compared, and keyless
providers never group. `base_url` is deliberately excluded, so a vendor fronting several formats
from different paths on one key still counts as one account.

The flag changes only *which* upstream serves a request. Conversion still always runs through IR —
including in tier 1. See the [Architecture Guide](../contributing/architecture.md).

### Quota Failover

`failover_on_error` (per model, default `true`) serves a request from another
provider of the same model when the serving provider refuses; set it to `false`
to opt the model out. `failover_on_quota` is the older spelling of the same flag
and is still read, so an existing config keeps working.

```jsonc
"models": {
  "gpt-5": {
    "providers": ["openai-prod", "azure-backup"],
    "failover_on_error": false
  }
}
```

Two kinds of refusal qualify:

- **Allowance.** An upstream `402`, or a `429` (some shims also classify a
  `403`) that the provider's shim classifies as a quota refusal. When the
  gateway can demote the credential it does so first; the failover happens only
  once no credential of that provider can serve the request.
- **Transient failure.** `408`, `500`, `502`, `503`, `504`, `529` and the
  Cloudflare origin errors `520`-`524`. These say the provider could not serve
  right now, not that the key is wrong, so no credential is demoted.

A `400`, `403`, `404`, `413` or `422` answers the client unchanged: another
provider would refuse the same request.

What a refusal removes depends on what it says:

- **An allowance refusal is credential-level.** Every lane of a provider shares
  the key, so the whole provider leaves the route for the rest of the request
  and one other provider is tried.
- **A transient failure is lane-level.** It is about the upstream model that
  answered, so only that lane leaves the route and the provider's **other
  lanes are tried first** — the same account, the same base URL, the cheapest
  retry. Another provider is reached only when no lane of the refusing one is
  left.

The budget is therefore one **sibling** retry followed by one **cross-provider**
retry for a transient failure, which is at most three upstream attempts; an
allowance refusal still spends exactly one. When a request has moved, its
profile records `failover: {from, to, from_lane, to_lane, scope, reason}` — a
two-hop move nests the second hop under the first — and the log row names the
lane that actually served.

It is on by default because a refusal it reacts to is one the client would
otherwise receive as an error, and a model with one provider has no second
attempt to make. Turning it off trades availability for something real: another
lane or provider is another prompt cache and possibly another model build.

A capacity refusal is also a routing signal, and the ladder it feeds belongs to
the lane. One `503`, `529` or `520`-`524` sinks the lane that answered — it moves
behind its siblings but stays a candidate, and a provider with one lane has
nothing to order it behind, so it keeps serving — and three of them on the same
lane inside five minutes take that lane out for a minute, doubling on repeats as
the 429 ladder does. Only a success **on that lane** clears its count: a sibling
that served says the provider can serve, not that the upstream model that
refused has recovered. A `402` or `429` no probe explained is still a credential
fact and counts provider-wide, cleared by any served request. A `500`, `502`,
`504` or `408` fails over for the request but does not, on its own, enter the
ladder. The requests that reach the threshold are still served — by a sibling
lane or the failover, not by the failing lane. When the ladder leaves the
model with no candidate at all — one lane, disabled — the client is told what
happened: `503` with `rate limited until <time>` and the end in `Retry-After`,
not "initializing".

Streaming requests fail over too, but only before the first event: the handler
opens the upstream connection before writing anything, so a refusal at that
point can still be answered from elsewhere. Once bytes have reached the client
the response cannot be replayed, and a mid-stream failure ends the client's
stream with its code.

### Per-Provider Capabilities { #provider-capabilities }

A `providers[]` entry may declare what that provider serves **for this model**, which narrows the route one request at a time:

```jsonc
"models": {
  "gemini-3.5-flash": {
    "providers": [
      {"name": "gemini-text", "capabilities": ["text"]},
      {"name": "gemini-vision", "capabilities": ["text", "vision"]}
    ]
  }
}
```

A request that carries an image needs `vision`, one that declares tools needs `tools`, and one that asks for a reasoning effort needs `reasoning`. An entry whose list lacks a needed capability is not a candidate **for that request**, and stays a candidate for every other one. An entry that declares nothing inherits the provider's own capabilities, so a config without the field behaves exactly as before. When every candidate lacks the capability the route answers `400` and names it — a retry cannot add one. The model drawer has the same field on each provider row; blank means inherit ([admin panel](admin-panel.md)).

The model's own `capabilities` list is a **default for the entry, not an intersection across its lanes**. A lane's list overrides it for that lane and may be narrower or wider. `deepseek-v4.1-flash` can declare all four capabilities at the model level while an `opendesign-go` eco lane lists only `["text", "tools"]`; a vision request then skips that lane and reaches the lane that declares `vision`, instead of the entry losing vision everywhere. A lane with no list inherits the model-level list.

The drawer's probe button tests one lane at a time. It sends the smallest request for the chosen capability through the gateway's own route, pinned to the lane named by the form's provider and upstream fields, and reports `supported`, `unsupported` or `unknown`. Only `supported` ticks the chip; an authentication, quota, timeout or `5xx` failure is `unknown`, because it says nothing about the model. While probing, the entry's current declaration is ignored — otherwise the gateway's own strip passes could remove the image or reasoning field the probe exists to test, and the answer would describe the config rather than the upstream.

### Several Upstream Models of One Provider { #provider-lanes }

A model may list the same provider more than once, each entry naming a different `upstream_model`:

```jsonc
"models": {
  "deepseek-v4.1-flash": {
    "providers": [
      {"name": "opendesign-go", "upstream_model": "deepseek-v4.1-flash", "weight": 3},
      {"name": "opendesign-go", "upstream_model": "deepseek-v4.1-flash-eco", "weight": 1}
    ]
  }
}
```

Each entry is a candidate of its own: the strategy counts it separately, eligibility and capability filtering judge it separately, and the server record names the `upstream_model` that served. Two entries naming the same provider **and** the same `upstream_model` are one candidate written twice, and the config refuses to load. The model editor adds a lane the same way it adds a second provider: name the provider with the new `upstream_model` and confirm the merge, and the entry gains a lane while the ones it already had stay as they were. The drawer lists one row per lane, so each switch, weight, capability set and delete button acts on the lane it sits on, and **+ lane** opens the editor with no provider chosen so the new lane is confirmed before it joins the entry. An entry-level `upstream_model` written next to `providers[]` stays as the fallback for a lane that declares none; the drawer shows it read-only as *Fallback upstream* and deletes it only through its own action. A spent allowance and a `429` remain provider-level: every entry of one provider shares its credentials, so one of them removes all of them at once. A transient upstream failure is lane-level instead — it says that upstream model could not serve, so the other lanes are still tried, and they are tried before another provider (see [Quota Failover](#quota-failover)).

### Typed Routes { #typed-routes }

Embedding, rerank and decision models declared in the unified `models` section go through the same two stages as the chat route — eligibility, then the anchor over the declared weights. A typed model with several providers therefore serves them by weight and skips one the state has removed (spent, blocked, or disabled by a run of 429s):

```jsonc
"models": {
  "jina-embeddings-v3": {
    "type": "embeddings",
    "providers": [{"name": "jina-embed", "weight": 3}, {"name": "voyage-embed"}],
    "failover_on_quota": true
  }
}
```

A provider that does not declare the type's endpoint is not a candidate. When no candidate can serve, the route answers `503` — or `502` after a failed startup — with `Retry-After` when an end is known, rather than `404`. With `failover_on_error` (or the older `failover_on_quota`), an upstream `429`, `402` or a transient `5xx` moves the request to the next provider and counts against the same continuous-429 rule the chat route uses. The legacy `<type>_models` sections name one provider each and stay single-provider.

## Circuit Breaker

An optional, opt-in breaker short-circuits requests to a provider that keeps
failing, instead of sending each request upstream only to fail again. It is
disabled by default.

```jsonc
{
  "server": {
    "circuit_breaker": {
      "enabled": true,
      "error_threshold": 5,      // consecutive failures that trip CLOSED -> OPEN
      "cooldown_seconds": 30,    // time in OPEN before a probe is allowed
      "half_open_max_probes": 1  // concurrent probes allowed in HALF_OPEN
    }
  }
}
```

Each provider may override any field with its own `circuit_breaker` object.
The breaker counts consecutive failures per provider: at `error_threshold` the
circuit opens and requests are rejected locally with `503` and `Retry-After`;
after `cooldown_seconds` a limited number of probes are let through, and a
successful probe closes the circuit while a failed one reopens it. The admin
dashboard reports the state of every enabled breaker. The breaker acts on
failures; the health metrics continue to report them.

## Gateway API Keys

Gateway API keys are managed through the **admin panel** — there is no
config-file setting for API keys.

Generate, rotate, and delete keys at `/admin` → **Keys** tab, or via the
[Admin API](../api/admin.md#api-key-management). All keys are stored in a SQLite
keystore (`keys.db`).

When keys exist, all `/v1/*` endpoints require authentication using the
format native to each API standard:

| API Standard | Credential Format |
|-------------|-------------------|
| OpenAI Chat / Responses | `Authorization: Bearer <key>` |
| Anthropic | `x-api-key: <key>` |
| Google GenAI | `x-goog-api-key: <key>` or `?key=<key>` query param |

!!! note "Admin panel"
    The admin panel (`/admin/*`) does **not** require a gateway API key. You can protect it with the built-in `admin_password` option (see below), or use a reverse proxy (e.g. Caddy with `basicauth`, Nginx with `auth_basic`).

When no keys are configured, behavior depends on `open_on_no_keys` (default: `false` — all `/v1/*` requests are blocked).

## Admin Panel Security

### `admin_password`

Optional. When set, the admin panel (`/admin/*`) requires a password login before granting access. Sessions are tracked server-side in an in-memory session store.

Supports `${ENV_VAR}` substitution:

```jsonc
{
  "server": {
    "admin_password": "${ADMIN_PASSWORD}"
  }
}
```

!!! tip
    If you expose the gateway publicly, setting `admin_password` is strongly recommended to prevent unauthorized access to provider configuration and request logs.

!!! warning "Unresolved placeholders"
    If `admin_password` contains an unresolved `${ENV_VAR}` placeholder (because the environment variable was not set at startup), the gateway **refuses to start** and logs a clear error. This prevents accidentally using the literal string `${ADMIN_PASSWORD}` as the password.

!!! info "Session-based auth vs. internal token"
    Browser authentication uses **session-based cookies** (HttpOnly +
    SameSite=Lax, 30-minute inactivity timeout).  The `X-Admin-Token`
    header is a separate mechanism for programmatic API access — it
    validates against the internal proxy token via HMAC comparison, not
    the admin password.

### `credential_visible`

Boolean, default `true`. When set to `false`, API key values are hidden across the admin UI — the copy and view controls are disabled. This is useful when the gateway is shared among multiple users and you want to prevent API keys from being read directly from the panel.

```jsonc
{
  "server": {
    "credential_visible": false
  }
}
```

!!! note
    This setting controls UI visibility only. The keys are still used by the gateway for upstream requests; they are simply not surfaced in the admin interface.

### `admin_cors_origins`

List of allowed origins for cross-origin requests to the admin API (`/admin/api/*`). By default (empty list), no `Access-Control-Allow-Origin` header is sent — only same-origin requests are permitted.

To allow a specific origin:

```jsonc
{
  "server": {
    "admin_cors_origins": ["https://my-dashboard.example.com"]
  }
}
```

!!! note
    CORS tightening applies to `/admin/api/*` endpoints only. The `/v1/*` proxy endpoints are unaffected.

### `update_check` and `self_update`

The admin panel can report a newer release, and can install it. Both behaviours are separate switches under `server`, and both default to `true`:

| Key | Effect |
|-----|--------|
| `update_check` | The gateway asks the package index for the newest `llm-rosetta` / `llm-rosetta-gateway` release and caches the answer for six hours; the panel shows a bubble while a newer release exists, and `serve` prints one line after its banner naming the upgrade for this installation. Only non-development releases are offered: a stable build sees finals, a release candidate sees later candidates and finals. `false` sends no outbound request at all. |
| `self_update` | **Update now** in the panel runs `pip install --upgrade` in this environment and then replaces the process with the same command line. `false` leaves the bubble (and the changelog) in place and disables the button. |

```jsonc
{
  "server": {
    "update_check": true,
    "self_update": false
  }
}
```

Only a literal `true` enables either switch: a quoted `"true"` in a hand-written file leaves it off, so an outbound check — or a pip run that replaces the running code — cannot be switched on by accident.

!!! warning "Editable installs and containers"
    A gateway installed from a source checkout refuses to update itself: pip would replace the working tree's package with an index release, and the next edit would stop taking effect. Inside a container the installed version survives until the container is recreated; a new image is the durable path.

## Rate Limiting

The gateway supports per-client rate limiting with single or multiple sliding windows. Configure in the `server` section:

```jsonc
{
  "server": {
    "rate_limit": "10/m"        // Single window: 10 requests per minute
  }
}
```

Multi-window rate limiting uses comma-separated window specs:

```jsonc
{
  "server": {
    "rate_limit": "10/m, 100/h"  // 10 per minute AND 100 per hour
  }
}
```

| Window suffix | Meaning |
|--------------|---------|
| `/s` | Per second |
| `/m` | Per minute |
| `/h` | Per hour |

Each client (identified by API key or IP) is tracked independently. When any window is exhausted, the request receives a 429 response with `Retry-After` header.

Rate limit state is visible in the admin panel via `GET /admin/api/rate-limits`.

## Trusted Proxies { #trusted-proxies }

`server.trusted_proxies` lists the reverse proxies in front of the gateway, as CIDRs (a bare address is a single host):

```jsonc
{
  "server": {
    "trusted_proxies": ["10.0.0.0/8", "172.16.0.0/12", "127.0.0.1/32"]
  }
}
```

The client address is resolved once per request, and the per-IP rate limit, the admin login lockout, the request log and the rejected-request log all use it:

- With nothing listed (the default), the client is the TCP peer and every forwarding header is ignored.
- A peer outside the list is the client, whatever headers it sends.
- A peer in the list lets `X-Forwarded-For` speak. The chain is read **from the right**, skipping addresses in the list; the first other address is the client. Entries to the left of it are whatever the original caller wrote and are not used.
- A chain that is empty, entirely trusted, or holds an entry that is not an IP address names no client, and the peer is used.
- `X-Real-IP` is read only for a trusted peer that sent no usable `X-Forwarded-For`, and never overrides the chain.
- `X-Forwarded-Proto: https` (which decides the `Secure` flag of the admin session cookie) counts only from a trusted peer.

The request log also keeps, for audit only, the TCP peer (`peer_ip`) and the raw `X-Forwarded-For` header (`forwarded_for`, cut to 500 characters), whether or not the peer is trusted. Neither is read to decide anything: a forged header cannot change a limit or a login.

An invalid entry stops the start and names the item, for example `server.trusted_proxies[1]`. The list is applied again when the config is reloaded.

!!! warning "Behind a reverse proxy"
    Without a list, every client behind the proxy is the proxy's address: they share one per-IP limit and one admin login counter, so five wrong passwords lock everyone out. List the proxy, using the addresses the gateway actually sees as the TCP peer.

!!! note "Migration"
    `rate_limit.trust_proxy` was removed. The gateway refuses to start while it is in the config; replace it with `server.trusted_proxies`.

## Extension Installs { #extension-installs }

`server.extension_install` (boolean, default `true`) says whether the gateway may install or update an extension:

```jsonc
{
  "server": {
    "extension_install": false
  }
}
```

With `false`, the admin endpoints `POST /admin/api/extensions/<id>/install-cli` and `POST /admin/api/extensions/<id>/update` answer `403` with the reason `install_disabled` and a message that names `server.extension_install`; nothing is downloaded or run. Listing the extensions, the removal plan, removal and the update check keep working, and extensions that are already installed keep loading. A config without the key allows installs, as every earlier release did.

Only a boolean is accepted: any other value (a string such as `"false"` included) stops the start and names the key. The switch is read on every request, so a config reload applies it.

It does not cover the `llm-rosetta ext` command line, which runs on the host as the operator, or the installs a config declares itself with `extensions.sources` and `extensions.install`; those run when the gateway starts or reloads.

## Routing Loop Detection

When multiple gateway instances are chained (e.g. a campus gateway forwarding to a cloud gateway), routing loops can occur. The gateway detects these via a hop-count header:

```jsonc
{
  "server": {
    "max_hops": 4              // Default: 4
  }
}
```

Each gateway increments the `X-Rosetta-Hops` header. When the count exceeds `max_hops`, the request is rejected with a 508 (Loop Detected) response.

## Tool Search { #tool-search }

Clients that speak Open Responses or Anthropic Messages can ask for tool
search: one search tool plus tools marked as deferred, loaded on demand. The
gateway relays the construct to an upstream that supports it natively, and can
run the search itself for an upstream that does not:

```jsonc
{
  "tool_search": {
    "bridge": true,            // Default: false
    "top_k": 10,               // Default: 10
    "min_relative_score": 0.3  // Default: 0.3, between 0 and 1
  }
}
```

With `bridge: false` (the default) nothing changes: a declaration keeps the
drop/report path, and a shim may declare `tools.search_mode: native` to carry
the construct itself. With `bridge: true`, a request that declared tool search
gets one synthetic search tool in place of the deferred ones; the gateway runs
a BM25F search over the request's own tools (plus expanded MCP members and
intrinsic kinds), enables the hits, and answers in the client's dialect. A
shim that declares `native` is never bridged. See
[Tool Search](../guide/tool-search.md).


## Batch { #batch }

Batch capability belongs to the provider, not to the wire family: a vendor
that speaks an OpenAI-shaped chat API is not automatically a batch vendor. A
shim declares it in `provider.yaml` (`batch.dialect`: a native dialect, or
`emulated`); a provider that declares nothing answers `unsupported`. See
[Batch API](../guide/batch.md).

`emulated_batch` bounds and schedules batches the gateway runs itself for a
provider that declares `batch: {dialect: emulated}`:

```jsonc
{
  "emulated_batch": {
    "max_items": 500,
    "max_bytes": 5000000,
    "window_seconds": 86400,
    "attempts": 3,
    "concurrency": 4,
    "workers": 2
  }
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `max_items` | `500` | Most items one emulated batch may carry |
| `max_bytes` | `5000000` | Most request bytes one emulated batch may carry |
| `window_seconds` | `86400` | After this, unfinished items are marked expired |
| `attempts` | `3` | Tries per item before its failure line |
| `concurrency` | `4` | In-flight requests per provider |
| `workers` | `2` | Emulated batches running at once |

Every value must be a positive integer; an unknown key stops the start.
Emulation spends the interactive pool: no batch discount, no separate
rate-limit pool. The defaults are low on purpose — a 50,000-item batch must be
a configuration change, not an accident.

## Conversion prefix cache { #prefix-cache }

The gateway can reuse the converted prefix of a long Anthropic Messages
conversation. With the cache on, a request that declares a session id and
extends that session's history sends only the new tail through the conversion
pipeline, while the prefix already converted for the same session is reused
after a byte-for-byte check. The setting is **off by default**:

```jsonc
{
  "server": {
    "prefix_cache": {
      "enabled": true,        // default: false
      "max_bytes": 67108864,  // default: 64 MiB of estimated message data
      "idle_ttl": 1800        // default: 1800 seconds
    }
  }
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Turn the conversion prefix cache on. `server.prefix_cache` may also be a bare boolean. |
| `max_bytes` | `67108864` | Byte budget of the store (estimated message data); a cursor larger than the budget is not cached. |
| `idle_ttl` | `1800` | Idle seconds before a cursor is evicted. |

Only Messages-source to Chat Completions-target requests can use it, and they
must declare a session id (the gateway does not derive one from content).
Requests with MCP servers, built-in or server tools, a tool-search bridge, URL
image/document blocks, or shim transforms that do not act on one message or
field take the ordinary full conversion and count as refused or skipped. A
cursor is isolated by client key, provider, model and declared session id; a
context or option change, an edited or compacted history, a changed tool
signature, or a config reload drops it. `debug.log_bodies` turns the cache off
so the full IR is still logged. Eviction and any cache failure fall back to the
ordinary conversion.

When enabled, process-lifetime counters appear under `prefix_cache` in
`GET /admin/api/metrics`: `hit`, `miss`, `skip`, `refused`, `error`, `evict`,
`msgs_reused`, `bytes`, `sessions`, `max_bytes` and `idle_ttl_s`. The replay
harness (`benchmarks/conversion_cpu/replay_dumps.py`) classifies misses with
`warm_up`, `seed`, `context_change`, `compaction`, `tool_change`,
`metadata_change`, `history_rewrite` and `other`. Committed evidence for the
proposal is in `benchmarks/conversion_cpu/S3_RESULTS.md`: synthetic workloads
plus derived consecutive turns from recorded bodies, where one aggregate run
reports 362 hits and 34 misses over 396 derived requests. Those are not live
production traffic, the production cache was off during that evidence, and no
live production hit rate has been measured — treat this as an opt-in
experiment to measure on your own traffic.

## Soft Error Detection

Some upstream providers return HTTP 200 with an error body (e.g. rate limit HTML pages, JSON error objects). The gateway can detect these via shim-configured regex patterns and re-wrap them as proper error responses:

```jsonc
// In a provider shim YAML:
soft_error_patterns:
  - pattern: "rate limit exceeded"
    status: 429
  - pattern: "internal server error"
    status: 500
```

When a 200 response body matches a pattern, it is re-wrapped with the configured status code and proper error envelope.

## Fidelity Verification

The gateway verifies conversion fidelity for **same-format routes**
(e.g. OpenAI → OpenAI via different providers) by comparing the
original request/response body against the post-round-trip converted
body.

- **Same-format shadow diffs run always** — no configuration needed.
  When source and target use the same API format, the gateway
  automatically diffs the original vs. converted request and response.
- **Critical-severity diffs** trigger automatic error dumps, visible
  in the admin panel's Error Dumps section.
- Fidelity diff results are stored in the request's profile data
  under the `"fidelity"` key.

Cross-format routes do not run fidelity diffs because the source and
target formats are inherently different.

## Deferred Startup

By default, the gateway defers blocking startup work (provider connectivity checks, model list fetches) to background tasks. The gateway starts accepting requests immediately while these tasks complete in the background. Startup progress is visible in the admin panel.

## Error Dump Retention

Error dumps are capped by `error_dump_cap` in the `server` section:

```jsonc
{
  "server": {
    "error_dump_cap": 500      // Default: 500
  }
}
```

!!! warning "Deprecated key"
    The previous `error_max` key is deprecated and emits a warning at startup. Use `error_dump_cap` instead.

## Debug Options

```jsonc
{
  "debug": {
    "verbose": true,       // Enable DEBUG-level logging
    "log_bodies": true     // Log full request/response bodies
  }
}
```

These can also be set via environment variables: `LLM_ROSETTA_VERBOSE=1`, `LLM_ROSETTA_LOG_BODIES=1`.

## Request Tracing

Every proxy request is assigned an `X-Request-ID` header. If the incoming request already carries this header, its value is preserved; otherwise a new UUID is generated. The header is:

- Forwarded to the upstream provider
- Included in all response headers (including error responses)
- Logged with a `[request_id]` prefix for end-to-end traceability

No configuration is required — request ID propagation is always active.

## Health Check Endpoints

The gateway exposes three health check endpoints:

| Endpoint | HTTP status | Description |
|----------|------------|-------------|
| `/health` | Always 200 | Gateway status: uptime, request counts, errors in the last hour, and per-provider health |
| `/health/live` | Always 200 | Kubernetes liveness probe — confirms the process is running |
| `/health/ready` | 200 / 503 | Kubernetes readiness probe — 503 while startup work is unfinished or any provider is degraded |

`/health/ready` also reports what the gateway's post-startup repairs did, in a
`maintenance` object: `state` is `not_started`, `running`, `done`, or `partial`
with the failed step names.  A repair that failed does not make the probe answer
503 — each one is safe to retry, and withholding traffic over it would turn a
late repair into an outage.  See [the admin API
reference](../api/admin.md#maintenance).

Example `/health` response:

```json
{
  "status": "ok",
  "uptime": 3600.5,
  "requests_total": 1234,
  "errors_last_hour": 2,
  "providers": {
    "openai-prod":    { "status": "ok" },
    "anthropic-prod": { "status": "ok" }
  }
}
```

The `status` field is `"ok"` when all providers are healthy, or `"degraded"` when one or more providers are experiencing errors.

## Embedding Providers

The gateway can proxy `/v1/embeddings` requests with cross-format IR conversion (OpenAI ↔ Cohere ↔ Jina ↔ Voyage ↔ Google GenAI). A unified provider entry can declare the endpoint with `embeddings_format` or `embeddings_shim` (see [Non-LLM Endpoints](#non-llm-endpoints)); the legacy section below remains supported. Configure embedding providers and models separately from chat providers:

```jsonc
{
  "embeddings_providers": {
    "jina-embed": { "type": "jina", "api_key": "${JINA_API_KEY}", "base_url": "https://api.jina.ai" },
    "voyage-embed": { "type": "voyage", "api_key": "${VOYAGE_API_KEY}", "base_url": "https://api.voyageai.com" }
  },
  "embeddings_models": {
    "jina-embeddings-v3": "jina-embed",
    "voyage-3-large": "voyage-embed"
  },
  "default_embeddings_format": "openai"  // Source format when auto-detect fails
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `embeddings_providers` | `dict` | `{}` | Provider configs for embedding upstreams (same format as `providers`) |
| `embeddings_models` | `dict` | `{}` | Model → provider mapping for embedding requests |
| `default_embeddings_format` | `str` | `"openai"` | Source format fallback. Options: `openai`, `cohere`, `jina`, `voyage`, `google_generate`, `minimax` |

Embedding traffic is routed **only** through embedding endpoints. A model that
has no embedding route — either listed in `embeddings_models` or tagged
`"type": "embeddings"` on a unified provider — returns `404`; the gateway does
not forward it to a chat provider. A Google endpoint takes the model in the URL
(`/v1beta/models/{model}:embedContent`) and switches to
`:batchEmbedContents` when the converted request carries multiple inputs.

## Rerank Providers

The gateway can proxy `/v1/rerank` and `/v2/rerank` requests with cross-format IR conversion (Jina ↔ Cohere ↔ Voyage). Unified entries use `rerank_format` or `rerank_shim` (see [Non-LLM Endpoints](#non-llm-endpoints)); the legacy section below remains supported:

```jsonc
{
  "rerank_providers": {
    "jina-rerank": { "type": "jina", "api_key": "${JINA_API_KEY}", "base_url": "https://api.jina.ai" },
    "cohere-rerank": { "type": "cohere", "api_key": "${COHERE_API_KEY}", "base_url": "https://api.cohere.com" }
  },
  "rerank_models": {
    "jina-reranker-v2-base-multilingual": "jina-rerank",
    "rerank-v3.5": "cohere-rerank"
  },
  "default_rerank_format": "jina"  // Source format when auto-detect fails
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `rerank_providers` | `dict` | `{}` | Provider configs for rerank upstreams |
| `rerank_models` | `dict` | `{}` | Model → provider mapping for rerank requests |
| `default_rerank_format` | `str` | `"jina"` | Source format fallback. Options: `jina`, `cohere`, `voyage` |

The `/v2/rerank` endpoint auto-detects Cohere source format from the URL path.

## Decision Providers

The gateway can proxy `/v1/decision` and `/v1/systemone` requests for probabilistic structured decision models. Unified entries use `decisions_format` or `decisions_shim` (see [Non-LLM Endpoints](#non-llm-endpoints)); the legacy section below remains supported:

```jsonc
{
  "decisions_providers": {
    "jev-prod": { "type": "typesafe", "api_key": "${JEV_API_KEY}", "base_url": "https://api.typesafe.ai" }
  },
  "decisions_models": {
    "jev-1": "jev-prod"
  },
  "default_decisions_format": "systemone"
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `decisions_providers` | `dict` | `{}` | Provider configs for decision upstreams |
| `decisions_models` | `dict` | `{}` | Model → provider mapping for decision requests |
| `default_decisions_format` | `str` | `"systemone"` | Source format fallback |

A legacy entry's `format` or `type` may name a decision format (`systemone`, `openai_decisions`) or a registered decision shim, which supplies its format and connection defaults (e.g. `"type": "typesafe"` → `systemone`). `decisions_path` defaults to the format's upstream path (`openai_decisions` → `/v1/decisions`, otherwise `/v1/systemone`).

## Full Example

```jsonc
{
  "providers": {
    "openai-prod":    { "type": "chat_completions",      "api_key": "${OPENAI_API_KEY}",    "base_url": "https://api.openai.com/v1" },
    "openai-resp":    { "type": "open_responses",  "api_key": "${OPENAI_API_KEY}",    "base_url": "https://api.openai.com/v1" },
    "anthropic-prod": { "type": "messages",         "api_key": "${ANTHROPIC_API_KEY}",  "base_url": "https://api.anthropic.com" },
    "google-prod":    { "type": "google_generate",            "api_key": "${GOOGLE_API_KEY}",     "base_url": "https://generativelanguage.googleapis.com" },
    // Shim-based providers — base_url and transforms resolved automatically
    "deepseek":       { "shim": "deepseek--chat_completions",          "api_key": "${DEEPSEEK_API_KEY}" },
    "volcengine":     { "shim": "volcengine--chat_completions",         "api_key": "${VOLCENGINE_API_KEY}", "base_url": "https://ark.cn-beijing.volces.com/api/v3" }
  },
  "models": {
    "gpt-4o":                     { "provider": "openai-prod",    "capabilities": ["text", "vision", "tools"] },
    "claude-sonnet-4-20250514":   { "provider": "anthropic-prod", "capabilities": ["text", "vision", "tools"] },
    "gemini-2.0-flash":           { "provider": "google-prod",    "capabilities": ["text", "tools"] },
    "deepseek-r1":                { "provider": "deepseek",       "capabilities": ["text", "tools"] }
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8765,
    "api_key": "${GATEWAY_API_KEY}",
    "admin_password": "${ADMIN_PASSWORD}",
    "credential_visible": false,
    "admin_cors_origins": []
  }
}
```
