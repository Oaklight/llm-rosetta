---
title: "LLM providers"
---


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
[Manage providers](admin-panel-providers-manage/#provider-groups).

### External Shim Sources

Shims need not live inside the package. The top-level `extensions` section reads
**extension indexes** and installs vendors from them, so a shim set can be
maintained in its own repository and consumed without rebuilding the gateway
image. A source is an index (`index.json`) published by an extension
repository; an install is an [extension](../guide/extensions/) wheel placed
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
    [Retired keys](../guide/shims/#retired-keys). A `remotes` entry (an
    explicit archive URL) and a `paths` directory have no rewrite: publish an
    extension index and list it in `extensions.sources`, or turn the directory into
    an [extension folder](../contributing/adding-an-extension/) and install it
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
[Manifest sources](../guide/shims/#manifest-sources).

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
--write` rewrites them; see [Migrating to 0.14](../guide/migrating-to-0.14/#llm-rosetta-migrate).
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
    If both `shim` and `type` are omitted, the provider name itself is used as the type. A retired spelling in `shim` / `type` (e.g. `openai_chat`, `openai_responses`, `anthropic`, `google`, …) is rejected at startup with an error that names the file, the key and the replacement, and the gateway exits 1; it is no longer rewritten. Run `llm-rosetta gateway migrate --config <path> --write` to rewrite the config, see [Migrating to 0.14](../guide/migrating-to-0.14/#retired-names).

### Enabling / Disabling Providers

Each provider supports an `enabled` field (default `true`). Disabled providers and their associated models are silently excluded from routing:

```jsonc
"my-openai": { "type": "chat_completions", "api_key": "sk-...", "base_url": "https://api.openai.com/v1", "enabled": false }
```

This is useful for temporarily taking a provider offline without deleting its configuration. The [admin panel](admin-panel/) provides toggle switches for this.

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
[Provider Shims](../guide/shims/) for the module contract.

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
