---
title: Provider Shims
---

# Provider Shims

LLM-Rosetta uses only four **converters** — one per API standard (OpenAI Chat, OpenAI Responses, Anthropic, Google). But the LLM ecosystem has many more *providers* (DeepSeek, xAI, Qwen, Moonshot, …) that follow one of those standards with minor variations.

The **shim layer** bridges this gap. A shim is a lightweight identity card that declares which converter a provider uses, along with connection defaults and optional **transforms** that adapt request/response fields to match the provider's dialect.

## Architecture

```text
ProviderShim ("deepseek--chat_completions")
├── name: "deepseek--chat_completions"
├── model_type: "llm"                     → the capability category
├── format: "chat_completions"            → selects the converter
├── connection.base_url: "https://api.deepseek.com"
├── connection.api_key_env: "DEEPSEEK_API_KEY"
├── logo: "https://cdn.jsdelivr.net/..."
├── post_ir_transforms: (strip_fields("n", "logit_bias", "seed"),)
└── pre_ir_transforms: ()
```

- **ProviderShim** — provider identity: name, model type, wire format, default URL, default API key env var, logo URL, and optional transforms.
- **Transforms** — pure `dict → dict` functions applied around converters. `post_ir_transforms` adapt outgoing requests to the provider's dialect; `pre_ir_transforms` normalize incoming responses.

!!! note "The 0.13 spellings are removed"
    `ProviderShim(...)` raises a `TypeError` that names the replacement for `base`, `to_transforms`, `from_transforms` and the flat connection and tool keywords (`default_base_url`, `default_api_key_env`, `models_path`, `default_path`, `model_id_field`, `supports_custom_tools`, `max_tool_description_length`, `tool_search_mode`, `multimodal_tool_result`). A `provider.yaml` that declares `base:` or a flat connection or tool key, and a `transforms.py` that exports `to_transforms` or `from_transforms`, is refused at load with the same kind of message. See [Migrating to 0.14](migrating-to-0.14.md#removed-shim-declarations).

### Declarative Provider Directory

Built-in shims are defined as a directory structure under `shims/builtin/`.
One shape covers every vendor; the three rules below are what the loader
accepts.

```text
<vendor>/
├── provider.yaml            # vendor manifest, never a leaf
├── auth.py                  # optional: the vendor's credential exchange
├── quota.py                 # optional: probes shared by every type
└── [<lane>/]                # optional: named instances of one vendor
    └── <type>/              # llm | embeddings | rerank | decisions
        └── [<format>/]      # only when the type holds more than one lane
            └── provider.yaml
```

1. **A lane level exists only for a vendor with several named instances** —
   ALCF's clusters (`alcf/metis/`, `alcf/minerva/`). The loader recurses into a
   directory that is neither a type directory nor a leaf, up to three levels,
   and still skips names that begin with `_` or `.`.
2. **`<type>/` is always present**, named the way the endpoint is spelled:
   `llm/`, `embeddings/`, `rerank/`, `decisions/`. The loader compares the
   directory with the shim's `model_type:` and refuses a shim filed under the
   wrong type. The category uses the directory's spelling (`embeddings`);
   the retired `embedding` spelling is refused in `model_type:` and as the
   per-type section name, with the replacement named in the error.
3. **`<format>/` appears only when that type holds more than one lane.** A chat
   vendor normally serves several dialects, so it keeps the format level; a
   vendor with one lane of a type puts `provider.yaml` directly in the type
   directory — `anthropic/llm/provider.yaml`. Add the second lane and the first
   moves down into its own format directory, which is what `llm-rosetta ext migrate` does.

The built-in tree, in that shape:

```text
packages/llm-rosetta/src/llm_rosetta/shims/builtin/
├── __init__.py
├── anthropic/
│   └── llm/provider.yaml        # one lane: the type directory holds the leaf
├── deepseek/
│   ├── provider.yaml            # vendor manifest: the shared credential
│   ├── quota.py                 # vendor-level probe, every type shares it
│   └── llm/
│       ├── chat_completions/    # provider.yaml + transforms.py
│       └── open_responses/      # provider.yaml + transforms.py
├── openai/
│   ├── provider.yaml            # vendor manifest: the shared credential
│   ├── llm/
│   │   ├── chat_completions/    # provider.yaml + transforms.py
│   │   └── open_responses/      # provider.yaml + transforms.py
│   ├── embeddings/provider.yaml
│   └── decisions/provider.yaml
└── ...
```

**The file rule.** The gateway reads four names and nothing else:
`provider.yaml`, `auth.py`, `quota.py` and `transforms.py` inside a shim
directory. Everything else in the tree is
private to the package and is never imported — an `__init__.py` a package keeps
for its own imports is fine and stays unread. `auth.py` and `quota.py` execute
as flat modules, so they must be self-contained; `transforms.py` may use
relative imports.

**Check a tree, then move it.** For an extension, `llm-rosetta ext check <folder>` reports a tree the loader would misread (a leaf that is not at a canonical path, a vendor directory used as a leaf, a type directory that mixes the leaf and format levels, a file outside the allow-list) and exits non-zero. `llm-rosetta ext migrate <folder>` prints the moves that would put the tree right and applies them with `--write`; it moves directories but not relative imports, which the extension's own tests will catch. `llm-rosetta ext new` scaffolds from the same template, and `scripts/dev/new_shim.py` scaffolds a built-in shim. The full contract, with the placeholder list, is in `llm_rosetta/authoring/_shim_template/README_en.md`; see [Adding an Extension](../contributing/adding-an-extension.md).

Each leaf directory contains:

- **`provider.yaml`** (required) — declares `name`, `model_type`, `format`, connection settings (`connection.base_url`, `connection.api_key_env`, `connection.auth_header`, `connection.keyless`, `connection.models_path`, `connection.default_path`, `connection.token_command`, and — for a lane whose upstream is not HTTP — `connection.transport` with `connection.acp_argv` and optional `connection.acp_env`), plus optional `logo`, `display_name`, `hint_msg`, and `free_source`.  `connection.acp_env` maps environment names to strings and is layered over the gateway's own environment when the agent starts; a provider entry's own `acp_env` is merged on top, so the operator's value wins.  The loader validates the `(model_type, format)` pair against the converter registry; both keys are required, and `base:` is refused.  A non-chat shim declares `connection.default_path` for the endpoint it serves (e.g. `/v1/embeddings`), and a provider can name it through `embeddings_shim` / `rerank_shim` / `decisions_shim` instead of a bare format.
- **`transforms.py`** (optional) — exports `post_ir_transforms` and/or `pre_ir_transforms` tuples (a module that exports the old names `to_transforms` / `from_transforms` is refused)

#### The vendor manifest (optional)

A `provider.yaml` at the vendor root — one
that declares no `name` and no `format` — is a *manifest*, not a shim: it holds
the `connection:` defaults every leaf below it inherits. Authentication is a
fact about the provider, not about each dialect it speaks, so that is where a
credential goes: one `api_key_env` for every OpenAI lane, one Globus
`token_command` for the three ALCF clusters, one `token_command_env` for the
four AskSage dialects.

```yaml
# alcf/provider.yaml
logo: https://cdn.jsdelivr.net/gh/Oaklight/llm-rosetta-shim-alcf@main/assets/alcf.svg
group: alcf            # one top-level group for three clusters
group_label: ALCF
connection:
  api_key_env: ALCF_API_KEY
  token_command: [python3, token.py]   # resolved against this file's directory
  token_refresh_interval: 3600
```

The merge is uniform: the manifest supplies the defaults, the leaf wins per
field, and `headers` merges per key. A vendor whose lanes genuinely differ keeps
the difference where it belongs — ALCF declares `base_url` per cluster, AskSage
keeps `auth_header: x-access-tokens` on its `google_generate` leaf only.

Besides `connection:`, a manifest may declare the three fields that describe the
*vendor* rather than one lane — `logo`, `group` and `group_label` — on the same
terms. They are worth hoisting because each is identical across a vendor's
leaves by construction: without `group`, the admin derives one from every shim
name, so ALCF's `alcf_metis` / `alcf_minerva` / `alcf_sophia` would render as
three top-level groups instead of one. A leaf may still state its own; anything
else (`name`, `format`, `tools`, …) is refused at load time, because it is a
shim's fact rather than the vendor's.

The manifest is optional and may declare any subset. Without one, a vendor keeps
declaring everything per leaf exactly as before, so an existing shim needs no
change. A leaf may also override a credential field for one lane; the built-in
tree keeps credentials in the manifest only, and a test enforces that so the
copies cannot come back.

A relative `token_command` argument resolves against the directory that
declared it — the vendor directory for a manifest command, the leaf directory
for an override — so `token.py` sits beside whichever file names it.

`auth.py` follows the same rule: beside the vendor manifest it is the vendor's
exchange, attached to every leaf; beside a leaf it belongs to that leaf. A
vendor declares one exchange, and one leaf declaring another is a load error.

**Scaffolding.** `scripts/dev/new_shim.py` (in a checkout) writes the files for a new built-in shim — the leaf, and the vendor manifest when the vendor has none — and then loads the result through the real loader, so a shape no gateway could use fails there instead of at startup. With no flags on a terminal it asks for each field; **interactive is the default**, and `--no-input` plus flags does the same in a script. Everything is written in the contract shape: `--lane` puts a named instance between the vendor and its type directory, `--auth` and `--quota` write the vendor-level stubs, and `--transform` adds a `transforms.py` stub. The wire format is picked from what the converter registry lists for the model type, and a pasted base URL is normalised and then asked whether it answers; a negative answer is a warning, not a refusal. An existing tree is read first, so the type's first lane lands in `<type>/` and a vendor that already holds one gets `<type>/<format>/`. A lane that would never load (below a directory that is itself a shim, under a name another file already declares, or under a vendor name the loader skips) is refused before anything is written. The prompts, the probe and the icon lookup live in the script and not in the wheel; the generator they share with `llm-rosetta ext new` is in `llm_rosetta/authoring/`. For an extension, use `llm-rosetta ext new` ([Adding an Extension](../contributing/adding-an-extension.md)).

**Per-type parameter defaults.** A non-chat shim may declare the request fields its vendor differs on, in a section named after its own model type:

```yaml
# cohere/embeddings/provider.yaml
embeddings:
  task_type: retrieval_document
```

The keys are IR field names, so the converter writes them in the vendor's dialect; a declared value is a *default* — it fills a field the client omitted and never overrides one the client sent. The whitelist is the set of fields measured against the live endpoints: embedding `task_type`, `dimensions`, `encoding_format`, `truncation`; rerank `top_n`, `return_documents`, `max_tokens_per_doc`, `truncation`; decision none. A key outside the list, or a section for another model type, is refused at load time. `cohere--embedding` ships `task_type: retrieval_document` because Cohere rejects a `/v2/embed` request without `input_type`.

`connection.keyless` marks an upstream that accepts requests with no credential: the
provider sends no auth header while no `api_key` is configured, and falls back to the
base type's auth when one is supplied. `free_source: true` marks a shim whose gateway
serves a free model pool — the admin UI groups its keyless entry under a "Free
Resource" section and titles it `<display_name> (Free)`.

**A note in the provider form.** `hint_msg` is a line the admin panel shows under the
Base URL field when the shim is selected — the place to explain a configuration step
the connection defaults cannot express. Declare one string per language; a bare string
is stored as `en`:

```yaml
hint_msg:
  en: "Defaults to the Go lane. For the Zen lane set Base URL to https://opencode.ai/zen/v1."
  zh: "默认走 Go lane。Zen lane 请把 Base URL 改为 https://opencode.ai/zen/v1。"
```

The panel picks the current interface language, falls back to `en`, then to the first
declared language. The note is plain text (inserted as text, never HTML) and renders on
one line: a short note reads inline, a longer one truncates with an ellipsis and the full
text appears on hover. Nothing in the proxy path reads it.

**Credential exchange.** Some upstreams do not accept an account API key on their
inference endpoints — AskSage takes a short-lived access token minted from the
account key, ALCF a Globus bearer token that expires and has to be refreshed. The
exchange is a fact about the vendor, so the vendor manifest can declare it once
instead of leaving every operator — and every leaf — to write it:

```yaml
# <vendor>/provider.yaml — inherited by every leaf below it
connection:
  api_key_env: VENDOR_API_KEY
  token_command: [python3, token.py]
  token_refresh_interval: 7200
```

The gateway runs the command at startup, again every `token_refresh_interval`
seconds (`3600` when the shim and the provider both stay silent, minimum `60`),
and immediately after an upstream `401`; its stdout becomes the credential sent
upstream. A relative argument that names a file in the declaring directory is
resolved to its absolute path, so the vendor ships the script beside the
`provider.yaml` that names it — `python3` and any flag stay as written. A
provider that names its own `token_command` still wins, and while a command owns
the credential the shim's `api_key_env` is not used as a static key.

**An exchange that consumes the operator's key** declares the variable to hand
it over in:

```yaml
# <vendor>/provider.yaml
connection:
  api_key_env: VENDOR_API_KEY
  token_command: [python3, token.py]
  token_command_env: VENDOR_ACCOUNT_KEY
```

With `token_command_env` set, the key the operator configured (or `api_key_env`
supplied) is passed to the command under that name — never in argv, where the
process table would expose it — and the command's stdout, not the key, is what
goes upstream. It also lifts the `api_key`/`token_command` mutual exclusion for
this shim: the key is an *input*, not a second credential. Without it the
command runs with the gateway's environment and must find its own credentials,
which is the ALCF case (`~/.globus`).

**An exchange that needs code.** `token_command` describes an exchange that fits
in an argv. Sign in with ChatGPT does not: it has an interactive first run, a
refresh token that rotates on every use, and a credential record rather than one
string. A vendor in that position ships `auth.py` beside its `provider.yaml` —
the same trust level and loading path as `transforms.py` and `quota.py` — and
exports `EXCHANGE`:

```python
# auth.py
from llm_rosetta.contracts.auth import BaseAuthExchange


class Exchange(BaseAuthExchange):
    kind = "oauth"

    def needs_interactive_setup(self, ctx):
        return not (ctx.state_dir and os.path.exists(_record_path(ctx)))

    async def credential(self, ctx):
        return await _refresh_or_load(ctx)  # raise InteractiveSetupRequired

    def account_id(self, ctx):
        return _subject(ctx)  # opaque; the gateway hashes it


EXCHANGE = Exchange()
```

| Member | Called | Must |
|--------|--------|------|
| `credential(ctx)` | startup seed, scheduled refresh, once after an upstream `401` | return the string to send upstream; `await` network I/O |
| `needs_interactive_setup(ctx)` | config build, before any request | read local state only |
| `account_id(ctx)` | config build | return an opaque account identity, or `None` |
| `kind` | reporting | be a short label such as `"oauth"` |
| `consumes_key` | config build | say whether `ctx.input_key` is an input |
| `login(ctx)` | the CLI, on a machine with a browser | run the interactive sign-in and return the record; blocking, never called by the gateway |
| `install(ctx, record)` | `PUT …/credential` | validate what it is handed and store it; return a summary, never a token |
| `describe(ctx)` | `GET …/credential` | return the token-free summary, or `None` |
| `revoke(ctx)` | `DELETE …/credential` | remove the record, revoking upstream when the vendor allows it |

`login`, `install`, `describe` and `revoke` are optional. Each exists on
`BaseAuthExchange` and raises, so "has the attribute" is never the question: an
exchange says what it implements through `can_install()`, `can_login()` and
`can_revoke()` (all default to `False`), and the gateway refuses that operation
rather than calling a stub: a provider that cannot install answers `501` to the
`PUT`, and one that cannot sign out answers `501` to the `DELETE` rather than a
`200` that changed nothing. `describe()` is the exception — it returns `None`
rather than raising, and `None` is exactly what "nothing to say" means.

`ctx` carries the provider's config key (`ctx.provider`), the credential record's
directory (`ctx.state_dir` — `server.data_dir` resolved against the config file,
then `/shim-auth/<provider>`; `None` only when a programmatic caller supplies no
data directory), and
the operator's key (`ctx.input_key`) when `consumes_key` is set. Two providers of
one shim are two accounts, so an exchange that picks its own default for
`state_dir` must namespace it by `ctx.provider`; that directory is the only thing
keeping their records apart. There is one
`credential()` rather than a separate seed and refresh because the gateway never
distinguishes the two: a credential is usable now or it is not.

The gateway drives the same machinery for both forms — startup seeding under
`/health/ready`, the background refresher, and the reactive `401` retry — so an
exchange needs no scheduling of its own. When `credential()` raises
`InteractiveSetupRequired`, the provider is reported as needing a sign-in
instead of failing upstream on every request, and it is not retried on the seed
pass.

The shipped reference implementation is the OpenAI plan route's
`openai_chatgpt/auth.py` (issue
[#1057](https://github.com/Oaklight/llm-rosetta/issues/1057)): dynamic client
registration, PKCE, a loopback callback, ID-token verification against the
discovery JWKS, a `0600` credential record written atomically under an exclusive
lock, rotating refresh tokens, and a host id that survives re-signing in. It is
standard library only — RS256 is verified with `hashlib` and integer `pow`, and
HTTP is `urllib` on a worker thread — which is the shape a shim module has to
keep to, since the shim layer loads before the gateway and core has no
dependencies.

A record can also be installed after the fact: `llm-rosetta-gateway credential
<name>` runs `login()` on a machine that has a browser, and `PUT
/admin/api/config/providers/<name>/credential` hands the exchange the record it
printed — which is how a remote gateway gets one without binding its own
loopback.  The command never contacts the gateway; the record is the whole
handover. The exchange validates it — the OpenAI
module verifies the ID token and takes the subject from the verified claims —
and stores it where its own `credential()` will look. Paste the record promptly:
verification happens on arrival, so a record left lying around overnight is
refused and the sign-in has to be repeated.

A vendor declares one form or the other: `auth.py` and `connection.token_command`
together is a load error. A provider's own `token_command` still wins, and an
`api_key` beside an exchange that does not declare `consumes_key` is rejected —
the two are alternative sources for one credential.

#### Declaring the credential's inputs

An exchange that needs more than the key — AskSage needs the account email the
key was issued to — declares those inputs as data, in the same vendor manifest:

```yaml
# <vendor>/provider.yaml
fields:
  - key: email
    label: Account email
    placeholder: you@example.gov
    help: The address the AskSage account key was issued to.
```

Each entry becomes one input beside the key in the provider drawer's Auth pane,
and one **Save** writes the key and the values into the provider entry under
`auth_fields`, which is where the exchange reads them. A leaf may add a key or
reword an entry; the merge is attribute by attribute, so a leaf that changes
only `label` keeps the vendor's `help` and `required`.

| Key | Required | Meaning |
|-----|----------|---------|
| `key` | yes | The entry key the value is stored under. Letters, digits, `_`, `.`, `-`, at most 64 characters — it is also the input's element id. |
| `label` | yes | What the operator sees. |
| `placeholder` | no | An example, never a secret. |
| `help` | no | One sentence under the input. |
| `required` | no | `true` refuses a save that leaves the input empty — while the shim's own sign-in is the credential source, because a static key or a command reads none of these values. |

The declaration is validated at load, before an operator ever sees it: a block
that is not a list of mappings, an entry without a usable `key` or `label`, a key
declared twice, a key or description longer than 200 characters, more than eight
entries, or a key the schema does not define (`secret`, `type`, …) is a load error
naming the file. None of these values is a secret: they are stored verbatim in the
provider entry and printed back in the panel, so the credential itself still
belongs in `api_key`, `token_command`, or the exchange's own record.

A shim that ships an exchange may also declare the same inputs in code, from
`AuthExchange.fields()`; the YAML wins per key, and an entry declared only in
code is appended after the YAML ones. The shipped reference is the AskSage
shim: four lanes, one `email` in its vendor manifest, no form code in `auth.py`.

**How the admin panel groups shims.** The provider-type picker has two levels: a
top level (the *group*) and one row per shim under it. Both strings can be
declared, because they are not always derivable from the name:

| Field | Meaning | Default |
|-------|---------|---------|
| `display_name` | This shim's own label, shown in the second column — for a shim that also declares `group` or `group_label` | the name segment after `--` |
| `group` | The top-level key this shim is filed under | the name segment before `--` |
| `group_label` | Title of that top level | the group key |

The defaults are the old behaviour — the shim name split on its first `--` — so a
shim that declares none of these renders exactly as it always has, and neither
third-party nor external shims need to change. Declaring `group` is what lets one
vendor own several clusters × several formats: ALCF's three clusters each declare
`group: alcf` and `display_name: metis` / `minerva` / `sophia`, and the picker shows
one `alcf` top level whose rows read `metis · chat_completions`.

A row that shows `label · base` is the picker saying the shim's label is not its
base format — an affordance any shim can use, not a special case for one family.

`display_name` did not always mean this. Before `group` existed it named the
shim's **top level** — the vendor — and a shim written against that older schema
still says so. Which reading applies is decided by whether the shim declares a
grouping field: declaring neither `group` nor `group_label` keeps the older
meaning, so such a shim renders exactly as it did before (`display_name` titles
the group, and the row label still comes from the name). Declaring either makes
`display_name` this shim's own row label. Without that split, an older shim's
vendor name would be printed twice — once as the group title and again on its
only row. The related consequence: the group title is also the brand shown on
free-source buttons (`<Brand> (Free)`), so a grouped vendor that wants more than
its capitalized group key there declares `group_label`.

Example `provider.yaml`:

```yaml
name: deepseek
model_type: llm
format: chat_completions
logo: https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@latest/icons/deepseek.svg

connection:
  base_url: https://api.deepseek.com
  api_key_env: DEEPSEEK_API_KEY
```

Example `transforms.py`:

```python
from llm_rosetta.contracts.transform import strip_fields

# DeepSeek does not support n, logit_bias, or seed
post_ir_transforms = (strip_fields("n", "logit_bias", "seed"),)
pre_ir_transforms = ()
```

At import time, `shims/__init__.py` scans all provider directories and registers them automatically, then loads the installed [extensions](extensions.md) that provide shims.

### What a shim may import {#what-a-shim-may-import}

A shim's sidecars (`transforms.py`, `auth.py`, `quota.py` and any helper module beside them) and the code of an extension that provides shims import `llm_rosetta` only through `llm_rosetta.contracts` and its submodules:

| Need | Import from |
| --- | --- |
| `ProviderShim`, `ConnectionConfig`, `load_providers_from_dir` | `llm_rosetta.contracts.shim` |
| Transform primitives and the hook types | `llm_rosetta.contracts.transform` |
| The credential exchange of `auth.py` | `llm_rosetta.contracts.auth` |
| The allowance probe of `quota.py` | `llm_rosetta.contracts.quota` |
| The sidecar hook names (`PRE_IR_TRANSFORMS`, `QUOTA_PROBES`, …) | `llm_rosetta.contracts` |

Not `llm_rosetta.api`, and no internal module. The loader runs extensions and sidecars while `import llm_rosetta` is still in progress. `llm_rosetta.api` needs the finished package, so it cannot load at that point; the contract modules can. The contracts are also the stable part: within a minor release they only gain names, and an internal module may move in any release. A vendor directory does not import another vendor's directory either, so that each one can move out of core on its own.

For the built-in shims, `tests/test_shim_sidecar_boundary.py` enforces the rule over every `.py` file under `shims/builtin/<vendor>/`, over the scaffold templates and over what the scaffolder writes. See [The core surface](../api/index.md#the-core-surface) for the tiers.

## Shim Lifecycle

```mermaid
flowchart LR
    subgraph Registration["Registration (startup)"]
        direction TB
        A["load_providers()"] --> B["load_providers_from_dir()
        scan built-in YAML dirs"]
        A --> C["load_extensions()
        installed extensions"]
        B --> D["register_shim()
        _SHIM_REGISTRY[name] = shim"]
        C --> D
    end

    subgraph Usage["Usage (per request)"]
        direction TB
        E["get_shim(name)"] --> F["_SHIM_REGISTRY.get(name)"]
        F --> G["inject reasoning_cap
        into ConversionContext"]
        F --> H["apply post_ir_transforms
        / pre_ir_transforms"]
    end

    Registration --> Usage
```

- **Registration** happens once at import time. `load_providers()` scans the built-in `shims/builtin/` tree, then loads the installed [extensions](extensions.md) that provide shims.
- **Usage** happens per request. `get_shim(name)` looks up the registry; the gateway injects reasoning config and applies transforms around the converter.

## Extension Shims { #plugin-shims }

Shims that do not ship in core are provided by [extensions](extensions.md). An extension is a folder with a `plugin.yaml` manifest whose `provides.shims` lists the shim names, and whose shim tree (`provider.yaml` files and the `auth.py`, `quota.py` and `transforms.py` sidecars) follows the same contract as the built-in tree. It is imported as `llm_rosetta_ext.<id>` and registered through the same vendor-tree reader the built-in shims use.

```bash
llm-rosetta ext new acme --format chat_completions   # scaffold
llm-rosetta ext check packages/acme                  # check the tree
llm-rosetta ext install ./acme-0.1.0-py3-none-any.whl
```

The 0.13 mechanisms are gone: the `llm_rosetta.shim_providers` entry-point group (a distribution that still declares one is reported by `ext doctor` and not run), the `register_shims` callable, the gateway's `shims.paths` directories and the `shims.yaml` file. Turn a shim directory into an extension folder instead; see [Migrating to 0.14](migrating-to-0.14.md#retired-extension-paths).

!!! note
    A shim name that core already registers wins: an extension that declares it is not loaded, and its status names the owner that holds the name.

An unknown `<source>:` qualifier in `extensions.install` is skipped with a warning unless `shims.strict` is `true`, which refuses it, so a config written by a newer build still starts on an older one. A malformed section is refused when the config loads rather than at startup. The retired keys (`presets`, `include`, `exclude`, `remotes`, `paths`) are refused as well; see [Retired keys](#retired-keys). See [Gateway: External Shim Sources](../gateway/configuration.md#external-shim-sources) for the full field list, caching behaviour, precedence and the security note.

### Manifest sources { #manifest-sources }

Since 0.14.0 the standalone packages are published as [extensions](extensions.md) from two curated extension repositories. Each publishes its wheels as release assets and an `index.json` beside them:
[llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne)
(`alcf`, `argo`, `asksage`) and
[llm-rosetta-ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib)
(the free endpoints, `opendesign` and more). The index has one entry per released extension version: the wheel's `url` and `sha256`, the core it needs (`surface`, `ir`, `requires_python`), and the listing fields (`name`, `maturity`, `tags`, `shims`, `logo`). The format is described in [Extensions](extensions.md#the-extension-index). The gateway calls an index a *manifest source*; the name survives in the config and the admin panel.

```jsonc
"extensions": {
  "sources": ["contrib", "argonne"],               // catalogue ids or index URLs
  "install": ["opendesign", "tag:tier:free", "argonne:*"]
}
```

`install` entries:

| Entry | Selects |
|-------|---------|
| `opendesign` | the vendor of that name, in every source |
| `tag:tier:free` | every vendor whose newest entry carries that tag; tags are matched whole (`tier:free`, `tier:subscription`, `auth:oauth`, `org:argonne`) |
| `*` | every vendor |
| `argonne:*`, `argonne:alcf`, `contrib:tag:tier:free` | any of the above, limited to one source |

`install` without `sources` reads `contrib` and `argonne`. A catalogue id reads the `releases/latest/download/index.json` of the repository. A source may also be an index URL, or an object `{"url": …, "fallback": …, "token_env": …}`.

For each selected vendor the gateway installs the newest **stable** version whose requirements this core and interpreter satisfy (`surface` equal to `llm_rosetta.contracts.SURFACE_VERSION`, `ir` not above `IR_VERSION`, `requires_python`) and logs a WARNING for each newer incompatible version it passed over, with the reason. A pre-release (`0.5.0-rc.1`) is installed only when no stable version is installable, so one pre-release in an index does not upgrade every gateway. The wheel is downloaded (size-capped), its sha256 is checked against the entry, and core's standard-library installer places it in the extensions directory. An extension named in `requires_extensions` that is not installed is reported in the vendor's note, not installed on its behalf.

The installed version is kept until a newer *installable* version appears; re-reading the index never downgrades it, and an installed version the index no longer lists is kept with a WARNING. The index is reused for `remote_ttl`; **Refetch** reads it at once. When the source cannot be reached the cached index and the last good install are used, and a digest mismatch never installs (the previous version stays, marked stale). A cached index is never replaced by an older one: the gateway compares `generated_at`, keeps the cached copy, marks the source `stale` with both values in the reason, and refetches on every later apply until an index at least as new arrives. A URL source with a `fallback` fetches the other URL once when the first answers with an older copy or lacks an extension the selectors expect.

**Core wins, per shim.** A shim name core already registers is not loaded from the source, and the log names the source, the vendor and the ignored names; the vendor's other shims still install. An extension all of whose shims are held by another owner is skipped before it is downloaded, and the status says which owner holds the names.

**Display fields.** An index entry carries `name` and `logo`, which the gateway reads from the entry it would install (the pinned one when a pin holds), so a vendor that is not installed is still drawn with its name and mark; core keeps no copy.

**An invalid index fails its source.** An index that is not a version-1 object, names a bad extension id or holds a malformed entry is refused with a message that names the problem. The cached index is used, or nothing on a cold cache. A shim name in a manifest must belong to its extension: the id itself (the bare `xai`, `qwen`, `moonshot` and `zhipu`), `<id>--<name>`, or `<id>_<lane>--<name>` (`alcf_sophia--chat_completions` under `alcf`).

**An index names its own source.** An index whose `source` header differs from the catalogue id it was fetched as is refused. The header is the index's own claim and proves no publisher.

**A vendor that moved out of core is installed by itself.** When a config names a shim or quota probe of a vendor that left core
([Migrating to 0.14](migrating-to-0.14.md#moved-to-contrib)), the gateway adds
`contrib:<vendor>` to this selection, with or without an `extensions` section. It
adds the `contrib` source too only when the config declares no
`extensions.sources`. An explicit `sources` list is the operator's choice of where
to fetch from (a mirror, or no egress), so only the selector is added: a
declared source whose index calls itself `contrib` (a mirror) still
serves the vendor, and when none does, the startup WARNING names `contrib` as
where the vendor is published.

Which vendors live in core and which in a source, and how a vendor moves
between the two, is described in [Shim Placement and Maturity](shim-placement.md).

#### Adding a source { #adding-a-source }

A source is any repository that publishes an extension index: `index.json` with a wheel for each extension version at the `url` its entry names (absolute, or relative to the index). Three spellings are
accepted in `extensions.sources`:

```jsonc
"extensions": {
  "sources": [
    "contrib",                                              // a catalogue id
    "https://shims.example.org/index.json",                 // an index URL
    {                                                       // a URL with options
      "url": "https://cdn.example.org/acme/index.json",
      "fallback": "https://raw.example.org/acme/index.json",
      "token_env": "ACME_SHIMS_TOKEN"
    }
  ],
  "install": ["contrib:opendesign", "acme:*", "tag:tier:free"]
}
```

- A catalogue id (`contrib`, `argonne`) expands to the
  `releases/latest/download/index.json` of `Oaklight/llm-rosetta-ext-contrib`
  or `Oaklight/llm-rosetta-ext-argonne`; it has no second URL.
- A URL must be HTTPS. A relative wheel `url` is resolved against the
  directory that holds the index.
- `token_env` names an environment variable whose value is sent as a bearer
  token, and only to the primary URL's origin.
- The selector prefix of a URL source is the index's own `source` field
  (`acme` above), not the URL.
- Declaring `sources` replaces the defaults. To keep reading `contrib` and
  `argonne`, list them too.

`install` entries use one grammar for every source:

| Entry | Selects |
|-------|---------|
| `<vendor>` | that vendor, in every source |
| `tag:<tag>` | every vendor whose installable record carries the tag; the tag is matched whole |
| `*` | every vendor |
| `<source>:` + one of the above | the same, in that source only |
| `!<vendor>`, `!<source>:<vendor>` | **exclusion**: the vendor is not installed, whatever else selects it |
| `<source>:<vendor>@<version>` | **pin**: exactly that version |

The vendor is the install unit (one archive, one version, one record) and the
shim the enable unit inside it (`shims.disabled`). The rule is deterministic:
an exclusion always wins, wherever it is listed; an explicit vendor entry beats
a tag or `*` entry, and a pinned one beats an unpinned one; otherwise the first
matching entry speaks. Only a vendor can be excluded or pinned — `!tag:…`,
`!*`, a pinned tag and a pinned exclusion are refused. A pin installs exactly
that version, below the installed one too, and nothing newer replaces it. A pin
the manifest does not list, or whose `requires` this core cannot meet, logs a
WARNING and keeps what runs (stale, with the reason); with nothing installed the
vendor's row fails. Two pins of one vendor with different versions are refused
the same way, with both named, rather than decided by their order. An entry an
exclusion or another entry overrode is reported with the winning entry
(*excluded by extensions.install ('!contrib:kilo'); removing that entry brings it
back*, *already selected by contrib:kilo@0.5.1*), not as *not in the manifest*;
when a configured provider names an excluded vendor, one WARNING says so and
the provider's auto-disable reason names the exclusion.

Tags are free-form and written by the source. The two curated sources use
`tier:free`, `tier:subscription`, `auth:oauth`, `auth:device`,
`auth:account`, `auth:token-exchange`, `org:argonne`,
`access:institutional` and `network:ssh-tunnel`. The vendor cards on the
Shims page list each vendor's tags.

A source is code execution at the trust level of whoever publishes it: an
installed extension may ship `auth.py`, `quota.py`, `transforms.py` and a transport, which run
inside the gateway process. Add only sources you trust.

#### Managing sources from the admin panel { #panel }

**Shims → Available** opens with one section per source the gateway reads;
A source the config only implies (the defaults) is tagged *default*. A source that
did not answer is tagged *unreachable* and shows the error; one served from
the cache after a failed fetch is tagged *cached copy*.

Every vendor in a source has a card. Closed, it shows the vendor, its maturity,
its state (*Installed*, *Selected*, *Skipped*, *Failed* or *Available*) and its
version. Open, it shows:

- the source, the installed version, a newer installable version, and the
  newest published version, with the reason when this core cannot run it;
- whether the installed release's `requires` matches this core;
- maturity and the date it was reached, and the last conformance result;
- the tags, and the shims the release registers, each marked installed or not;
- the `install` entry that selects the vendor, the reason a
  selected vendor was skipped (*not in the manifest*, *already provided by …*,
  and the like), and the earlier source that provides the same vendor.

**Install** adds `<source>:<vendor>` to `extensions.install` and reloads, which
installs the vendor. When the declared `extensions.sources` does not name the
source, the source is written into it too. A config with no `sources` key gets
the defaults written out with it, so the saved file names every source it
reads and does not depend on the built-in default list.

**Install** also removes an exclusion of the vendor, and adds the entry only
when nothing else then installs it, so removing a tag-selected vendor and
installing it back restores the list (a pin is not restored: the toast that
removed it said *pin dropped*).

**Remove** never refuses. It drops this source's own entries for the vendor
(pinned or not) and, when a tag, `*` or an unqualified entry would still select
it, writes `!<source>:<vendor>`. A vendor the gateway installed because a
provider names one of its shims names those providers and has no **Remove**.

**Pin this version** writes `<source>:<vendor>@<installed>`; on a pinned
vendor **Update to X** moves the pin to the newest installable release and
**Follow latest** drops it. A pin replaces any earlier pin of the vendor. Each
loaded shim on the card has its enable switch (`shims.disabled`).

**Shims → Sources → Manifest sources** edits both keys at once. Each source has
a block with a checkbox for every vendor (`<source>:*`), one per tag and one per
vendor. The field under the blocks adds a catalogue id or an index URL, and
*Remove source* drops a source together with the entries qualified with its id.
A new URL source is read after the first save. The edits stay a draft until
**Save**, which writes `extensions.sources` and `extensions.install` through the
config-save path (under the config lock) and reloads the sources. Only the
edited source's qualified entries are rebuilt; every other entry, duplicates
included, stays as written. An unqualified entry (`opendesign`,
`tag:tier:free`) reads every source, so it is listed as written; edit it in the
config file. The source list is written whenever it differs from the declared
one, so a config that only implied the defaults gets them written out.
**Re-read manifests** fetches every index again.

A save from the panel rewrites the config file as plain JSON, without its
comments. The file it replaces is kept beside it as `<config>.prev`: one rolling
copy of the file as it was before the last gateway write, replaced on every
save and not written when the file is created. The gateway never writes
`<config>.bak`, which belongs to `llm-rosetta gateway migrate --write` (the
pre-migration original) and to any copy you make yourself. The editor states
this under its blocks.
#### Retired keys { #retired-keys }

0.14.0 removed the 0.14.x development install path. The gateway reads `sources`,
`install`, `disabled`, `cache_dir`, `remote_ttl` and `strict` and
nothing else. These keys are **refused when the config loads**, with
`config: 'shims.<key>' was removed in 0.14.0: <advice>`. The refusal happens in `load_gateway_config`, the step that builds the runtime config; the document loader `load_config` returns the file unchanged, which is what lets `llm-rosetta gateway migrate` read and rewrite it. One error names every
retired key the section carries, and a key that holds nothing (`null`, `[]`,
`{}`) is not a declaration and is accepted:

| Removed key | Replace it with |
|-------------|-----------------|
| `shims.presets` | `extensions.install` entries: `alcf` → `argonne:alcf`, `argo` → `argonne:argo`, `asksage` → `argonne:asksage`, `free` → `contrib:tag:tier:free`, `opendesign` → `contrib:opendesign` |
| `shims.include` | explicit `<source>:<vendor>` entries in `extensions.install`, plus `shims.disabled` for a shim of a kept vendor |
| `shims.exclude` | `!<source>:<vendor>` entries in `extensions.install`, plus `shims.disabled` for a single shim |
| `shims.remotes` | nothing: an explicit archive URL (`ref`, `sha256`, `mirror`, `path`, `token_env`, `refresh`) has no index equivalent. Publish an extension index and list it in `extensions.sources`, or install the extension folder into the extensions directory |
| `shims.paths` | nothing: a local shim directory is no longer a source, and a `shims.yaml` in it is no longer read. Turn the directory into an [extension folder](extensions.md) (`llm-rosetta ext new`, then move the tree in) and install it, or publish it through an index |

Run `llm-rosetta gateway migrate --config config.jsonc` (dry run) and then `--write`:
each preset becomes its selector, an `include` one `<source>:<vendor>` per kept
vendor, an `exclude` one `!<source>:<vendor>` per dropped vendor, and a shim
dropped from a kept vendor goes to `shims.disabled`. Comments outside the
rewritten keys stay. A source is added to a declared `extensions.sources` only when
no entry names it by id or by its catalogue manifest URL; an unknown URL may be
a mirror, so the tool reports it instead. A `remotes` or `paths` entry cannot be
rewritten: the tool reports it and exits 1 so a person decides.

The scheduled removal of built-in shims (advisories, `make check-shim-removals`
and the `shim-removal-check` CI job) was removed in 0.14.0 as well; a vendor
leaves core through the move described in
[Shim Placement and Maturity](shim-placement.md).

!!! warning
    An installed extension is code that runs on load, at the trust level of the
    repository that publishes it. Only add sources you trust.

## Built-in Shims

LLM-Rosetta ships with 21 built-in provider shims, one directory per shim under
`packages/llm-rosetta/src/llm_rosetta/shims/builtin/<vendor>/<model-type>/`. `list_shims()` prints the live set; this is
that set. Core keeps the model makers' own API-key lanes and one real vendor per
non-chat format ([Shim placement](shim-placement.md)). Every other vendor —
including OpenCode, OpenRouter, Qwen, Volcengine, xAI and Zhipu, which
were built in before 0.14 — installs from the contrib source under the same
name, automatically when a config names it
([Migrating to 0.14](migrating-to-0.14.md#moved-to-contrib)). The ALCF,
AskSage and Argo shims install from the argonne source — see
[Standalone shim packages](#standalone-shim-packages).

| Name | Format | Default Base URL | API Key Env | Transforms |
|------|--------|-----------------|-------------|------------|
| `anthropic--messages` | `messages` | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` | — |
| `cohere--chat_completions` | `chat_completions` | `https://api.cohere.com/compatibility/v1` | `COHERE_API_KEY` | — |
| `cohere--embedding` | `cohere` | `https://api.cohere.com` | `COHERE_API_KEY` | — |
| `cohere--rerank` | `cohere` | `https://api.cohere.com` | `COHERE_API_KEY` | — |
| `deepseek--chat_completions` | `chat_completions` | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` | strips `n`, `logit_bias`, `seed`, penalties; declares reasoning replay (`replay_missing`) |
| `deepseek--open_responses` | `open_responses` | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` | strips `n`, `logit_bias`, `seed` |
| `google--embedding` | `google_generate` | `https://generativelanguage.googleapis.com` | `GOOGLE_API_KEY` | — |
| `google--google_generate` | `google_generate` | `https://generativelanguage.googleapis.com` | `GOOGLE_API_KEY` | — |
| `google--google_interactions` | `google_interactions` | `https://generativelanguage.googleapis.com` | `GOOGLE_API_KEY` | — |
| `jina--embedding` | `jina` | `https://api.jina.ai` | `JINA_API_KEY` | — |
| `jina--rerank` | `jina` | `https://api.jina.ai` | `JINA_API_KEY` | — |
| `minimax--chat_completions` | `chat_completions` | `https://api.minimaxi.com/v1` | `MINIMAX_API_KEY` | strips `logprobs`, `top_logprobs`, `seed`, `stop`; injects `reasoning_split`; parses `think` tags |
| `minimax--embedding` | `minimax` | `https://api.minimaxi.com` | `MINIMAX_API_KEY` | — |
| `minimax--messages` | `messages` | `https://api.minimaxi.com/anthropic` | `MINIMAX_API_KEY` | — |
| `openai--chat_completions` | `chat_completions` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | — |
| `openai--embedding` | `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | — |
| `openai--open_responses` | `open_responses` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | — |
| `openai--openai_decisions` | `openai_decisions` | `https://api.openai.com` | `OPENAI_API_KEY` | — |
| `typesafe--systemone` | `systemone` | `https://api.typesafe.ai` | `TYPESAFE_API_KEY` | — |
| `voyage--embedding` | `voyage` | `https://api.voyageai.com` | `VOYAGE_API_KEY` | — |
| `voyage--rerank` | `voyage` | `https://api.voyageai.com` | `VOYAGE_API_KEY` | — |

The column lists field-level transforms. `hoist_late_system_messages()`, which
rewrites mid-conversation system/developer messages so the prompt-cache prefix
stays stable, is declared by most `chat_completions` shims and is not repeated
here; every shim's full declaration is in its own `transforms.py`.

### Standalone shim packages

Five shim sets live in extension repositories rather than in core:

| Package | Shim names | Extension repository |
|---------|------------|----------------------|
| ALCF | `alcf_metis--chat_completions`, `alcf_minerva--chat_completions`, `alcf_sophia--chat_completions` | [llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne) |
| Argo | `argo--chat_completions`, `argo--messages`, `argo--open_responses` | [llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne) |
| AskSage | `asksage--chat_completions`, `asksage--messages`, `asksage--open_responses`, `asksage--google_generate`, `asksage--embeddings` | [llm-rosetta-ext-argonne](https://github.com/Oaklight/llm-rosetta-ext-argonne) |
| Open Design | `opendesign--chat_completions`, `opendesign--open_responses`, `opendesign--messages` | [llm-rosetta-ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib) |
| Free Endpoints | `kilo_free--chat_completions`, `llm7--chat_completions`, `opencode_zen_free--chat_completions`, `ovhcloud--chat_completions` | [llm-rosetta-ext-contrib](https://github.com/Oaklight/llm-rosetta-ext-contrib) |

The two repositories were named `llm-rosetta-shim-argonne` and `llm-rosetta-shim-contrib` earlier in the 0.14 series; GitHub redirects the old names, and a config that names one still resolves.

ALCF and AskSage were introduced during the 0.14.0 development cycle and never
appeared in a stable release's built-in set; Argo had shipped built in since
v0.6.3. All three left core in 0.14.0. The OpenCode free lane left core after
0.14 because the upstream gate changes independently of a release cycle — see
[OpenCode](providers/opencode.md#public-free-lane) for its measured status; it
now ships in the keyless free-endpoint package, under an unchanged shim name.
Their packages register the same canonical shim names, so a provider's `shim`
value does not change — only the source declaration is new.

**Install a vendor from its card.** **Gateway → Shims → Available** shows one
section per source and one card per vendor it publishes, with the
vendor's maturity, version and tags (see
[Managing sources from the admin panel](#panel)). **Install** adds
`<source>:<vendor>` to `extensions.install`. To declare a package by hand:

| Package | `extensions.install` entry |
|---------|-----------------------|
| ALCF | `argonne:alcf` |
| Argo | `argonne:argo` |
| AskSage | `argonne:asksage` |
| Free Endpoints | `contrib:tag:tier:free` |
| Open Design | `contrib:opendesign` |

**Updates.** An installed vendor moves only when its index lists a newer
version that this core can run. The vendor's card states the installed version
and the newest installable one, and **Update to X** (on a pinned vendor) or an
index re-read applies it. From a shell, `llm-rosetta ext update` installs the newest compatible version of each extension. The gateway compares each installed vendor with its source's index and reports the
verdict on the vendor's row.

**CI keeps the source list in step.** `scripts/dev/check_shim_catalog.py` lists
the `llm-rosetta-ext-*` repositories the account publishes (the `llm-rosetta-shim-*` names are known predecessors), compares them with
the sources the gateway knows (`SHIM_SOURCES`), and prints the entry
to paste when a repository is missing or has moved. It runs in the
`shim-catalog` CI job on every push and exits non-zero on drift.

Legacy spellings do **not** resolve to a shim any more: `argo--openai_chat`,
`argo--anthropic` and `argo--openai_responses` were aliases of the built-in
shims, and the standalone packages register canonical names only. A config
that still spells one fails at load with the retired-names error, which names
the canonical shim, the `extensions.install` entry to declare and the
`llm-rosetta gateway migrate` command that rewrites the config; see
[Migrating to 0.14](migrating-to-0.14.md#retired-names).

## Argo Shims

`argo--chat_completions`, `argo--messages` and `argo--open_responses` target the **Argo gateway** — a proxy layer used at certain institutions (such as Argonne National Laboratory) that fronts multiple upstream LLM providers behind a single endpoint.

They are **not built in**. Declare the standalone package first:

```jsonc
{
  "extensions": { "install": ["argonne:argo"] }
}
```

All three shims declare `connection.model_id_field: internal_id` — the model identifier is sent as `internal_id` instead of `model`.

### `argo--chat_completions`

OpenAI-compatible shim with one transform: `max_tokens` → `max_completion_tokens` (newer OpenAI models reject the deprecated name).

### `argo--messages`

- **Model-level `thinking_type` override**: `thinking_type: enabled` by default, with `model_overrides` for `claudeopus47: thinking_type: adaptive` (Vertex AI backend). Handled declaratively via reasoning config.
- **`unsigned_reasoning_blocks: preserve`**: Prior thinking blocks without valid signatures are preserved in metadata instead of being forwarded (avoids Argo 400 errors).
- **`pre_ir_transforms` — OpenAI response normalization**: Argo may return OpenAI Chat format from `/v1/messages`. The transform converts it to Anthropic format before the converter sees it.

### `argo--open_responses`

The Responses-format lane, with per-model temperature stripping for the GPT/o-series models that reject it.

### Configuration

Override the shim's `connection.base_url` in your gateway config:

```jsonc
{
  "providers": {
    "argo": {
      "shim": "argo--messages",
      "base_url": "https://your-argo-instance.example.com/",
      "api_key": "${ARGO_API_KEY}"
    }
  }
}
```

!!! note
    The default URL (`https://apps.inside.anl.gov/argoapi/`) is only reachable from within the ANL network. The three Argo shims ship in the standalone [`llm-rosetta-ext-argonne`](https://github.com/Oaklight/llm-rosetta-ext-argonne) source — declare `"extensions": {"install": ["argonne:argo"]}` and the names in your config keep working. **Gateway → Shims → Available** offers that package as a card.

## Reasoning Configuration

Since v0.6.8, provider shims can declare how they handle reasoning effort and disabled state via the `reasoning` section in `provider.yaml`. This replaces the previously hardcoded effort mapping branches in each converter.

### `ReasoningCapability` Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `disabled` | `"omit"` \| `"thinking_disabled"` | `"omit"` | How to serialize `mode: "disabled"` — omit the field entirely, or emit a provider-specific disabled marker |
| `effort_field` | `"reasoning_effort"` \| `"output_config.effort"` \| ... | `"reasoning_effort"` | Where the provider expects the effort value in the request body |
| `thinking_type` | `"enabled"` \| `"adaptive"` \| `null` | `null` | Force `thinking.type` to this value; `null` means no override |
| `max_effort` | effort level or `null` | `null` | Highest effort level this shim should emit; higher values are clamped |
| `effort_map` | `{IR_level: provider_string}` | identity | Mapping from IR effort levels to provider-specific effort strings |

### Example: Declaring Reasoning in `provider.yaml`

```yaml
name: anthropic--messages
model_type: llm
format: messages
connection:
  base_url: https://api.anthropic.com
  api_key_env: ANTHROPIC_API_KEY
reasoning:
  disabled: thinking_disabled
  effort_field: output_config.effort
  effort_map:
    minimal: low
    low: low
    medium: medium
    high: high
    xhigh: xhigh
    max: max
```

```yaml
name: openai--chat_completions
model_type: llm
format: chat_completions
connection:
  base_url: https://api.openai.com/v1
  api_key_env: OPENAI_API_KEY
reasoning:
  disabled: omit
  effort_field: reasoning_effort
  max_effort: high
  effort_map:
    minimal: low
    low: low
    medium: medium
    high: high
    xhigh: high
    max: high
```

### Per-Model Overrides (`model_overrides`)

When models under the same provider have different reasoning capabilities, use `model_overrides` to declare per-model config. Each override inherits provider-level defaults for unset fields, keyed by **upstream model ID** (post-alias):

```yaml
name: argo--messages
model_type: llm
format: messages
reasoning:
  thinking_type: enabled       # default for most models
  effort_map: { ... }
  model_overrides:
    claudeopus47:
      thinking_type: adaptive  # Vertex AI requires adaptive
```

The gateway resolves the upstream model ID after alias resolution (e.g. `argo:claude-opus-4.7` → `claudeopus47`) and applies the matching override if found.

### How It Works

1. The gateway injects the shim's `ReasoningCapability` into `ConversionContext` before conversion. If the upstream model has a `model_overrides` entry, that override takes precedence
2. All four converters call the shared `apply_reasoning_config()` helper, which:
    - Looks up the IR effort in the shim's `effort_map`
    - Clamps to `max_effort` if set
    - Serializes `mode: "disabled"` according to the `disabled` strategy
    - Places the effort value in the correct field via `effort_field`
    - Applies `thinking_type` override if set (e.g. forces `enabled` → `adaptive` for Vertex AI models)
3. Input normalization (`normalize_reasoning_input()`) converts provider-native values like `"none"`, `"xhigh"`, `"max"` to IR-canonical form before conversion begins

!!! note "Safety: `thinking_type: enabled` without `budget_tokens`"
    Anthropic requires `budget_tokens` when `thinking.type = "enabled"`. If a `thinking_type: enabled` override is applied but the request has no `budget_tokens`, the helper automatically falls back to `"adaptive"` to avoid an invalid payload.

If a shim does not declare a `reasoning` section, default behavior is used (effort passed through as-is, disabled → omitted).

For full details on the IR effort ladder and per-provider mapping tables, see [Reasoning / Thinking Parameters](reasoning.md).

## Capability Flags

Beyond reasoning, shims can declare provider-level capability flags that control converter behavior:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `tools.custom_tools` | `bool` | `False` | Whether the provider's API natively accepts `{type: "custom"}` tool definitions. When `False`, custom tools are downgraded to function wrappers with a synthesized JSON schema. |
| `hoist_system_messages` | `bool` | `True` | Rewrite mid-conversation system/developer messages as user-role `[System: ...]` envelopes to preserve prompt cache prefix stability. |
| `tools.multimodal_result` | `bool \| None` | `None` | Whether the provider supports multimodal content (images, files) in tool results natively. `None` defers to the converter's class-level default. `True` forces native pass-through; `False` forces dual-encoding (text fallback + synthetic user message). |
| `tools.tool_call_parser` | `string \| None` | `None` | Response-side text tool-call rescue dialect (`hermes`, `mistral`, `llama3_json`, `qwen3_xml`, `kimi_k2`, `xml_invoke`, `json_fence`). Runs only when the request declared tools and the turn carries no structured call; an unknown value is refused at load. |
| `tools.tool_call_renderer` | `string \| None` | `None` | Request-side renderer dialect for historical tool calls (and dialect-specific tool results). Same ids as `tools.tool_call_parser` and independent of it; an unknown value is refused at load. |

Example in `provider.yaml`:

```yaml
name: my-provider
model_type: llm
format: chat_completions
tools:
  custom_tools: true
  multimodal_result: false
hoist_system_messages: true
```

These flags are injected into `ConversionContext.options` at conversion time, so converters can query them without knowing which shim is active.


### Text tool-call rescue and rendering { #tool-call-dialects }

Some chat templates have no structured tool-call field: the model writes the
call into its text. A shim can opt into reading that text back on the response
leg with `tools.tool_call_parser`, and independently opt into writing history
in the same dialect on the request leg with `tools.tool_call_renderer`. The
loader and published schema refuse any dialect id not in this table:

| Dialect | Wire shape | Tool-result markup on the request leg |
|---------|------------|---------------------------------------|
| `hermes` | `tool_call` JSON line | `<tool_response>` user message |
| `mistral` | `TOOL_CALLS` JSON array line | `[TOOL_RESULTS]` user message |
| `llama3_json` | `python_tag` JSON line | left as an ordinary `role: "tool"` message |
| `qwen3_xml` | Qwen3 XML function block | `<tool_response>` user message |
| `kimi_k2` | Kimi K2 tool-calls section | `## Return of NAME` user message |
| `xml_invoke` | XML invoke block | `<function_results>` user message |
| `json_fence` | fenced JSON object | left as an ordinary `role: "tool"` message |

Exact shapes for one call `get_weather` with `{"city": "Paris"}`:

```text
hermes      <tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>
mistral     [TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]
llama3_json <|python_tag|>{"name": "get_weather", "arguments": {"city": "Paris"}}
qwen3_xml   <tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>
kimi_k2     <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|><|tool_calls_section_end|>
xml_invoke  <function_calls><invoke name="get_weather"><parameter name="city">Paris</parameter></invoke></function_calls>
json_fence  ```json
            {"name": "get_weather", "arguments": {"city": "Paris"}}
            ```
```

Both legs share these rules:

- **Opt-in per shim and independent.** `tool_call_parser` only affects response
  reading; `tool_call_renderer` only affects the request IR. Declaring one does
  not enable the other, and neither is inferred from a model name.
- **Response gates.** Rescue runs only when the request declared tools, the
  turn has no structured call, the marker occupies a line or block of its own,
  the call is complete, and the tool name is one the request declared. Prose
  mentioning a marker, inline examples, partial markers and undeclared names
  stay text; a detected marker that cannot be parsed is reported as a
  conversion warning. A rescued call gets a deterministic `rescued_<digest>`
  id. Body and streaming paths share the parser; the line-aware stream buffer
  reassembles a marker split across chunks.
- **Request rules.** Rendering runs after target tool-name mapping, so the
  markup names the tools the request declares. It is copy-on-write: the input
  IR is not mutated, and tool definitions, the system instruction, non-tool
  text and provider metadata are left exactly as they were. Historical calls
  are appended to the assistant text as line-isolated markup. For a dialect
  with a text result container, each tool result becomes a `user` message at
  the result's position; `llama3_json` and `json_fence` leave tool results as
  ordinary `role: "tool"` messages.
- **Round-trip limits.** JSON arguments round-trip exactly for every dialect
  except the two XML ones: `qwen3_xml` and `xml_invoke` carry parameter values
  as text, so non-string arguments are stringified and come back as strings,
  and a value containing `</parameter>` cannot be recovered by the
  line-isolated parser. Malformed or ambiguous blocks stay text.
- **Unknown ids are refused.** `ProviderShim` validation and the YAML loader
  reject an unknown `tool_call_parser` or `tool_call_renderer`; a shim that
  omits both leaves request and response unchanged.

```yaml
name: my-provider
model_type: llm
format: chat_completions
tools:
  custom_tools: true
  tool_call_parser: hermes     # response: rescue calls written into text
  tool_call_renderer: hermes   # request: render historical calls as text
```

### Declaring a batch surface { #batch-declaration }

Batch capability is a provider fact and is never inferred from the wire
family. A shim declares it in `provider.yaml`:

```yaml
batch:
  dialect: openai_file      # anthropic_inline, gemini_inline, gemini_file, or emulated
  supports_files: true      # the upstream's Files API is usable for uploads
  # create_path: ...        # optional overrides of the dialect's documented paths
  # retrieve_path: ...
  # cancel_path: ...
  # results_path: ...
```

| Field | Type | Meaning |
| --- | --- | --- |
| `dialect` | `str` | A codec id the shim's own `(model_type, format)` batch record offers, or `emulated` |
| `supports_files` | `bool` | Whether the upstream's Files API is usable for uploads (default `false`) |
| `create_path` / `retrieve_path` / `cancel_path` / `results_path` | `str \| None` | Path overrides, for a vendor that serves the surface elsewhere |

The loader validates `dialect` against the format's own batch record, so a
lane cannot name another format's container by mistake; `emulated` is a
declaration, not a codec, and is the only way to opt into gateway-run
emulation. A shim that declares nothing has **none**: its batch calls answer
the wire family's `400` envelope and are never downgraded to emulation. There
is no per-provider config override — the declaration lives on the shim. See
[Batch API](batch.md).

## Request Constraints

Three different things can be true of a request field, and until #1460 only
one of them had a home:

| What the upstream says | Where it is declared | Example |
| --- | --- | --- |
| it **refuses** the field | a transform (`strip_fields`, `drop_refused_fields`) | the ChatGPT plan route drops `temperature` |
| it **requires** the field and has no default of its own | `request_constraints` on the converter, overridable per shim | the Messages API requires `max_tokens` |
| it **restricts** the value | `request_constraints` (`ranges`) | zhipu accepts `temperature` up to 1.0, not 2.0 |

The dialect's requirement lives on the converter
(`MessagesConverter.request_constraints`), because every shim that speaks that
format — including shims shipped outside this repository — needs the same
value. A vendor speaks for its own upstream, so a shim's `request:` section
overrides the dialect per path:

```yaml
request:
  # IR path → the value written when the client names none
  defaults:
    generation.max_tokens: 2048   # this vendor caps lower than the dialect's 4096
  # IR path → the range this upstream accepts
  ranges:
    generation.temperature: { min: 0.0, max: 1.0, on_out_of_range: clamp }
```

- Keys are **IR paths** (`generation.max_tokens`), not wire field names: the
  constraint is applied to the IR before a dialect writes it, so one entry
  covers every chat format, and a conversion warning files the change under
  that path.
- An explicit `null` counts as "the client named no value", for every field of
  the IR generation config. It is removed before the defaults apply, so a
  `null` never reaches a writer (#1459).
- `on_out_of_range` is `clamp` (write the nearest bound), `drop` (remove the
  field so the upstream default applies) or `reject` (fail the conversion).
  Each is reported — a clamp is otherwise invisible. The key is **required**
  in `provider.yaml`: a range without a policy fails to load, because a
  default policy would change a value the client sent without the declaration
  saying so. (A programmatically built `Range` still defaults to `clamp`.)
- A path that does not name a real IR field is refused when the shim loads: a
  declaration that silently matches nothing is worse than one that fails.
- An absent or empty declaration leaves the dialect's value in place, so a shim
  with no `request:` section produces exactly the body it did before.

The target converter applies the constraints to the request it is about to
write — its own dialect's when used directly, and the merged dialect-plus-shim
declaration when the conversion pipeline hands one over. The pipeline's own IR
keeps what the source request carried, so an injected default is recorded in
the request log's `injected` field rather than read back as a client value.

zhipu is the first shim to declare a range: that lane accepts `temperature` up
to 1.0 (OpenAI allows 2.0) and `top_p` within `[0.01, 1.0]`, so an out-of-range
value is clamped and reported instead of reaching an upstream that would reject
it or read a different value than the client asked for.

## Transforms

Transforms are pure `dict → dict` functions that bridge the gap between a provider's actual API dialect and the "ideal" standard that the corresponding base converter expects. They handle field-level quirks (strip unsupported fields, rename parameters, inject defaults) — **not** semantic API-standard translation, which is the converter's job.

### Built-in Transform Primitives

| Primitive | Description | Example |
|-----------|-------------|---------|
| `strip_fields(*keys)` | Remove unsupported fields from the body | `strip_fields("logprobs", "top_logprobs")` |
| `rename_field(old, new)` | Rename a top-level field | `rename_field("max_tokens", "max_length")` |
| `set_defaults(**kv)` | Set fields only when absent (idempotent) | `set_defaults(temperature=0.7)` |
| `force_fields(**kv)` | Set fields unconditionally — for a value the upstream refuses | `force_fields(store=False)` |
| `default_tool_description(text)` | Inject a placeholder description for tools with empty descriptions | `default_tool_description("No description provided")` |

### Response Body Transforms

In addition to request transforms (`post_ir_transforms` / `pre_ir_transforms`), shims can declare `response_body_transforms` — pure `dict → dict` functions applied to the raw upstream response body before any IR conversion. This is useful for fixing malformed responses from non-standard endpoints.

```yaml
# provider.yaml — declare that response transforms exist
response_body_transforms: true
```

```python
# transforms.py
from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

response_body_transforms = (rewrite_harmony_tool_calls(),)
```

Built-in response transform: `rewrite_harmony_tool_calls()` rewrites the raw harmony tool-call token that some vLLM-served models emit in the message content into a proper `tool_calls` field.

### How Transforms Apply

Transforms are applied at two levels:

**1. `convert()` public API** — automatically via `resolve_transforms()`:

```python
from llm_rosetta import convert

# Transforms are applied automatically when source/target is a shim name
result = convert(request_body, source="chat_completions", target="volcengine--chat_completions")
# → logprobs and top_logprobs stripped from the output
```

**2. Gateway proxy pipeline** — applied around the converter:

```mermaid
flowchart LR
    subgraph Request
        direction LR
        R1[Client body] --> R2["source.from_provider()"] --> R3[IR] --> R4["target.to_provider()"] --> R5["post_ir_transforms"] --> R6[Upstream API]
    end
    subgraph Response
        direction LR
        S1[Upstream] --> S2["pre_ir_transforms"] --> S3["target.response_from_provider()"] --> S4[IR] --> S5["source.response_to_provider()"] --> S6[Client]
    end
    subgraph Stream
        direction LR
        T1[Chunk] --> T2["pre_ir_transforms"] --> T3["target.stream_from_provider()"] --> T4[IR] --> T5["source.stream_to_provider()"] --> T6[Client]
    end
```

### Design Principles

- **Idempotent**: applying the same transform twice is harmless
- **Non-overlapping**: transforms should operate on different fields by convention
- **Composable**: multiple transforms are applied sequentially via `apply_transforms()`

## Using Shims

### Resolving a Converter by Shim Name

`get_converter_for_provider()` accepts both base converter type strings and shim names:

```python
from llm_rosetta import get_converter_for_provider

# Base type — works as before
converter = get_converter_for_provider("chat_completions")

# Shim name — resolved to "chat_completions" via the registry
converter = get_converter_for_provider("deepseek--chat_completions")
```

### Resolving the Format and the Model Type

Use `resolve_format()` to map a shim name to its wire format, and
`resolve_model_type()` to get its capability category:

```python
from llm_rosetta import resolve_format, resolve_model_type

resolve_format("deepseek--chat_completions")  # → "chat_completions"
resolve_format("chat_completions")            # → "chat_completions" (pass-through)
resolve_format("unknown")                     # → "unknown" (pass-through)

resolve_model_type("deepseek--chat_completions")  # → "llm"
resolve_model_type("typesafe--systemone")         # → "decisions"
resolve_model_type("embeddings")                  # → "embeddings"
resolve_model_type("openai")                      # → None (ambiguous: vendor and embeddings format)
resolve_model_type("embedding")                   # raises ValueError (retired spelling; names 'embeddings')
```

`resolve_base()` was removed in 0.14.0; call `resolve_format()`.

## Registering Custom Shims

### Programmatic Registration

Register a custom provider shim for any OpenAI-compatible service:

```python
from llm_rosetta import ConnectionConfig, ProviderShim, register_shim
from llm_rosetta.contracts.transform import strip_fields

my_shim = ProviderShim(
    name="my-provider",
    format="chat_completions",
    connection=ConnectionConfig(
        base_url="https://api.my-provider.com/v1",
        api_key_env="MY_PROVIDER_API_KEY",
    ),
    post_ir_transforms=(strip_fields("logprobs", "seed"),),
)
register_shim(my_shim)
```

After registration the shim name works everywhere — `get_converter_for_provider()`, `resolve_format()`, `convert()`, and gateway config.

### Adding a YAML-based Provider

To add a new provider to the built-in registry:

1. Create the leaf at `packages/llm-rosetta/src/llm_rosetta/shims/builtin/<vendor>/<type>/provider.yaml`, where `<type>` is the format's model type (`llm`, `embeddings`, `rerank`, `decisions`). A `<format>/` level appears below it only when the type holds a second lane, so a vendor serving `chat_completions` and `messages` keeps both under `llm/`; a vendor with several named instances puts a lane directory above the type (`<vendor>/<lane>/<type>/`). `scripts/dev/new_shim.py` writes this shape for the built-in tree, and `llm-rosetta ext new` and `ext check` do the same for an extension.
2. If the vendor's leaves share connection facts — the credential, usually — add `<vendor>/provider.yaml` with no `name`: it is the vendor manifest, and every leaf inherits it.

    ```yaml
    # <vendor>/provider.yaml
    connection:
      api_key_env: MY_PROVIDER_API_KEY
    ```

3. Add a `provider.yaml` per leaf with required fields:

    ```yaml
    name: my-provider
    model_type: llm
    format: chat_completions
    logo: https://example.com/logo.svg

    connection:
      base_url: https://api.my-provider.com/v1
    ```

4. Optionally add a `transforms.py` if the provider has field-level quirks:

    ```python
    from llm_rosetta.contracts.transform import strip_fields

    post_ir_transforms = (strip_fields("unsupported_field"),)
    pre_ir_transforms = ()
    ```

The provider is automatically discovered and registered at import time. A shim that does not belong in core goes in an extension instead; see [Adding an Extension](../contributing/adding-an-extension.md).

### Listing and Removing Shims

```python
from llm_rosetta import list_shims, unregister_shim

# List all registered shims
for shim in list_shims():
    print(f"{shim.name} → {shim.format}")

# Remove a shim
unregister_shim("my-provider")
```

## Gateway Integration

In a gateway configuration file, use the `"shim"` field to reference a registered shim instead of specifying `"type"` directly:

```jsonc
{
  "providers": {
    "my-deepseek": {
      "shim": "deepseek--chat_completions",
      "api_key": "${DEEPSEEK_API_KEY}"
      // base_url defaults to the shim's connection.base_url
    }
  },
  "models": {
    "deepseek-chat": "my-deepseek"
  }
}
```

Resolution order for provider type:

1. `"shim"` field — resolved via the shim registry to a base converter type
2. `"type"` field — used directly as the converter type
3. Provider config key name — used as fallback

When a shim is found:

- `connection.base_url` and `connection.api_key_env` serve as fallbacks if not set in config
- `post_ir_transforms` are applied to outgoing requests before sending to the upstream provider
- `pre_ir_transforms` are applied to incoming responses/stream chunks before conversion
