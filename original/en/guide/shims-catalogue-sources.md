# Extension and built-in shims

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
