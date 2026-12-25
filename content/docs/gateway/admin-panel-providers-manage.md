---
title: "Manage providers"
---


## Providers

The **Providers** section manages every upstream the gateway can call.

![Providers section](/assets/en/gateway/images/admin-providers.png)

The header filters by model type — **All**, **LLM**, **Embeddings**, **Rerank**, **Decisions** — and searches by name, shim or base URL; the count beside it is how many providers the filters leave. The grid/list toggle switches between cards and a compact table, and the choice is stored in `localStorage`. **+ Add Provider** opens the form; **+ Free resource** lists the free lanes the gateway knows about, and picking one is the same as adding that provider.

The toolbar's **Status** facet — **All**, **Needs attention**, **Disabled** — filters by what the provider is doing, with live counts over the slice the other filters left. The list itself is ordered: providers with a problem come first, healthy ones next, and providers switched off last, so an endpoint that stopped routing is at the top rather than lost in the grid. That order holds while you work: a switch flip keeps the row where it is, and the list re-sorts when you come back to the section or change a filter or the search — otherwise the provider you just disabled would leave the viewport under the pointer.

Each card shows the logo and name, the capability badges for the model types the provider serves, an enable switch and the number of models on it. A disabled provider greys its logo and dims its name; the card stays readable. A capability badge that is not routing is greyed as well, and a degraded one carries an `!` overlay whose tooltip pairs the translated category with the gateway's own message, so the fault — which shim, which field — is one hover away. A whole-provider failure — an unknown shim, a missing base URL — names itself in the same warning row the per-type failures use. The actions are **Edit**, **Test** and a **⋯** menu holding **Clone**, **Refresh** (when the shim declares a model-listing path), **Quota** (when the shim ships a probe) and **Delete**.

An endpoint can be switched off on its own: `<type>_enabled: false` on the provider entry removes that provider from that model type's pool only, keeping its configuration for later. The form carries one **Enabled** switch per endpoint section, and the LLM section's switch is the provider's own `enabled` flag — chat is the provider rather than one of its endpoints, so it has no `<type>_enabled` of its own. A new provider opens with no capability selected: which ones it serves is the first decision, and saving with none is refused rather than writing a provider that serves nothing. A failed endpoint keeps its switch on and says why on its own line — unchecking it would turn the automatic failure into a manual disable, and fixing the shim afterwards would leave it off. For an automatically disabled provider the LLM switch is drawn on as well, so fixing the cause and saving restores it, as the status line says.

The card omits the type row and the base URL on purpose: one provider can serve several model types at once, which the badges say better than a single cell, and the URL is in the name's tooltip and in the form.

### Adding and editing

The provider form is a right-side drawer with a sticky title, a tab bar and a sticky action bar. It is split into two panes: **Basic** holds identity, transport and routing; **Auth** holds the credential. The drawer always opens on **Basic**, and the **Auth** tab carries a red dot while its credential needs an action — a missing sign-in, a failure, an unreadable record or a legacy marker. Switching tabs never touches the type picker, so the endpoint choice does not change under the operator.

- **Basic** — logo, name, a read-only model-type summary, Base URL, models path, proxy and timeout, a read-only credential summary (the source in effect, a status pill and its detail, with **Change in Auth**), the model-type checkboxes, and the endpoint cards. The LLM endpoint card keeps the type picker, the URL templates, the tool flags and the max tool-description length.
- **Auth** — the credential source cards, the key box, the command editor, the sign-in record panel, the refresh log and a preview of the fields the save will write.

- **Rename** rewrites every model reference automatically.
- **Clone** pre-fills the drawer with the source provider's settings and the name `<name> Clone` (`<name> 克隆` in Chinese).
- **Delete** opens a type-to-confirm dialog that warns about the cascade: the provider's models go with it.

An API key field auto-detects comma-separated values and switches to a multi-entry list with one password row per key. **+ Add key** appends a row at any time; each row has an eye toggle and a copy button, and the footer offers view-all and copy-all for the whole comma-separated value. Masked keys on cards are never written back to the config file. The panes are static DOM: switching tabs, languages or providers never rebuilds the key rows or a pasted record.

### Provider groups { #provider-groups }

Provider groups bundle one account's several LLM channels on a single card.
The card shows the group label, aggregate status (failed if any channel
failed, disabled when every channel is off), credential source, channel count,
capability badges, model count, and one row per channel. Each channel row has
its status dot, the compiled id `<group>/<channel>` in its tooltip, a format or
shim tag, its own enable switch, base URL, models path, model count, and
**Test**, **Fetch Models**, **Edit** and **Remove** actions. Renaming a channel
rewrites the model lanes that name it and shows the affected lanes before
saving; removing a channel or a group reports the models and lanes it would
delete or trim, and refuses or cascades according to the chosen `cascade`
mode. The card footer holds **+ Add channel**, **Fetch all channels**, **Create shared
alias** (one explicit model alias from models shared by two or more enabled
channels) and **Remove account**.

**Fetch all channels** opens a review dialog for the whole account:

- It requests every enabled channel in parallel through
  `GET /admin/api/config/provider-groups/<group>/channels/<channel>/models?model_type=llm`.
  Disabled channels are marked skipped and not requested.
- One status row per channel shows fetching, fetched with its model count,
  failed with the channel's error, or skipped. A failed channel stays visible
  and its models are excluded from the merge.
- Successful catalogues merge into one row per model id, each row listing its
  channel lanes (`channel → upstream model`). Every row starts selected with
  the model id as its alias and `text`/`tools` capabilities; unselect rows or
  edit aliases before applying. An empty selection, a blank alias or two
  selected rows with the same alias disable **Apply Changes** and say why.
- **Apply Changes** posts only the selected rows to
  `POST /admin/api/config/provider-groups/<group>/models/apply`. If any channel
  failed, the dialog first asks to confirm applying the successful subset.
- The server validates every model row and channel before the first write.
  Existing models and lanes are preserved; an already-configured
  `(channel, upstream_model)` lane is skipped rather than rewritten, disabled
  channels and non-chat model targets are refused, and a request whose lanes
  all already exist returns `409` with nothing changed. The response reports
  `added`, `skipped`, `created_models` and `models`.
- Nothing is written while fetching or reviewing. The per-channel **Fetch
  Models**, manual model edits and the shared-alias workflow remain available.

The `provider_groups` config shape and the worked Argo and ALCF examples are on
[LLM providers](configuration-providers-llm/#provider-groups).

### Credential sources

The **Auth** pane opens on the source the entry actually uses, derived from the loader's own precedence: a `token_command` written into the entry outranks the shim, then the shim's command, then its `auth.py`, then a static key. Four cards offer the sources, and only the ones the loader can honour are shown:

| Source | When it is offered | What it stores |
|--------|--------------------|----------------|
| static API key | the shim mints no credential (a keyless shim still gets the card, for a paid key) | `api_key` |
| command from the config | always | `token_command`, `token_command_env`, `token_refresh_interval` |
| command from the shim | the shim declares `connection.token_command` | `token_refresh_interval` only; the argv is read-only |
| sign-in (`auth.py`) | the shim ships an exchange, or the entry already uses one | the record the exchange owns |

Choosing a source is a statement about the others: selecting a shim command, a sign-in or a static key clears the entry's `token_command`, and moving off a static key sends `clear_api_key` so the old key is deleted rather than kept. The preview under the cards names what the save will write — `<set>`, `<kept>` or `<cleared>` for a key, never a value or its prefix.

The command editor works in argv rows: one argument per row, the executable first. A command keeps at least one argument — the × disappears on the last row, and removing a command means choosing another credential source. `token_refresh_interval` must be at least 60 seconds. A command that receives the operator's key through `token_command_env` keeps the key box — there the key is the command's input, not a second credential. The same rule keeps the box for an exchange that declares `consumes_key`.

The status card shows the live `token_status`: the last mint, consecutive failures, the last error, whether an interactive sign-in is required, and `initializing` while the first token has not arrived. Only a digest (`cmd:<sha256>` for a command, `key:<sha256>` for a key) and timestamps are shown, never the token itself.

**Refresh now** (`POST …/credential/refresh`) mints a token out of cycle — the upstream-401 path debounces a burst, the button does not. **Test credential** (`POST …/credential/test`) mints a token and calls the provider's models endpoint with it; the answer says whether the upstream accepted the credential, so "the command exited 0" is not mistaken for "the account works". Both run the **saved** command: while the draft differs they are disabled and say so, rather than testing something the operator has not saved.

For a shim `auth.py` exchange the same pane holds the record actions, rendered only when the exchange reports `can_install` / `can_revoke` — a button that would answer 501 is not offered:

| State | What the panel shows |
|-------|----------------------|
| connected | the account the exchange's summary names, the access token's expiry, **Manage usage** (when the shim declares a page) and **Sign out** |
| needs setup | no credential yet — **Install a record**; the provider may still be saved in this state, so the CLI has something to sign in to |
| unreadable | a record exists but cannot be read — install a replacement or sign out |

**Install a record** takes the JSON the CLI prints (`llm-rosetta gateway credential <provider>`, see the [CLI reference](cli/#credential-provider)) and hands it to the exchange over `PUT …/credential`; a record that does not verify is refused with the exchange's own message. **Sign out** calls `DELETE`, which revokes the grant upstream when the vendor allows it and takes the token out of the gateway's key ring immediately.

An entry whose key slot holds the literal `token_command` — a label the previous editor wrote — gets a warning in the Auth pane. The next save drops the literal; beside a command the loader would reject the pair.

A provider save or an enable builds the affected providers in memory before anything is written. A document the loader rejects returns 400 and leaves the config file untouched, instead of reporting "Config saved but reload failed" after the damage.
