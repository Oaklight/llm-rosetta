---
title: Admin Panel
---

# Admin Panel

The gateway ships a built-in web console for configuration, traffic and diagnostics — no config file to edit by hand, no restart to apply a change.

Open **`http://localhost:8765/admin/`**.

## The console

The console is a left rail of sections — **Dashboard**, **Providers**, **Models**, **Routing**, **API Keys**, **Observability** and **Jobs** — with the mode, language, settings and logout buttons in one row at the bottom, and a status bar along the bottom edge that reports the request counters. Across the top, a sticky status bar names the section you are in: its bracketed index and its page title (`[03] Models`), filled from the panel's own heading. The content sits on the page's own background. Below 900 px the rail folds into a horizontal strip, its active item marked by an underline; the top status bar stays.

The rail's foot carries the clock. It shows the gateway's own wall time, not the browser's: `/health` reports the process's clock and zone, and a click on the time switches to the browser clock (the label says which one is showing, and the choice is remembered). The zone beside it is a second click target — the GMT offset (`GMT-5`) by default, the IANA name (`America/Chicago`) when switched; a name wider than the rail is trimmed with an ellipsis. A bare `/admin` opens the dashboard rather than resuming the last section; an explicit hash (`#providers`, `#models`) still deep-links. The logs section is `#observability`, and an old `#logs` bookmark opens it and is rewritten in the address bar. Opening a model pushes `#models/<id>`, keeping the list's filters in `?q=`; an observability view is `#observability/<view>`; a filtered list keeps its search in the address bar. Back, Forward and a reload land on the same page, and the browser tab's title names the page rather than only the product (`Models · llm-rosetta Gateway Console`), in the interface language.

`Alt+1` … `Alt+5` jump to a section, `[` and `]` step through them, Back and Forward move between the sections you visited, and `?` opens the shortcut list.

### Panels and tables

A page carries one title — the one in the status bar — and a heading below it names its container, never the page. A **board** title is a strip: `[ Per-Provider Breakdown ]` on the dashboard. The strip marks one board sitting under a page and above that board's own controls; it is set one step below the section scale, and its brackets are drawn by the stylesheet with an empty alternative text, so they are decoration — no translated string carries punctuation, a screen reader speaks the title alone, and the Chinese panel reads `[ 服务方统计 ]`. The Observability views carry no strip: the tab already names the view, so a second title under it was one name too many.

Headings below a strip run at one section size (`h3`) and one group size (`h4`); a heading a component sizes itself, such as a modal title, keeps its size and takes the section weight. A group heading is the same size as the text it introduces and separates itself by weight and colour instead — no heading in the panel is smaller than its own description; a provider card's heading takes `--fs-sm` (12.5 px) because its field hints are that size, the same rule rather than an exception.

Tables separate rows with one hairline drawn on the row, not one per cell, under a stronger rule on the header row. A **magnitude** is right-aligned in tabular figures: the providers' model count, the API keys' requests and three token columns, the request log's tokens and duration, profiling's duration, and the token-usage modal's seven counters. A **string** stays left even when it is a column of digits — a timestamp and a status badge read as text, not as amounts. Sorting, the sticky header, horizontal scrolling and the expandable log rows behave as before; `tests/js/table-columns.test.mjs` pins every table's column count and the header that each positional alignment rule lands on, so a new column fails the suite instead of silently moving an alignment.

### Controls

Every control is the same shape at desktop widths: 28 px tall, one 2 px corner (`--radius-control`), one 1 px frame. That covers buttons, text fields, selects, text areas, segmented controls, filter chips, a drawer's close button, the credential-source chips and the logo picker's trigger. One control keeps a smaller height because it lives inside a row that must not grow — the range switch in a chart header, at 19 px — and it is squared like the rest. The same corner covers the drawer's small icon buttons, the credential-source chips, the login screen's three buttons, the capability menu and its rows, the type picker's and logo picker's items, and a section's small toolbar buttons: ten rules that carried 3, 4, 5 or 6 px, or `--radius`, now carry `--radius-control`. Below the phone breakpoint two touch rules take over: `.btn-sm` is at least 30 px tall and a full-width logo picker is 36 px. The pointer-target floor applies there too: row checkboxes, the rail's four action buttons, the settings links, a copyable code chip and the model test's caret are at least 24 px. Navigation strips are not controls and keep their own heights — measured at a 1280 px and a 390 px viewport: the main rail's rows 37 / 55 px, the settings group rail's rows and the provider drawer's tabs 37 px, the routing pane's tabs 32 px.

Tags are outlined rather than filled: a **status** tag (request status, severity, stream, the profiling badge) is a pill in its own colour, monospace and uppercase; a **capability** tag (LLM, Embeddings, Rerank, Decisions and the per-capability markers) takes the same outline and a square corner, so a capability is never mistaken for an outcome. A disabled control fades to half opacity and stops taking the pointer; it does not change its own fill.

The focus ring is drawn by the panel, not by the browser: one declaration set, `2px solid var(--accent)`, at one of three offsets — 2 px by default, inset by 2 px where a scroll container or a table cell would clip it, and in the accent's ink where the control's own fill is the accent. Every tab stop on every tab draws it.

`color-scheme` follows the mode, so the parts a stylesheet cannot paint — `<select>` popups, checkbox and radio glyphs, the text caret — follow the mode as well. The browser's own scrollbars read the same property, but that could not be observed here: the test browser draws overlay scrollbars, which take no pixels. `accent-color` and `::placeholder` are set from the scheme's tokens for the same reason.

## Dialogs and drawers

A dialog is a frame, not a floating card: one 1 px border, the theme's panel corner (`--card-radius` — 0 in minimal, 4 px in emerald), and no shadow. All fifteen dialog surfaces share it — twelve centred dialogs, the **Add Provider** and **Fetch Models** drawers, and the model side panel — so a provider form, a delete confirmation and the model summary are the same object. Every side panel is 560 px wide (`--drawer-w`: the model panel was 440 px and was widened to match), rounds only the two corners that stand free — the right-hand pair sits at the content edge of the scrolling viewport, with the reserved gutter outside it — keeps a single 1 px border on its left, and takes the whole width at or below 700 px, where no corner is left to round. At 700 px the two overlay drawers measure 690 px and the model panel 700 px: the overlay draws itself inside the 10 px `scrollbar-gutter: stable` reserves on `<html>`, while the model panel takes `100vw` (700 px at that width) against that same right edge — so it extends 10 px past the page's left edge and is clipped there, and its visible right edge is 690 px, the same as the overlay drawers'. Measured rect at a 700 px viewport: `left = -10`, `right = 690`, `width = 700`; at 390 px, the same 10 px overhang with `right = 380`.

One scrim covers everything behind every kind, the model side panel included: `--overlay`, `rgba(0, 0, 0, .45)` in light and `rgba(0, 0, 0, .70)` in dark. There is no frosted glass and no second, lighter scrim. On a dark page the scrim has nothing to darken — the page is already `#000`, and a black wash over black leaves it `rgb(0, 0, 0)` in a rendered pixel — so what it dims there is the content on top, a card reading `#0a0a0a` becoming `rgb(3, 3, 3)`. The line between the page and a drawer is the 1 px border either way.

A dialog behaves as one dialog. The panel, not its backdrop, carries `role="dialog"`, `aria-modal="true"` and a label taken from its own heading, so the label follows the page's language. Opening puts focus on the panel; the panel is a landing point and does not draw the control's focus ring. Tab and Shift+Tab both cycle inside it — from the panel itself, Tab goes to the first control and Shift+Tab to the last — and focus that lands outside is pulled back. Escape closes it, a click on the backdrop closes it, and closing returns focus to whatever opened it. While any dialog is open the page behind it does not scroll — the scrolling element is locked and restored, so the scroll position itself never moves. Measured at 1280, 768, 700 and 390 px: at 1280, on a page whose content is taller than the 900 px viewport, a 700 px wheel with a dialog open leaves `scrollY` unchanged and the position is restored when it closes (the page heights themselves depend on the data a gateway holds).

## Providers

The **Providers** section manages every upstream the gateway can call.

![Providers section](images/admin-providers.png)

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
[LLM providers](configuration.md#provider-groups).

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

**Install a record** takes the JSON the CLI prints (`llm-rosetta gateway credential <provider>`, see the [CLI reference](cli.md#credential-provider)) and hands it to the exchange over `PUT …/credential`; a record that does not verify is refused with the exchange's own message. **Sign out** calls `DELETE`, which revokes the grant upstream when the vendor allows it and takes the token out of the gateway's key ring immediately.

An entry whose key slot holds the literal `token_command` — a label the previous editor wrote — gets a warning in the Auth pane. The next save drops the literal; beside a command the loader would reject the pair.

A provider save or an enable builds the affected providers in memory before anything is written. A document the loader rejects returns 400 and leaves the config file untouched, instead of reporting "Config saved but reload failed" after the damage.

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

**Sources** carries the top-level `shims` section (see [External Shim Sources](configuration.md#external-shim-sources)): the knobs — cache directory, index freshness (`remote_ttl`) and fail-startup-on-a-bad-source. A vendor of a manifest source is installed from its card in **Available**, or ticked in the manifest-sources editor here. **Save** persists the section and re-applies it, so a source removed here stops loading without a restart; **Re-read manifests** fetches every index again. A source that fails is reported here without stopping the gateway. The 0.14.x **Remotes** editor, the **Directories** field and the preset catalog were removed in 0.15.0, together with the `presets`, `remotes` and `paths` keys.

**Available.** One section per manifest source, with its repository link, then one card per vendor it publishes ([manifest sources](../guide/shims.md#manifest-sources)). A card is a disclosure, closed by default: its head carries the vendor's mark and name, a **Free** chip for a keyless pool, the maturity and the state (*installed*, *selected*, *available*, *skipped*, *failed*), then the version and shim count; the body names the release, whether its `requires` matches this core, a pin, the tags, the shims (each loaded one with its enable switch), and the entry that selects or excludes the vendor. The name and the mark come from the release record's `label` and `logo` (the record the gateway would install, a pinned one when a pin holds); without them the installed vendor's own `group_label` and `logo` are used, then the vendor key and its initials. **Install** removes an exclusion of the vendor and adds `<source>:<vendor>` only when nothing else installs it. **Remove** never refuses: it drops the vendor's own entries and, when a tag, a `*`, or a shared entry would still install it, writes `!<source>:<vendor>`. A dropped pin is named in the toast. A pinned vendor offers **Update to X** and **Follow latest**, an unpinned installed one **Pin this version**; a pin replaces an earlier pin rather than adding a second. A vendor the gateway installed because a provider names one of its shims names those providers (*Installed for the providers that use it: kilo-paid*) and offers no **Remove**: no config entry carries it. The trust warning is on every card that is not installed yet: a vendor installs code, not a manifest.

**Loaded shims.** The installed view lists every shim that runs, grouped by the source it came from; a shim stopped by `shims.disabled` stays, since its switch lives there. Each group head carries the source's state, version, count and any failure. A shim registered by an installed package that has no `provider.yaml` for the walk to find is filed under the distribution that provides it, carries the **Ext** badge like a source-installed one, and is read-only for the same reason. Every definition is read-only here: a built-in ships inside the package, and an installed extension is a fetched artifact that the next update would overwrite. A shim can also be **disabled** and re-enabled through `shims.disabled` — a declaration rather than a deletion, so the same definition comes back. The reason a definition is read-only is on the row.

**Vendor manifests.** A `<vendor>/provider.yaml` with no identity is a vendor manifest: the connection defaults every shim below it inherits, field by field. The inventory draws it as its own row above the shims it feeds, labelled `manifest`. Opening it shows the file beside an inheritance panel — one row per field, and one per header because `headers` merges per key — naming the shims that inherit the field and the ones that override it. While the text is edited the panel re-runs the merge against every leaf, marks the fields the edit touches and counts the shims whose effective values would change, so a `base_url` edit shows that it reaches every leaf which does not declare its own. Saving writes the file, reloads the shim sources, and names the shims whose effective values changed. An edit is validated against the manifest shape of the provider schema, so a file that grows a `name` is refused instead of becoming a shim; a manifest from a built-in or remote source is read-only with the same reason a shim there carries. A manifest is not a shim: it has no name, and it never appears in a provider picker.

![Shims page — installed](images/admin-shims.png)

!!! warning
    An installed extension runs third-party Python (`transforms.py`, a
    transport) at load time. Only add sources you trust, and prefer pinning a
    version.

## Models

The **Models** section is the model routing table: every configured model, the capabilities it declares, and the provider that serves it.

![Models section](images/admin-models.png)

- **Filters** — provider and a status facet (**All statuses**, **Usable**, **Partial**, **Unusable**, each counting the rows the other filters leave) share the first facet row; model type sits on its own row below, the way the log filters are laid out, instead of wrapping mid-group at narrow widths.
- **Badges** are icon-only; the capability name is the tooltip. A model served by more than one provider says **Multiple providers**, and the cell opens a list with each provider's own switch, weight, capability picker and **Test**. The picker draws the entry's capabilities as one dot each, in that capability's badge colour; clicking it opens a checklist of `text`, `vision`, `tools` and `reasoning`, and a hollow dot means the entry inherits the provider's own capabilities.
- **Actions** — **Test** and **⋯** appear when a row is hovered; the enable switch never hides, because it is the row's state.
- **A row opens a side panel** with the capabilities, every provider with its weight and the same capability picker, and **Edit** in the same panel — there is no separate model modal.
- **A lane, not a provider, is what the row controls close** — each provider row built from a `providers` list carries a switch that turns that one lane off for this model, and **✕** that removes the lane from the model. The switch is the lane's own flag: a provider switched off on the **Providers** page shows "provider off" beside its name and the lane switch still moves only the lane, which takes effect when the provider returns. Closing a lane narrows the model to its other lanes; removing one deletes that lane, the provider and the model's other lanes stay. The last lane is kept — a model needs one to stay routable — so the removal is refused with "turn it off, or delete the model instead", and **Enable / Disable** in the side panel is the model-wide action (every lane at once), beside **Delete**, which removes the model.
- **Provider order** — a model served by several providers lists them in the order the selector tries them. The rows can be dragged by their grip, both in the cell's **Multiple providers** list and in the side panel; the drop writes the model's `providers` list. A provider that is switched off keeps its slot.
- **Ordering** — the header stays put while the table scrolls, and a model no provider can serve sorts below the usable rows.

![Per-provider capability picker](images/admin-model-capabilities.png)

Two actions are not in the table: **+ Add Model** in the header, and **Fetch from Provider**, which asks the provider's transport for its model list — HTTP lanes query the upstream `/v1/models` endpoint, while an ACP lane reads the agent session's `model` config option — lists what it returns with checkboxes, and bulk-adds the selection with an optional name prefix. Its failure messages are diagnostic rather than generic:

- **Connection refused** — the upstream service is not running, or a firewall blocks the connection
- **Timeout** — the upstream host is not reachable from the gateway
- **DNS failure** — the Base URL hostname does not resolve

An ACP lane has no `/v1/models` URL: discovery opens a prompt-free throwaway session, reads its `model` option, closes the session, and caches a successful advertised list for five minutes. An unsigned-in agent makes the ACP lane answer `503`, which the admin route reports as an `error` with `needs_sign_in` guidance for the gateway host; an agent that advertises no model option or no values says so instead of inventing a list.

Renaming a model onto a name that already exists merges the providers instead of failing: the confirm dialog adds the new provider to `providers[]` rather than replacing the entry that already held the name. The merge is only offered when it can add a lane. One provider may serve several upstream models, so merging the same provider with a different `upstream_model` adds a second lane instead of being refused; only the exact same `(provider, upstream_model)` pair twice is refused, with `409`, leaving both models as they were — the panel shows the reason naming the lanes the target already uses.

### Model capabilities

Each model can declare capabilities that determine the available test types and are returned in the `/v1/models` response:

| Capability | Description | Badge Color |
|------------|-------------|-------------|
| `text` | Text generation | Grey |
| `vision` | Image comprehension | Magenta |
| `tools` | Function/tool calling | Cyan |
| `embedding` | Text embeddings (mutually exclusive with vision/tools) | Blue |
| `reasoning` | Extended thinking / chain-of-thought (mutually exclusive with embedding) | Lime |

The hues stay clear of the status vocabulary — red, green and orange already mean failed, healthy and warning elsewhere in the console — with one deliberate exception: reasoning is a lime green, far enough toward yellow that it does not read as the routing board's healthy dot.

### Probing a capability

Each of the four LLM capability chips in the **Edit Model** drawer carries a probe button (a pulse glyph) with a hover label. It is enabled only once the entry is saved: the server resolves the lane from the saved config, so a new model has nothing to test until its first save.

The probe sends the smallest request that exercises the capability, through the gateway's own chat route, pinned to the provider and upstream model named by the form. The request ignores the entry's current capability declaration and the pipeline's strip passes while it runs, because otherwise an image or reasoning field would be removed before the upstream ever saw it. The result is tri-state: `supported` ticks the chip (save to keep it), `unsupported` warns and leaves the chip unchanged, and `unknown` reports why it could not decide. An authentication, quota, timeout, `5xx` or a `2xx` without the expected field is never read as `unsupported`.

### Model testing

**Test** on a model row runs a quick test; the types on offer follow the declared capabilities:

| Test Type | Description | Requires |
|-----------|-------------|----------|
| Text | Simple text query | `text` |
| Vision | Image comprehension (embedded test image) | `vision` |
| Stream | Streaming text response | `text` |
| Tools | Function calling with a weather tool | `tools` |
| Embedding | POST to `/v1/embeddings`, displays dimension count | `embedding` |
| Reasoning | Text query with `reasoning_effort: "low"` | `reasoning` |

Embedding models show a single Test button, since only one test type applies.

A model served by several providers is tested against the one picked in its provider list, pinned with the `X-Rosetta-Provider-Pin` header — which the gateway honours only for admin-internal tokens. While a test runs, **Cancel** aborts it and an elapsed timer ticks beside the status. Test payloads use `max_tokens=256`. Results show the extracted reply, with collapsible sections for the raw request, the raw response body and, for a vision test, the image preview.

### Delete confirmations

Destructive operations use two confirmation patterns:

- **Provider delete** — a type-to-confirm dialog that names the cascade effects.
- **Model delete**, **API key delete** and **Clear Log** — an inline two-step confirmation: the button becomes **Sure? Yes** and reverts after 3 seconds.

## Routing

The **Routing** section answers one question per model: which lane serves it, and why. It reads the selector's own answer rather than re-deriving one — every number on the page comes from `GET /admin/api/routing/<model>`.

![Routing section](images/admin-routing.png)

- **Board** — the route in the order the selector reads it: each candidate's position, the lane and the wire format and shim behind it, a weight stepper that writes the model entry, the remaining allowance, the share it serves at, and the state with its countdown. A row can be dragged by its grip; the drop writes the model's `providers` list, so the order the board shows is the order the selector reads. Every row also carries a switch that writes the provider's own entry, so a lane can be taken out and put back without leaving the page. A lane whose provider is switched off stays on the board: it is appended after the candidates with an **Off** state, its reason in the sub-line, its switch available and its weight, drag and share inert — a lane that vanished from the page is a lane nobody notices is down. Flipping a switch keeps that row where it is; the board re-sorts on the next visit or when another model is picked.
- **Legend** — names the three dots (**serving**, **sunk**, **blocked by a refusal**) and how this model's share is made: weight × (0.25 + 0.75 × headroom) for `weighted`, the first eligible lane for `ordered`, equal turns for `rotate` and `least_used`, and the allowance alone for `pace`.
- **Decisions** — the last requests for this model from the request log: time, request id, client, chosen lane, any failover hop, status and latency. The client cell shows the API key's label with the `User-Agent` the request sent beneath it, so a row names the program that made the request, not only the key it used. A click opens the chain under the row — who asked, which lane served, and why — and a second click closes it.
- **Sessions** — one line per conversation in the model's recent log: the key label with its `User-Agent`, the lane it last reached, how many requests it made, and when. The gateway reads the conversation id the client declares — `x-opencode-session`, `x-claude-code-session-id` and the other headers a shim knows, any others named `x-<vendor>-session-id` whose value looks like an id, or the body's `metadata.user_id.session_id` / `prompt_cache_key` — and keeps only the digest in the request log. A client that declares none falls back to a digest of how its conversation opens, with the agent's own preamble skipped, and says so: two conversations in one project can share that opening and then count as one. So the count is exact for a client that names its sessions and approximate for one that does not. A line with no id at all — a row written before the column existed — falls back to the client identity and says **client group**. The line above the table states how many conversations the sampled requests hold and that two conversations with the same client and first message count as one; it also says whether the model's affinity keeps a conversation on one provider.
- **Policy** — the pane the tab opens on: the board, its legend, and the model's `routing` block in a card below them: five presets as chips (**Balanced**, **Sticky sessions**, **Priority first**, **Spread**, **Quota saver**), strategy and affinity, the sunk-lane switch, the first-token timeout, the rules as written, and the block as JSON. A preset writes the literal block an operator could have typed; a block that is no preset leaves every chip unpressed.

The remaining-allowance cell reports the window the lane is closest to exhausting, and names it in the sub-line (for example `0.00 headroom · Month`). Clicking the cell cycles through the windows the lane reports, and the tooltip lists every window with its remaining percentage and reset time. A provider with no quota probe reads **no probe**, and a probe with no reading yet reads **not measured**; either way the lane keeps its configured weight, because the share formula reads an unmeasured headroom as no penalty.

States follow the eligibility predicate, so the panel and the proxy agree by construction:

| State | Meaning |
|-------|---------|
| **Serving** | A candidate; nothing is holding it back |
| **Sunk** | Still a candidate, but a recent 429 — or a request that never got an answer — orders it last |
| **Blocked** | A provider-wide block (a keyless 429, a rotating credential whose account is out); the row counts down to its end and the board refetches when it expires |
| **Rate limited** | Continuous 429s disabled the lane until the cooldown ends — or a run of capacity refusals (`503`, `529`, `520`-`524`, or a transport failure that got no answer at all) disabled that upstream lane, leaving its siblings in rotation |
| **Spent** | The credentials are out on evidence: every one is demoted, or its freshest reading says its window is spent. The row counts down to the earliest moment one of them can serve again |
| **No credential** | The key ring has nothing usable left |
| **Starting** | A credential has not been seeded yet |
| **Off** | The provider is switched off in the Providers section, so the route does not carry the lane; the row stays after the candidates, read-only apart from its switch |

The model list on the left is the selector: a row per routable model, ordered by the moment it was last requested, with that window's request count, its provider count, the shares those providers carry and how many lanes are blocked. A lane a ladder holds out is reported separately from a provider block: the badge above the board's route rows counts the lanes held out and gives the latest of their ends, while each lane's tooltip gives that lane's own state and, when a ladder holds it, that lane's own end. The ladder belongs to one lane, so the provider's own `block` stays the credential's (`429`-only). The top row — the model requested most recently — is selected when the tab opens; a later visit keeps the model on screen. The search box narrows the list as you type. The window switch (**5h**, **24h**, **7d**, **All**) recomputes the counts and the order; five hours is the default because the tab answers what is being routed now. The list shows what `GET /admin/api/routing?window=…` returns, which is the runtime's route table rather than every key in the config document, so a model whose provider was skipped at load is not offered.

Saving the policy writes through `PUT /admin/api/routing/<model>`, which rebuilds the config — so a value the parser refuses comes back as the parser's own message, and a key the editor does not own (`rules`, `first_token_ms`) is carried through the save unchanged.

## API Keys

The **API Keys** section issues and revokes the keys that call `/v1/*`. Each key has a label, its model scope and request quota (below), a creation time and a last-used time. A new key is shown once, in full; the list keeps only its id and label. Deleting a key takes effect on the next request — no restart.

A key may also carry two limits of its own, and the list shows them as tags beside its label. **Allowed models** is a list: the field offers the models this deployment routes as a picker, and a name typed in is just as good, so a key can outlive the model it was written for. A blank field is every model; the API writes that as `["*"]`, and an explicitly empty list means *no model*. A request for any other model is refused with `403`. **Rate limit** takes the same `N/unit` string as the settings fields (`60/m`, or `30/m, 500/h` for more than one window), and every window counts separately — the minute's allowance does not buy back the hour's. A key's limit is a property of the key, not of the deployment: it is enforced whether or not **Server → Rate limiting** is on.

Both fields are validated when you save: the field that fails turns red and names the reason beneath it, and nothing is sent until both pass. The admin API validates the same two fields, so a value that reaches the store is one that parses.

The model scope holds on all three routes that take a `model` — the chat endpoints, `/v1/responses/compact` and `/v1/messages/count_tokens` — and `/v1/models` (Google's version too) answers only the models the key may call. A window allows at least one request: `0/m` is not "no limit" but a refusal of everything, so it is rejected with a hint to leave the field blank, which is how you say none.

Above the list, a collapsible **Connect** panel says how a tool reaches this gateway: the API (every format the catalog declares, grouped under its model type), the base URL, the model id, and a sample in ENV, curl, Python or Node — the ENV tab carries the Linux/macOS and Windows export lines. The values are templates (`<model-id>` where an id goes), so the panel reads the same on a gateway with one chat model and on one with every type; each value has its own copy control, and the sample block colours its tokens and copies from its top-right corner.

## Dashboard

The **Dashboard** is the landing section and reports live traffic.

![Dashboard](images/admin-dashboard.png)

**Summary cards** — Total Requests, Error Rate, Active Streams, Uptime and Tokens (24h), the last with a link to its breakdown.

**Rolling charts** — Throughput (req/s) and Latency (ms) over the last 60 seconds. With no traffic they say "No data yet" rather than drawing a flat line.

**Requests histogram** — the request log folded into buckets, with a **5h** / **24h** toggle. Success stacks on the baseline and errors cap the bar, so the height stays the request count and red only ever means errors; hovering a bucket breaks it down.

**Token usage** — clicking a token count opens a modal with prompt / completion / total, cache creation and cache read (Anthropic-style providers), reasoning tokens, and the rolling 24-hour figures.

**Per-Provider Breakdown** — requests grouped by target provider in a two-column list. **Rebuild Counters** recomputes the totals from the request log when a counter has drifted.

**Network Diagnostics** — three checks from the gateway process:

| Item | Description |
|------|-------------|
| **IP Location** | The gateway's outgoing public IP and geolocation, from an external lookup |
| **Host IP** | The Docker host's gateway IP (e.g. `172.29.0.1`), read from the container's default route via `/proc/net/route`. Only shown inside a container. |
| **Google** | Basic connectivity check to `google.com` |

## Observability

**Observability** is one panel with five views of the same traffic.

![Observability — requests](images/admin-observability.png)

| View | Shows |
|------|-------|
| **Requests** | One row per proxied call — the request log |
| **Ops Log** | Server-level events: lifecycle, config, keys, data mutations, security, health |
| **Error Dumps** | The bodies behind a failed request |
| **Profiling** | The phase profiler; opening the view arms it |
| **Capture** | Request/response capture; opening the view arms it |

### Filters

Every view shares one filter vocabulary:

- **Time** — All time, Last 1h, Last 24h, Last 7d, Last 30d, or a custom range
- **Status** — All, OK (2xx/3xx), 4xx, 5xx, or a custom code
- **Provider**, **Model**, **API Key** — the same lists the config defines

### Request rows

| Column | Description |
|--------|-------------|
| Time | Request timestamp |
| Model | Model name from the request |
| Source → Target | Source format and target provider |
| Mode | `stream`, or a blank cell for a non-streaming call |
| API Key | Label of the key that called |
| Client IP | The resolved client (see `server.trusted_proxies`). When nothing trusted resolved and the request carried `X-Forwarded-For`, the first entry of that header is shown instead, marked *unverified*; hover the cell for the peer and the raw chain |
| Status | HTTP status, colour-coded |
| Tokens | Prompt and completion counts, plus cache reads where the provider reports them |
| Duration | End to end, and output tokens per second where token usage is known |

A stream's duration is the span of the streamed body, not the time to headers, so the rate beside it reflects what the client actually waited for.

**Pause refresh** freezes the list while you read it. **Clear Log** empties the view behind an inline confirmation.

### Error dumps

An error dump opens full screen at `#dump/<id>` — behind the same login gate as the rest of the panel — with copy and download per section, and a bulk selection (**select all**, **invert**) scoped to the filtered result rather than the page. The header box reflects the rows the filter leaves.

### Server ops log

The ops log records mutations and security events with structured metadata.

#### Event categories

| Category | Event Types | Description |
|----------|-------------|-------------|
| Lifecycle | `startup`, `shutdown` | Server start and graceful stop |
| Configuration | `config_reload`, `admin_setup` | Config hot-reload, admin panel init |
| API Keys | `key_create`, `key_update`, `key_delete`, `key_rotate` | Key management operations |
| Data Mutations | `data_cleared`, `data_cleanup`, `data_trimmed`, `data_vacuumed`, `data_rebuilt` | Database maintenance operations |
| Security | `password_changed`, `token_rotated`, `session_logout_all` | Authentication and session events |
| Extensions | `extension_cli_install`, `extension_remove`, `extension_update` | An administrator installed a program an extension declares, removed an extension with its programs (paths deleted and kept), or updated one (versions before and after); no environment or install output |
| Health | `health_status_change` | Provider health state changes |

#### Severity levels

- **info** — non-destructive operations (key creation, config reload, vacuum)
- **warning** — destructive data mutations (clear, trim, cleanup) and security events (password change, token rotation)

An operation that fails is recorded with elevated severity automatically.

#### Source filtering

| Source | Operations |
|--------|-----------|
| `admin` | Admin panel actions (clear data, session logout) |
| `auth` | Password change, token rotation |
| `keys` | API key create/update/delete/rotate |
| `persistence` | Background prune, periodic cleanup |
| `gateway` | Startup, shutdown |
| `config` | Configuration reload |

#### ops_log vs request_log

The **request log** records every proxy request (high volume, traffic-focused). The **ops log** records mutations and security events (low volume, audit-focused). They are queried independently, and auto-refresh follows the active view.

### Retention

Retention lives in **Settings → Logging & data** and applies per store — request log, error dumps and the ops log each have their own cap and age:

- **Count-based**: the maximum number of entries to keep (the oldest are pruned)
- **Age-based**: entries older than a threshold are cleaned up

Both thresholds apply independently — whichever triggers first wins.

### Background jobs

A destructive action no longer blocks the panel. Clearing the request log, a cleanup by age or date range, a trim to the retention caps, a VACUUM, and deleting the error dumps selected on the dashboard all return immediately with a job id; the **Jobs** page shows each one as it runs.

**Jobs** is its own rail section rather than a view of Observability. The routes behind it belong to the observability panel, so disabling Observability hides **Jobs** as well.

The board has two views. **Requests** holds the reserved `batch.*` namespace — request work such as the Batch API. **Ops** holds gateway maintenance: clear, cleanup, trim, VACUUM, counter rebuild and the deletion of selected error dumps. A job's `lane` is the worker queue, not a category, and the split runs as a SQL predicate, so a busy Ops history cannot push request work off the page. The board reads the selected view through `GET /admin/api/jobs?category=requests` or `?category=ops`; any other value is a 400. The state filter — **All**, **Active** and **Failed** — applies inside the selected view, and the header counts what that view holds (`6 jobs · 0 active`). Timestamps read like the request log's, with the raw ISO value in the tooltip.

- The rows a clear or cleanup targets stop being returned by every read the moment the job is queued, so the lists and the counts update immediately. The rows themselves are deleted in batches afterwards.
- A selection of error dumps hides nothing on the server: an id set is not a time window, so the table drops the selected rows from its own view while the job runs and refreshes when the job ends. Its id set is also its dedupe key — clicking the same selection again while the job is active returns that job, not a second one.
- Progress is per row (`5,000 / 20,000 rows`), and every batch is a point where the job can stop: **Cancel** takes effect between batches, never mid-statement. A cancel before or after a partial delete restores the rows that remain; a cancelled job is final and offers no action, so submit the operation again.
- A failed job releases its hidden rows too and offers **Retry**; retry re-hides the window recorded at enqueue and deletes only that window, so a row written after the clear request survives. A second **Clear** while the first is still queued moves its cutoff forward; once the job is running, the first cutoff stands. There is no separate Unhide action: when a job ends, its reservation ends with it.
- A job whose recorded window is missing is refused with a 409 rather than deleting rows that no read is hiding. At startup the gateway repairs terminal jobs from an earlier release, releasing their ranges and backfilling the window Retry needs.
- **Trim to cap** and **Vacuum** are jobs too, but hide nothing: their target is disk maintenance rather than a time window the operator asked to disappear. Vacuum cannot be interrupted once it starts, so it runs last.
- The dashboard's request total is the **lifetime** count and is never reset by clearing records; the footer's `ok:` segment shows how many rows the log currently holds. Counters rebuild only after an operation removed request-log rows; an empty cleanup, or one that touched only ops-log or error-dump rows, leaves them unchanged.

## Settings

**Settings** is a full-width console with a left sub-nav, not a drawer of cards. Each line is one setting and the control is sized to its content instead of stretched across the page. Server-scoped groups save on change; the groups that touch the database keep an explicit **Save**.

![Settings — security](images/admin-settings-security.png)

| Pane | Holds |
|------|-------|
| **Appearance** | Colour scheme, mode, language, model type names, auto-refresh interval and the theme override |
| **Behavior** | Console output level, error detail, credential reveal, the global proxy URL |
| **Rate limiting** | Switch, algorithm (sliding window, token bucket, fixed window, GCRA) and scope (global, per IP, per key, per model) |
| **Logging & data** | Request log cap and age, error dump cap, export and cleanup, ops log retention |
| **Security** | Admin token and its rotation, **Logout All**, the password form and the session lifetimes |
| **Shims** | Declared sources and the loaded-shim inventory |
| **About** | Config file path, versions and links |

The **global proxy URL** lives here rather than on the Providers page: it is server-scoped, and it applies to every provider that does not override it.

### Theme override

**Appearance → Theme override** appends CSS to the admin page after the built-in schemes and after any downstream fragment. It saves to `server.admin_custom_css` and applies on save and on every later page load, so an operator can restyle the panel from the console instead of shipping a `custom_head` from code. A rule that sets a theme token needs the scheme's own selector.

### Session lifetimes

**Security → Sessions** holds two answers, and only one of them applies to a given session:

- **Sign out after inactivity** — the window a session slides on every authenticated request (`server.admin_session.idle_minutes`, default 30, `0` = never). The panel's own idle timer reads the same number.
- **Stay signed in for** — the persistent-cookie lifetime a remembered sign-in gets (`server.admin_session.remember_days`, default 30, `0` = the login page does not offer it). A remembered session ignores the idle window and ends at its own lifetime.

Both apply on the next request, and both are reported by `/admin/api/auth-check` before sign-in, so the login card can say which one is in force.

## Themes

The panel ships three colour schemes, **Minimal**, **Emerald** and **TypeSafe**, each in a light and a dark mode. The rail's mode button cycles light / dark / system, and **Settings → Appearance** carries the same choice as selects. The choice is stored per browser profile in `localStorage` (`llm-rosetta-scheme` and `llm-rosetta-mode`) and applied before the first paint, so a stored scheme does not flash the default. The login card carries the same mode and language buttons, because both live in `localStorage` and a login page in the wrong language is otherwise a dead end.

**TypeSafe** is the square one: every corner the scheme owns is 0 — cards, panels, dialogs, both drawers — while controls keep the shared 2 px corner and a status tag keeps its pill (`--radius-pill`: 20 px in minimal, 10 px in emerald, 10 px in TypeSafe). It paints a neutral grey scale (`#fefefe` page, `#f7f7f7` surface, `#efefef` hovered row, `#1e1e1e` text in light; `#0b0b0b`, `#101010`, `#161616` and `#ededed` in dark) and carries TypeSafe's magenta as its accent: `#d45bb6` in light with `#161616` ink on an accented fill (5.15:1) and `#f386a1` in dark with `#0b0b0b` (8.19:1). A card's frame is 1 px black (`#161616`) in light mode and the hairline grey (`#262626`) in dark, because a black frame on `#0b0b0b` is invisible. The 32 px grid behind the content column is the shell's, not the scheme's — no scheme paints a second one.

A tag's colour is a `--tag-*` ink, not the semantic token it represents: the tag paints its text in the ink and derives its fill as `color-mix(in srgb, currentColor 8%, transparent)`, so what has to reach WCAG AA is the ink against its own tint. Measured that way on every seat a tag can land on — the page (`--bg`), a card (`--surface`) and a hovered row (`--surface-2`) — at `--fs-micro` (10.5 px), every variant in every scheme and mode clears 4.5:1, the lowest 4.60:1; before that change eight of the ten variants failed in minimal light and nine in emerald light, and a value tuned on a card alone still read 4.43 on a hovered row. The semantic tokens (`--pos`, `--neg`, `--warn`, `--info`, `--accent`) keep their other jobs: dots, borders, danger fills and the focus ring. `--text-muted`, the quiet grey used for group labels and table headers, is measured the same way against the strictest surface it lands on (`--surface-2`) and clears 4.5:1 in all six scheme/mode cells.

That floor also settled the second tier. At 4.5:1 a grey on a near-white surface necessarily sits close to the next tier down, so the new `--text-muted` values collapsed into `--text-dim` — minimal light ran `#6b6b6b` at 5.33:1 against `#666` at 5.74, 0.41 apart, which no eye separates. `--text-dim` moved with it, and the three tiers are now measurable on `--surface-2`: text / dim / muted read 16.44 / 7.17 / 4.89 in minimal light (`#171717` / `#525252` / `#6b6b6b`), 15.85 / 6.98 / 4.70 in emerald light, 14.50 / 7.24 / 4.85 in TypeSafe light — and 16.13 / 7.05 / 4.78, 13.79 / 7.61 / 5.21, 15.46 / 7.17 / 5.24 in the three dark modes.

A scheme declares token values only; the components decide where those values land. If you are adding a scheme, see [Admin Themes](../contributing/admin-themes.md): the contract is enforced by `make test-js`, and `make theme-matrix` renders every scheme × mode × width against a live panel and saves screenshots.

## Authentication

The admin panel does **not** require the gateway API key.

Set `server.admin_password` in your config to enable built-in password protection for the admin panel:

```jsonc
{ "server": { "admin_password": "${ADMIN_PASSWORD}" } }
```

See [Configuration — Admin Panel Security](configuration.md#admin-panel-security) for details.

With password protection enabled, the console shows a login card: the product mark, one password field with a reveal button, a Caps Lock hint and a submit button that goes busy. A **Stay signed in** checkbox appears only when the gateway offers it, and it follows the last choice. The server's own message is shown verbatim, so a lockout names its remaining seconds instead of "Invalid password".

![Login card](images/admin-login.png)

!!! info "No content flash"
    While the browser verifies the stored session, the admin UI stays hidden (`body.auth-pending`) until authentication is confirmed. This prevents a brief flash of the interface before the login card appears.

- Authentication uses **HttpOnly + SameSite=Lax** session cookies with `Path=/admin` — no token is exposed to JavaScript.
- Without **Stay signed in**, the cookie dies with the browser and the session ends after the idle window (default 30 minutes without activity; mouse movement, keyboard input, scrolling and clicks all count).
- With it, the cookie carries a `Max-Age` of the remembered lifetime (default 30 days) and the session ignores the idle window — "stay signed in" and "idle timeout" are two promises, so only one applies to a given session.
- A **Logout** button sits in the rail footer. A password change mints the replacement session with the lifetime the user asked for, so remembering survives it.
- Sessions live in memory: a gateway restart ends every one, remembered or not.
- For programmatic API access, the `X-Admin-Token` header is still accepted as a fallback.

Alternatively, protect the admin panel using a reverse proxy:

- **Caddy**: Use `basicauth` directive
- **Nginx**: Use `auth_basic` directive
- **Traefik**: Use BasicAuth middleware

Gateway API keys (managed in the **API Keys** section) protect AI request endpoints (`/v1/*`). See [Configuration — Gateway API Keys](configuration.md#gateway-api-keys) for details.

## Updates { #updates }

The console can say that a newer release exists, show what changed, and install it without leaving the panel.

**The bubble.** The gateway asks the package index for the newest release once every six hours (`server.update_check`), and while one is newer than the running version a small pill sits in the top-right corner — `v0.15.0 available`. A click opens the details: what is running, what is available, a link to the full changelog on Read the Docs in the interface language, and **Update now**.

**Updating.** **Update now** runs `pip install --upgrade` for the distributions that publish that release, then replaces the process image with the same command line. The PID survives, so a systemd unit or a container restart policy is not what brings the gateway back. The panel polls `/health` and reloads itself when the new version answers; if the install fails, the old version keeps serving and pip's reason is shown.

Two installations are refused, with the reason in the bubble:

- an **editable install** (a source checkout) — pip would replace the working tree's package with an index release;
- an interpreter without `pip`, or `server.self_update: false` in the configuration file.

Inside a container the installed version survives until the container is recreated; a new image is the durable path.

**The changelog dialog.** The first time the panel loads after an update, it opens the new release's notes, read from a changelog file shipped inside the wheel. **Close** only closes it — the dialog returns on the next load; **Don't show again** remembers the version in `localStorage` and stops it coming back. A build without the bundled file — a source checkout that never ran `scripts/dev/sync_changelog.py` — shows no dialog at all.

## Internationalization

The console supports English and Chinese (中文). The language button sits in the rail footer, and on the login card. Every interface string — tooltips, placeholders, aria-labels and toasts included — goes through the translation layer, and the selection persists in `localStorage`.

Model type names are the exception, and they have their own switch: the panel spells a type the way the API does (`llm`, `embeddings`, `rerank`, `decisions`) on every surface — badges, warning rows, facets, type radios and model rows — and the hover carries the localized word. **Settings → Appearance → Model type names** flips the two, so an operator who prefers the words on screen to follow the language gets them there, with the English on the hover instead. The default is English. The **Docs** link in About follows the interface language as well: Chinese opens `/zh-cn/latest/` on Read the Docs rather than the site root's English redirect.

!!! note "Chinese label update"
    The Chinese translation for "provider" was updated from **服务商** to **服务方** to better reflect the local usage convention.

## Data Persistence

Metrics and request log data are persisted in SQLite files under the ROOT's `data/` directory, beside the config file:

```
~/.local/share/llm-rosetta/
    config.jsonc
    data/
        gateway.db    # SQLite database — request log + metrics (WAL mode)
        keys.db       # gateway API keys
```

`<ROOT>` is `%LOCALAPPDATA%\llm-rosetta` on Windows and `~/Library/Application Support/llm-rosetta` on macOS; see [Paths and the ROOT](paths.md).

### How it works

- **Request log** entries are written directly to `gateway.db` on each request
- **Metrics counters** are saved to `gateway.db` after each update
- On **startup**, persisted data is loaded back — metrics and logs survive restarts
- **WAL mode** ensures crash-safe writes without blocking reads

### Retention

Up to **5,000** request log entries are retained. When the limit is reached, the oldest entries are automatically pruned.

### Legacy migration

On first startup, if `request_log.jsonl` or `metrics.json` exist in the data directory from a previous installation, they are automatically imported into `gateway.db` and renamed to `*.migrated`.

## Accessing Host Services from Docker

When the gateway runs inside a Docker container and needs to reach a service on the host machine (e.g. another API proxy listening on `localhost:44501`), you cannot use `127.0.0.1` as the Base URL — that refers to the container itself.

Instead, use the **Host IP** shown in the Dashboard's Network Diagnostics section. This is the Docker bridge gateway address (typically `172.x.0.1`) and is automatically detected from the container's default route. The provider proxy URL placeholder in the admin panel dynamically shows this detected IP so you can copy it directly.

### Firewall configuration (ufw)

If the host runs `ufw`, Docker container traffic is blocked by default even though the container and host share a bridge network. You need to explicitly allow the Docker subnet.

The recommended approach is to allow the entire Docker private address range (`172.16.0.0/12`) in one rule. This covers all Docker networks — default bridge, compose-created networks, and any future networks — so you never have to add per-network rules:

```bash
sudo ufw allow from 172.16.0.0/12 comment 'Docker all subnets'
```

This is safe because `172.16.0.0/12` is an [RFC 1918](https://datatracker.ietf.org/doc/html/rfc1918) private address range that is not routable on the public internet. Only containers running on the same host can use these addresses.

!!! warning "Why per-network rules are fragile"
    Docker assigns subnets dynamically. If you only allow a specific `/16` (e.g. `172.29.0.0/16`), a container started with `docker run` instead of `docker compose` may land on a different subnet (e.g. `172.17.0.0/16`) and lose access to host services. The `/12` rule avoids this entirely.

If the firewall is blocking traffic, "Fetch from Provider" and model tests will show timeout errors. Check the Network Diagnostics Host IP and add the corresponding ufw rule to resolve it.

## Caching / Reverse Proxy

The admin panel sets `Cache-Control: no-cache, no-store, must-revalidate` on all `/admin/api/*` responses. This prevents aggressive reverse proxy caches (e.g. Caddy with the Souin plugin) from serving stale dashboard metrics or request log data.

Model test polling also uses POST requests instead of GET, which avoids being cached by intermediaries.

## Mobile / Responsive

The console is responsive — below 900 px the rail becomes a top bar, the settings sub-nav folds into a bar above the pane, and data tables scroll horizontally so no column is clipped.

Both navigation strips **wrap** rather than scroll: at 390 px the rail lays its eight sections out in two rows and measures 380 px wide with no horizontal scroll, its last item fully visible, and the settings bar wraps the same way (measured 304 px wide). A strip that scrolls is a strip that hides its end, and the phone has no scrollbar to say so. The rail's clock is hidden below 600 px — it takes a whole row above the content, and the same server time is on the observability header — and every touch target clears 24 px: row checkboxes, the rail's action buttons, the settings links, a copyable code chip and the test menu's caret. Tables keep their horizontal scroll.

Provider logos are fetched **by the gateway**, not by the browser: an `<img>` points at `/admin/api/logo?src=…`, which answers only hosts the configuration names — the built-in set plus the providers' own logo URLs — and rejects anything else, so opening the console contacts no third party. Static assets (CSS, JS, the HTML shell) carry an `ETag`, `Cache-Control: no-cache`, `Vary: Accept-Encoding` and gzip, and answer `304` when nothing changed.
