---
title: "Settings and maintenance"
---


## Settings

**Settings** is a full-width console with a left sub-nav, not a drawer of cards. Each line is one setting and the control is sized to its content instead of stretched across the page. Server-scoped groups save on change; the groups that touch the database keep an explicit **Save**.

![Settings — security](/assets/en/gateway/images/admin-settings-security.png)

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

A scheme declares token values only; the components decide where those values land. If you are adding a scheme, see [Admin Themes](../contributing/admin-themes/): the contract is enforced by `make test-js`, and `make theme-matrix` renders every scheme × mode × width against a live panel and saves screenshots.
## Updates { #updates }

The console can say that a newer release exists, show what changed, and install it without leaving the panel.

**The bubble.** The gateway asks the package index for the newest release once every six hours (`server.update_check`), and while one is newer than the running version a small pill sits in the top-right corner — `v0.14.4 available`. A click opens the details: what is running, what is available, a link to the full changelog on Read the Docs in the interface language, and **Update now**.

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

`<ROOT>` is `%LOCALAPPDATA%\llm-rosetta` on Windows and `~/Library/Application Support/llm-rosetta` on macOS; see [Paths and the ROOT](paths/).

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
