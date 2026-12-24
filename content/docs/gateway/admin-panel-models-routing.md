---
title: "Manage routing"
---


## Routing

The **Routing** section answers one question per model: which lane serves it, and why. It reads the selector's own answer rather than re-deriving one — every number on the page comes from `GET /admin/api/routing/<model>`.

![Routing section](/assets/en/gateway/images/admin-routing.png)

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
