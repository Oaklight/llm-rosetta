---
title: "Manage models"
---


## Models

The **Models** section is the model routing table: every configured model, the capabilities it declares, and the provider that serves it.

![Models section](/assets/en/gateway/images/admin-models.png)

- **Filters** — provider and a status facet (**All statuses**, **Usable**, **Partial**, **Unusable**, each counting the rows the other filters leave) share the first facet row; model type sits on its own row below, the way the log filters are laid out, instead of wrapping mid-group at narrow widths.
- **Badges** are icon-only; the capability name is the tooltip. A model served by more than one provider says **Multiple providers**, and the cell opens a list with each provider's own switch, weight, capability picker and **Test**. The picker draws the entry's capabilities as one dot each, in that capability's badge colour; clicking it opens a checklist of `text`, `vision`, `tools` and `reasoning`, and a hollow dot means the entry inherits the provider's own capabilities.
- **Actions** — **Test** and **⋯** appear when a row is hovered; the enable switch never hides, because it is the row's state.
- **A row opens a side panel** with the capabilities, every provider with its weight and the same capability picker, and **Edit** in the same panel — there is no separate model modal.
- **A lane, not a provider, is what the row controls close** — each provider row built from a `providers` list carries a switch that turns that one lane off for this model, and **** that removes the lane from the model. The switch is the lane's own flag: a provider switched off on the **Providers** page shows "provider off" beside its name and the lane switch still moves only the lane, which takes effect when the provider returns. Closing a lane narrows the model to its other lanes; removing one deletes that lane, the provider and the model's other lanes stay. The last lane is kept — a model needs one to stay routable — so the removal is refused with "turn it off, or delete the model instead", and **Enable / Disable** in the side panel is the model-wide action (every lane at once), beside **Delete**, which removes the model.
- **Provider order** — a model served by several providers lists them in the order the selector tries them. The rows can be dragged by their grip, both in the cell's **Multiple providers** list and in the side panel; the drop writes the model's `providers` list. A provider that is switched off keeps its slot.
- **Ordering** — the header stays put while the table scrolls, and a model no provider can serve sorts below the usable rows.

![Per-provider capability picker](/assets/en/gateway/images/admin-model-capabilities.png)

Two actions are not in the table: **+ Add Model** in the header, and **Fetch from Provider**, which asks the provider's transport for its model list — HTTP lanes query the upstream `/v1/models` endpoint, while an ACP lane reads the agent session's `model` config option — lists what it returns with checkboxes, and bulk-adds the selection with an optional name prefix. Its failure messages are diagnostic rather than generic:

- **Connection refused** — the upstream service is not running, or a firewall blocks the connection
- **Timeout** — the upstream host is not reachable from the gateway
- **DNS failure** — the Base URL hostname does not resolve

An ACP lane has no `/v1/models` URL: discovery opens a prompt-free throwaway session, reads its `model` option, closes the session, and caches a successful advertised list for five minutes. An unsigned-in agent makes the ACP lane answer `503`, which the admin route reports as an `error` with `needs_sign_in` guidance for the gateway host; an agent that advertises no model option or no values says so instead of inventing a list. See [Model discovery](../guide/providers/antigravity/#model-discovery).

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
