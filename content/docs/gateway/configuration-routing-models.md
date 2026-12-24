---
title: "Model routing"
---


## Model Routing

The `models` section maps model names to providers:

```jsonc
"models": {
  "gpt-6.2-sol": "my-openai",
  "claude-sonnet-5-6": "my-anthropic",
  "gemini-3.8-flash": "my-google"
}
```

When a request arrives with `"model": "claude-sonnet-5-6"`, the gateway looks up `my-anthropic` and forwards accordingly.

### Model Capabilities

Models can optionally declare capabilities using the dict format:

```jsonc
"models": {
  "gpt-6.2-sol": { "provider": "my-openai", "capabilities": ["text", "vision", "tools"] },
  "gemini-3.8-flash": { "provider": "my-google", "capabilities": ["text", "tools"] }
}
```

Available capabilities: `text`, `vision`, `tools`, `embedding`, `reasoning`. If not specified, defaults to `["text"]`. Note that `embedding` is mutually exclusive with `vision`/`tools`, and `reasoning` is mutually exclusive with `embedding`.

Capabilities are displayed in the [admin panel](admin-panel/) and can be edited there.

### Routing Strategy

A multi-provider model chooses between its providers with a `routing` block:

```jsonc
"models": {
  "gpt-6.2-sol": {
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
including in tier 1. See the [Architecture Guide](../contributing/architecture/).

### Quota Failover

`failover_on_error` (per model, default `true`) serves a request from another
provider of the same model when the serving provider refuses; set it to `false`
to opt the model out. `failover_on_quota` is the older spelling of the same flag
and is still read, so an existing config keeps working.

```jsonc
"models": {
  "gpt-6.2-sol": {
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

A request that carries an image needs `vision`, one that declares tools needs `tools`, and one that asks for a reasoning effort needs `reasoning`. An entry whose list lacks a needed capability is not a candidate **for that request**, and stays a candidate for every other one. An entry that declares nothing inherits the provider's own capabilities, so a config without the field behaves exactly as before. When every candidate lacks the capability the route answers `400` and names it — a retry cannot add one. The model drawer has the same field on each provider row; blank means inherit ([admin panel](admin-panel/)).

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
