---
title: "Intermediate representation"
---


The IR is the shared representation between API formats. It preserves representable semantics and provides space for provider-specific data.

## Provider-Specific Data Preservation

LLM-Rosetta separates portable IR data, durable provider passthrough data, and per-conversion context state:

| Layer | Lifetime | Purpose |
|-------|----------|---------|
| Portable IR (`Message`, content parts, tools, reasoning) | Serializable and reusable | Semantics that can be translated between provider formats |
| `ProviderPassthroughEvent` / `ProviderPassthroughItem` | Serializable and reusable | Opaque provider-native chunks or items that have no portable representation |
| `ConversionContext` / `StreamContext` | One conversion pipeline | Warnings, options, echo fields, original IDs/status/annotations, and state used while reconstructing a response |

`ProviderPassthroughEvent` carries provider-native streaming chunks. `ProviderPassthroughItem` carries non-stream request/history items, while `IRResponse.provider_passthrough_items` stores independent non-stream output items together with their original positions.

Passthrough data is tagged with a converter dialect such as `open_responses` or `messages`. A matching target dialect restores a copied native payload. A different target format drops the item; semantic items produce a conversion warning, while lifecycle/heartbeat stream events are dropped silently to avoid warning floods.

`ConversionContext` remains necessary because it serves a different role. It is an ephemeral side channel for a single request/response pipeline and is not serialized into conversation history. Provider passthrough carriers are durable IR data that can survive caching, persistence, and a later HTTP request.

### Stream Dispatch

The base `stream_response_to_provider()` implementation uses a class-level dispatch table (`_TO_P_DISPATCH`) to route IR stream events to handler methods. Provider converters customize behavior through the `_post_process_to_provider()` hook rather than reimplementing the dispatch logic.

## Design Philosophy: Why Everything Goes Through IR

The conversion pipeline uses IR by default, including same-format conversion. The facade also offers an explicit baseline mode for same-format passthrough. The project started as (and still primarily is) a translation library, and the gateway's core value is built on top of that: cross-format conversion is what makes it more than just another proxy.

Same-format IR round-trip is the most basic fidelity check. If we can't round-trip a single format without information loss, then cross-format translation doesn't stand a chance either. That's the main reason everything goes through IR, and the conversion overhead has been kept low enough that it hasn't been a practical issue.

Before `25924518` (Aug 2026) the pipeline had no `baseline` mode at all. We added it, together with a fidelity checker, so that translation problems surface **synchronously**: the same request runs through both the IR path and `baseline`, and the two outputs are diffed to catch round-trip regressions. `baseline` is a diagnostic mode for finding translation problems — not a production path.

This is a standing design decision, not an implementation detail: **the gateway never shortcuts same-format routes — every request still converts through IR.** `baseline` exists only to surface translation problems synchronously; there is deliberately no path that skips IR. `prefer_same_format` affects only *which* upstream provider is chosen for a model — it never bypasses IR conversion, and its tier-1 case (same shim and endpoint as the anchor) is a failover ordering, not a shortcut. The preference is tiered and relative to an **anchor** — the provider routing would pick with the flag off; the tiers realign to the client's format within the anchor's endpoint, then its account, then any provider, and the account is derived from the credential source rather than declared. Decision record: [#577, comment](https://github.com/Oaklight/llm-rosetta/issues/577#issuecomment-5461182245).

The same-format notion those decisions rest on is one named property, `ConversionPipeline._same_format`, computed on access from the two provider specs the caller passed (already canonicalized) rather than re-derived from a format string at each site. It gates `baseline` and the intrinsic shortcut. Note it compares *specs*, not converters: a bare `chat_completions` source and a `deepseek--chat_completions` target share a converter class but are deliberately not the same spec, because treating them as one would skip the target shim's IR-level traits (its reasoning config, its transforms) — exactly what a caller targeting a shim expects to get.

Intrinsic (provider-hosted) server tools are gated by the **target shim**, never by the format name. `resolve_intrinsic_tools` reads `ToolsConfig.intrinsic_tools` off the *resolved* shim, and resolves a shim name first, so the gateway's `target_shim=route.shim_name` behaves identically to the library's shim object. Whether a client format can name a server tool natively is likewise a property of the **converter** (`BaseConverter._SUPPORTS_NATIVE_SERVER_TOOLS`), not a hard-coded format string: Chat Completions sets it `False`, which is what enables promotion of a plain function named after a supported kind.

## Intrinsic Tools Are Derived Tool Calls

An intrinsic (provider-hosted) tool is an ordinary tool call with one extra parameter, not a parallel type system. The IR carries it on the same parts a client tool uses: `ToolCallPart` / `ToolResultPart` with `tool_type="intrinsic"`, `ToolDefinition` with `type="intrinsic"`, and the streaming `ToolCallStartEvent` / `ToolCallDeltaEvent` / `ToolResultEvent`. The kind (`web_search`, `code_execution`, `google_search`, ...) is the first-class field `intrinsic_kind`, read through `intrinsic_kind_of()`, which falls back to the legacy `provider_metadata` / `metadata` spelling. Everything else a tool call has (`tool_call_id`, `tool_input`, `result`, `tool_group`, `cache_hint`, `provider_metadata`) is inherited unchanged. The kind is never inferred from a tool name.

**Identity and pairing.** A call and its result pair by `tool_call_id`, never by kind. Two calls of one kind in a turn are two calls.

**One decision per leg.**

| Part | Leg | Policy |
| --- | --- | --- |
| Definition | request | Kept or dropped by the target shim's `ToolsConfig.intrinsic_tools`. Never degraded to a function: the model would call something the client cannot run. |
| Call + result | request history | The target converter says whether it can replay the call (`intrinsic_renderable(kind, fields, leg="history")`, plus `intrinsic_requires_result`). If it can, the pair is written natively. If it cannot, `degrade_intrinsic_history` rewrites the call **and** its result, together, into an ordinary function pair. |
| Call + result | response, stream | Never degraded: a response is a call the client did not run, so handing it over as a client call would tell the client to execute something it never asked for. A part the target cannot render goes to `dropped_intrinsic_call` / `dropped_intrinsic_result` — empty, plus a warning naming the kind. |

The rule lives in the base template, not one converter at a time, so it cannot
hold for some dialects and not others. Measured per dialect (a foreign kind on
each leg):

| dialect | history | response | stream |
| --- | --- | --- | --- |
| messages | degrade | drop | drop |
| google_generate | degrade | drop | drop |
| google_interactions | degrade | drop | drop |
| open_responses | degrade | drop | drop |
| chat_completions | degrade | drop | drop |

`chat_completions` degrades on the history leg even though it has no server-tool
vocabulary at all: a history pair the client already saw is context, and a
function call named after the kind carries it. On the other two legs it drops,
like everyone else; its stream writer records the drop on the stream context so
the arguments delta and the finish flush go with the call rather than leaking
after a start that was never written.

The history pass runs after `resolve_intrinsic_tools` and before `qualify_tool_names`, on same-format routes too. A degraded pair is marked `provider_metadata["_downgraded_from"] = {"type": "intrinsic", "kind": ...}`, takes a name-safe function name derived from the kind (qualified `{kind}_intrinsic` when the client already declared a function of that name), and is reported once in the conversion warnings. After the pass the pair is an ordinary function call, so pairing, orphan repair and name qualification are the ordinary tool flows.

**Converters.** `BaseToolOps` owns the dispatch (`ir_tool_call_to_p`, `ir_tool_result_to_p`); a converter overrides only hooks: `intrinsic_renderable`, `ir_intrinsic_call_to_p`, `ir_intrinsic_result_to_p`, `intrinsic_requires_result`. A hook that returns nothing falls back to the converter's ordinary client path. A converter keeps its own kind tables and native shapes, and nothing else about intrinsics.

**Native fidelity.** `metadata["_native"]` and provider signatures are valid only for their origin provider (`converters/base/helpers/opaque.py`). A foreign one is dropped, or replaced by the target's required placeholder.

**Server-tool ids.** A native server item must carry its target's id prefix (Anthropic `srvtoolu_`, OpenAI `ws_` / `ci_`). `prefixed_tool_call_id` adds it deterministically and leaves an id that already has it alone, so a call and its result stay paired and a same-dialect replay is unchanged.

**What crosses formats.** Every cross-format path was replayed against the live upstreams (Anthropic, OpenAI Responses, Google Interactions); each of the twelve pairs of the matrix answers `200`. A pair crosses natively when the target has the same kind and the IR carries every field the target requires, and as a function pair otherwise (an Anthropic `encrypted_content` or an OpenAI `container_id` cannot be invented). There is no semantic equivalence table between kinds such as `web_search` and `google_search`: kinds are asserted per provider, from what each upstream was measured to accept.

Replay is deliberately lenient on signatures: Google Interactions accepts a `google_search` history with either signature removed, so a result signature is not carried.

## Citations Across Dialects

A citation is an annotation of text the model wrote: which source it drew on, and
often which span. Every dialect has such a thing and no two spell it the same
way, so it gets the same treatment as the tools above — a first-class IR part
with a discriminator, one shared field set, and per-dialect tables.

**The IR part.** `CitationPart` carries `citation_type`, the fields every dialect
shares (`url`, `title`, `cited_text`, `start_index`, `end_index`) flat on the
part, and a dialect's own locator fields under `provider_metadata`, keyed by
provider. Reads go through `converters/base/helpers/citations.py`
(`citation_type_of`, one accessor per shared field), never through the shape of
the fields. The pre-2026 spelling, which nested the shared fields under
`url_citation` / `text_citation` and carried no kind, is still **read** and never
written — the same one-spelling rule `tool_group` and `intrinsic_kind` follow.

**The vocabularies.**

| dialect | native form | kinds |
| --- | --- | --- |
| chat_completions | `message.annotations[]`, payload nested under `url_citation` | `url_citation` |
| open_responses | content-part `annotations[]`, flat | `url_citation`, `file_citation`, `container_file_citation` |
| google_interactions | content-part `annotations[]`, flat, snake_case | `url_citation` |
| google_generate | candidate-level `groundingMetadata` (chunks + supports) | sources as `url_citation` |
| messages | `citations[]` inside the text block they annotate | its own five: `char_location`, `page_location`, `content_block_location`, `search_result_location`, `web_search_result_location` |

Two of those share a shape exactly: the Responses API and Interactions both send
`{start_index, end_index, url, title, type: "url_citation"}`, flat. That pair
converts losslessly; the rest map through the shared fields.

**What converts, measured.** Every dialect's URL-bearing citation converts to the
other four. The one cell that does not is a foreign citation *into* Anthropic,
and it is a property of that API rather than a missing writer: its request
validator accepts exactly the five tags above — `url_citation` and
`text_citation` are rejected outright — and requires each citation to point at a
document or `search_result` block the message carries, or at an `encrypted_index`
the provider itself issued. Nothing else can be constructed honestly, so the
writer returns nothing and the caller reports the drop. In the other direction
Anthropic's reader exports its URL-bearing kinds, so an Anthropic citation can
leave for any other dialect; nothing comes back.

**Structure is per dialect.** Anthropic embeds citations in the text block they
annotate, so the reader splits them into their own parts and the writers hang
them back on the preceding text block. Google has no annotation at all: its
citations are the candidate's `groundingMetadata`, rebuilt from the parts
(sources become chunks, spans become the supports that index into them), while
its search-level metadata — the queries and the rendered entry point — is not a
citation and rides the message or the finish event once.

**Streaming.** A streamed citation is a `citation_delta` event carrying the same
part, emitted where the provider reported it rather than deferred: a candidate
that produced no text still carries its sources. Each dialect feeds it from its
own carrier (`citations_delta`, `response.output_text.annotation.added`,
`text_annotation_delta`, or Google's chunk-level metadata) and the base converter
answers it by default with a warning, so a dialect with no carrier reports the
loss rather than dropping it silently.

**Losses are reported.** A citation a target cannot render — a document citation
aimed at a dialect that only knows URLs, a citation with no text block to hang
off — goes through `report_dropped_citation`, which prefers the conversion's
warning sink and always writes the log line.
