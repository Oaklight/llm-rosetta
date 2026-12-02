---
title: Tool Search
---

# Tool Search

Tool search lets a model load tool definitions on demand instead of carrying
every schema in the request. The client declares one *search tool* and marks
the rest as deferred; the model calls the search, receives the definitions it
needs, and calls one of them on the next step.

Only two client dialects have the construct:

- **Open Responses** — `{"type": "tool_search"}`, with `execution` `"server"`
  (the provider runs the search) or `"client"` (the client answers it). A tool
  to load on demand carries `"defer_loading": true`, and a namespace's children
  inherit it.
- **Anthropic Messages** — an entry whose type starts with `tool_search_tool`,
  for example `tool_search_tool_regex_20251119` or
  `tool_search_tool_bm25_20251119`.

Chat Completions and Google bodies have no such construct, so a client speaking
those dialects cannot declare tool search. Those upstreams can still *receive*
it, through the bridge below.

## Same format: the items pass through

A Responses request to a Responses upstream keeps `tool_search_call` and
`tool_search_output` in the body and in the stream, with their ids,
`execution`, and the namespace a call loaded. A Messages request keeps
`server_tool_use` and `tool_search_tool_result`. Neither leg rewrites the
definitions a search returns: the client sees the declarations it wrote.

## Across providers: the gateway bridge

An upstream whose dialect — or whose vendor — cannot render the client's
construct would otherwise drop it. The gateway can run the search in the
upstream's place. The bridge is off by default:

```jsonc
{
  "tool_search": {
    "bridge": true,            // run the searches the upstream cannot
    "top_k": 10,               // hits returned per search
    "min_relative_score": 0.3  // drop a hit below this share of the best score
  }
}
```

With `bridge` on, for a request that *declared* tool search, the gateway:

1. withholds the deferred tools and declares one synthetic function tool in
   their place. It is named `tool_search`, or `tool_search_2`, `tool_search_3`
   … when the client already uses that name;
2. when the model calls it, runs a BM25F search over the request's whole tool
   corpus — the client's own tools, the members of an expanded MCP server, and
   intrinsic kinds — and returns the matching descriptions;
3. enables the hits in the next upstream request of the same turn;
4. answers the client in the client's own dialect: `tool_search_call` +
   `tool_search_output` for Responses (the tools copied from the client's own
   declarations), `server_tool_use` + `tool_search_tool_result` with
   `tool_reference` entries for Messages — whatever format the upstream spoke.

The search is a step in the same loop that runs MCP calls, so approval,
budgets, usage and the request log see one kind of step. A turn that searches
and calls an MCP tool keeps the order the upstream produced, and a hit on an
MCP member is a discovery aid only: the member is already callable upstream.

A request that never declared tool search is unchanged, whatever the switch
says. The switch also does nothing for a shim that declares native support
(below).

## Declaring native support in a shim

A vendor that really does render the construct says so in its shim:

```yaml
tools:
  search_mode: native
```

A native shim is never bridged: the declaration and its items travel to the
upstream and back as the vendor wrote them. The built-in
`openai--open_responses` shim declares `native`. The default, `disabled`,
means the shim does not promise the construct: with `bridge` off the client's
declaration keeps the drop/report path, and with `bridge` on the gateway runs
it.

## Limits

- The ranking is the gateway's: a local BM25F index over tool names,
  descriptions, parameter names and group names. There is no embedding model.
- The result text is capped so one search cannot spend the request's budget.
- Search quality depends on the request's own declarations; a tool the client
  never sent cannot be found.
