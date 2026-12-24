---
title: "Open Responses (`open_responses`)"
---


[Open Responses](https://www.openresponses.org/) is an open-source, vendor-neutral specification (Apache 2.0) that extends the OpenAI Responses API. Initiated by OpenAI in January 2026, it adds formal extensibility rules while maintaining full backward compatibility.

The spec is the base and the OpenAI Responses API is a conforming profile: `OpenResponsesConverter` implements the vendor-neutral standard, and `OpenAIResponsesConverter` derives from it — adding the `resp_` response-id prefix, OpenAI-only lifecycle echo fields (`billing`, `moderation`, …), and OpenAI's `store: true` default. Both classes are importable; the `OpenAIResponses*` ops classes are kept as aliases of the `OpenResponses*` ones.

`open_responses` is a base format with no shim of its own: a bare `type: open_responses` provider carries no implied host, so `base_url` is required. Vendors ship a `<vendor>--open_responses` shim (for example `shims/builtin/openai/llm/open_responses/provider.yaml`) whose connection supplies the host; the admin UI offers OpenRouter's URL as a placeholder hint only.

**Differences from the OpenAI Responses profile:**

| Feature | Description |
|---------|-------------|
| `OpenResponses-Version` header | Spec versioning mechanism — the gateway forwards this header to upstream |
| Slug-prefixed extensions | `implementor:type_name` items, tools, and events (e.g., `openai:web_search_call`), preserved opaquely on same-format round-trips |
| Reasoning `content` field | Raw reasoning traces from open-weight models (alongside `summary`) |
| `allowed_tools` | Cache-preserving tool restriction, expressed as a `tool_choice` variant (`{"type": "allowed_tools", ...}`) |
| `compaction` items | Encrypted context-compaction items (added 2026-04-24) — preserved on same-format round-trips, dropped for other targets |
| Stateless default | No server-side state assumption; `previous_response_id` is passed through rather than enforced |

**Adopters:** OpenRouter, Hugging Face, Vercel, LM Studio, Ollama, vLLM.
