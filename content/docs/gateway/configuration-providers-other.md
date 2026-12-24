---
title: "Embedding, rerank and decision"
---


## Embedding Providers

The gateway can proxy `/v1/embeddings` requests with cross-format IR conversion (OpenAI ↔ Cohere ↔ Jina ↔ Voyage ↔ Google Generate Content). A unified provider entry can declare the endpoint with `embeddings_format` or `embeddings_shim` (see [Non-LLM Endpoints](#non-llm-endpoints)); the legacy section below remains supported. Configure embedding providers and models separately from chat providers:

```jsonc
{
  "embeddings_providers": {
    "jina-embed": { "type": "jina", "api_key": "${JINA_API_KEY}", "base_url": "https://api.jina.ai" },
    "voyage-embed": { "type": "voyage", "api_key": "${VOYAGE_API_KEY}", "base_url": "https://api.voyageai.com" }
  },
  "embeddings_models": {
    "jina-embeddings-v3": "jina-embed",
    "voyage-3-large": "voyage-embed"
  },
  "default_embeddings_format": "openai"  // Source format when auto-detect fails
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `embeddings_providers` | `dict` | `{}` | Provider configs for embedding upstreams (same format as `providers`) |
| `embeddings_models` | `dict` | `{}` | Model → provider mapping for embedding requests |
| `default_embeddings_format` | `str` | `"openai"` | Source format fallback. Options: `openai`, `cohere`, `jina`, `voyage`, `google_generate`, `minimax` |

Embedding traffic is routed **only** through embedding endpoints. A model that
has no embedding route — either listed in `embeddings_models` or tagged
`"type": "embeddings"` on a unified provider — returns `404`; the gateway does
not forward it to a chat provider. A Google endpoint takes the model in the URL
(`/v1beta/models/{model}:embedContent`) and switches to
`:batchEmbedContents` when the converted request carries multiple inputs.
## Rerank Providers

The gateway can proxy `/v1/rerank` and `/v2/rerank` requests with cross-format IR conversion (Jina ↔ Cohere ↔ Voyage). Unified entries use `rerank_format` or `rerank_shim` (see [Non-LLM Endpoints](#non-llm-endpoints)); the legacy section below remains supported:

```jsonc
{
  "rerank_providers": {
    "jina-rerank": { "type": "jina", "api_key": "${JINA_API_KEY}", "base_url": "https://api.jina.ai" },
    "cohere-rerank": { "type": "cohere", "api_key": "${COHERE_API_KEY}", "base_url": "https://api.cohere.com" }
  },
  "rerank_models": {
    "jina-reranker-v2-base-multilingual": "jina-rerank",
    "rerank-v3.5": "cohere-rerank"
  },
  "default_rerank_format": "jina"  // Source format when auto-detect fails
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `rerank_providers` | `dict` | `{}` | Provider configs for rerank upstreams |
| `rerank_models` | `dict` | `{}` | Model → provider mapping for rerank requests |
| `default_rerank_format` | `str` | `"jina"` | Source format fallback. Options: `jina`, `cohere`, `voyage` |

The `/v2/rerank` endpoint auto-detects Cohere source format from the URL path.
## Decision Providers

The gateway can proxy `/v1/decision` and `/v1/systemone` requests for probabilistic structured decision models. Unified entries use `decisions_format` or `decisions_shim` (see [Non-LLM Endpoints](#non-llm-endpoints)); the legacy section below remains supported:

```jsonc
{
  "decisions_providers": {
    "jev-prod": { "type": "typesafe", "api_key": "${JEV_API_KEY}", "base_url": "https://api.typesafe.ai" }
  },
  "decisions_models": {
    "jev-1": "jev-prod"
  },
  "default_decisions_format": "systemone"
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `decisions_providers` | `dict` | `{}` | Provider configs for decision upstreams |
| `decisions_models` | `dict` | `{}` | Model → provider mapping for decision requests |
| `default_decisions_format` | `str` | `"systemone"` | Source format fallback |

A legacy entry's `format` or `type` may name a decision format (`systemone`, `openai_decisions`) or a registered decision shim, which supplies its format and connection defaults (e.g. `"type": "typesafe"` → `systemone`). `decisions_path` defaults to the format's upstream path (`openai_decisions` → `/v1/decisions`, otherwise `/v1/systemone`).
