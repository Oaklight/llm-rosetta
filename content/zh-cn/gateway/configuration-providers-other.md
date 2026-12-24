---
title: "Embedding、Rerank 与 Decision"
---


## Embedding 提供方

网关可以代理 `/v1/embeddings` 请求，支持跨格式 IR 转换（OpenAI ↔ Cohere ↔ Jina ↔ Voyage ↔ Google Generate Content）。统一提供方条目可以用 `embeddings_format` 或 `embeddings_shim` 声明该端点（见[非 LLM 端点](#non-llm-endpoints)）；下面的旧格式仍然受支持。Embedding 提供方和模型独立于 chat 提供方配置：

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
  "default_embeddings_format": "openai"  // 自动检测失败时的源格式
}
```

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `embeddings_providers` | `dict` | `{}` | Embedding 上游的提供方配置（格式同 `providers`） |
| `embeddings_models` | `dict` | `{}` | 模型 → 提供方映射 |
| `default_embeddings_format` | `str` | `"openai"` | 源格式兜底。选项：`openai`、`cohere`、`jina`、`voyage`、`google_generate`、`minimax` |

Embedding 流量**只**通过 embedding 端点路由。没有 embedding 路由的模型——即未列入
`embeddings_models`，或统一提供方上没有 `"type": "embeddings"`——会返回 `404`，网关不会
把它转发给 chat 提供方。Google 端点把模型放在 URL 中
（`/v1beta/models/{model}:embedContent`），当转换后的请求包含多个输入时改用
`:batchEmbedContents`。
## Rerank 提供方

网关可以代理 `/v1/rerank` 和 `/v2/rerank` 请求，支持跨格式 IR 转换（Jina ↔ Cohere ↔ Voyage）。统一条目使用 `rerank_format` 或 `rerank_shim`（见[非 LLM 端点](#non-llm-endpoints)）；下面的旧格式仍然受支持：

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
  "default_rerank_format": "jina"  // 自动检测失败时的源格式
}
```

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `rerank_providers` | `dict` | `{}` | Rerank 上游的提供方配置 |
| `rerank_models` | `dict` | `{}` | 模型 → 提供方映射 |
| `default_rerank_format` | `str` | `"jina"` | 源格式兜底。选项：`jina`、`cohere`、`voyage` |

`/v2/rerank` 端点会根据 URL 路径自动检测 Cohere 源格式。
## Decision 提供方

网关可代理 `/v1/decision` 和 `/v1/systemone` 请求，用于概率化结构决策模型。统一条目使用 `decisions_format` 或 `decisions_shim`（见[非 LLM 端点](#non-llm-endpoints)）；下面的旧格式仍然受支持：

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

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `decisions_providers` | `dict` | `{}` | Decision 上游的 provider 配置 |
| `decisions_models` | `dict` | `{}` | 模型 → provider 映射 |
| `default_decisions_format` | `str` | `"systemone"` | 源格式回退 |

旧式条目的 `format` 或 `type` 可以写 decision format（`systemone`、`openai_decisions`），也可以写已注册的 decision shim，由其提供 format 与连接默认值（例如 `"type": "typesafe"` → `systemone`）。`decisions_path` 默认取该 format 的上游路径（`openai_decisions` → `/v1/decisions`，其余为 `/v1/systemone`）。
