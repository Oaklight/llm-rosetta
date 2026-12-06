# 0.13.0 Gateway Config Fixture

`config_0_13_0.jsonc` is a realistic pre-0.14 gateway config. It is intended
for `llm-rosetta gateway migrate` probes and for checking that a migrated copy
still loads through the current gateway config loader.

## Coverage

- `config_version: 1`, the version written by 0.13.0.
- Bare retired provider keys: `openai_chat`, `openai_responses`, `anthropic`,
  `google`.
- A provider entry that names the real 0.13.0 shim `anthropic`:
  `providers.claude_work.shim`.
- Legacy provider endpoint fields: `embedding_format`, `embedding_path`,
  `rerank_format`, `rerank_path`.
- Legacy top-level pools: `embedding_providers`, `rerank_providers`,
  `embedding_models`, `rerank_models`.
- Legacy defaults: `default_embedding_format`, `default_rerank_format`.
- String-shorthand and object model entries.
- Typed models with `"type": "embedding"` and `"type": "rerank"`.
- `${ENV_VAR}` placeholders and JSONC line comments.
- `server.rate_limit.trust_proxy: false`, a valid 0.13.0 field removed in
  0.14.0 in favour of `server.trusted_proxies`.
- No `shims` section: 0.13.0 did not support `shims.presets`.

## Expected 0.14.0 Replacements

| 0.13.0 input | 0.14.0 replacement |
| --- | --- |
| provider key `openai_chat`, no identity field | keep the key and add `type: "chat_completions"` |
| provider key `openai_responses`, no identity field | keep the key and add `type: "openai--open_responses"` |
| provider key `anthropic`, no identity field | keep the key and add `shim: "anthropic--messages"` |
| provider key `google`, no identity field | keep the key and add `shim: "google--google_generate"` |
| `shim: "anthropic"` | `shim: "anthropic--messages"` |
| `embedding_format` | `embeddings_format` |
| `embedding_path` | `embeddings_path` |
| `rerank_format` | unchanged (`rerank` is the current model-type spelling) |
| `rerank_path` | unchanged |
| model `"type": "embedding"` | `"type": "embeddings"` |
| `embedding_providers` | `embeddings_providers` |
| `embedding_models` | `embeddings_models` |
| `default_embedding_format` | `default_embeddings_format` |
| `rerank_providers`, `rerank_models`, `default_rerank_format` | unchanged |
| `server.rate_limit.trust_proxy: false` | removed; this means the same as an empty `server.trusted_proxies` |
| `server.rate_limit.trust_proxy: true` | reported `unmapped`; move the proxy addresses into `server.trusted_proxies` as CIDRs and delete the key |
| model `provider` references | unchanged; provider keys are user identifiers |
| `config_version: 1` | `gateway migrate` reports it `pending`; the first load's structural migration advances it to the current version |

The fixture test
`test_the_0_13_0_fixture_migrates_to_a_config_the_gateway_loads` pins the
migration and loads the migrated copy through the current gateway loader.
`gateway migrate` keeps each bare provider key and appends the explicit
`type` or `shim` shown above. Model `provider` references stay unchanged
because they name provider keys, not retired types. A `false` `trust_proxy`
is removed; a `true` one is reported `unmapped` because the tool cannot infer
the proxy CIDRs the replacement needs.
