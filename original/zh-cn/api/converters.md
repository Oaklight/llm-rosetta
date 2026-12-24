---
title: Converters
---

# Converters API

!!! info "v0.13 重命名"
    `GoogleGenAIConverter` → **`GoogleGenerateConverter`**。
    `to_google_genai()` / `from_google_genai()` → `to_google_generate()` / `from_google_generate()`。
    旧名称已在 0.14.0 移除；参见 [迁移到 0.14](../guide/migrating-to-0.14.md)。

## Convenience Functions

以下函数都可从 `llm_rosetta` 导入（`llm_rosetta.convert()`、`llm_rosetta.get_converter_for_provider()`）；已弃用的 `llm_rosetta.auto_detect` 只做转发，已在 0.14.0 移除。

::: llm_rosetta.pipeline.convert

::: llm_rosetta.pipeline.convert_response

::: llm_rosetta.converters.registry.get_converter_for_provider

## Conversion Context

::: llm_rosetta.ConversionContext

::: llm_rosetta.StreamContext

## 转换警告




## Conversion Pipeline

::: llm_rosetta.pipeline.ConversionPipeline

## Chat / Completions Converters

::: llm_rosetta.BaseConverter

::: llm_rosetta.ChatCompletionsConverter

::: llm_rosetta.OpenResponsesConverter

::: llm_rosetta.OpenAIResponsesConverter

::: llm_rosetta.MessagesConverter

::: llm_rosetta.GoogleGenerateConverter

::: llm_rosetta.GoogleInteractionsConverter

## Embedding Converters

::: llm_rosetta.converters.embeddings.BaseEmbeddingConverter

::: llm_rosetta.OpenAIEmbeddingConverter

::: llm_rosetta.JinaEmbeddingConverter

::: llm_rosetta.VoyageEmbeddingConverter

::: llm_rosetta.CohereEmbeddingConverter

::: llm_rosetta.GoogleEmbeddingConverter

::: llm_rosetta.MiniMaxEmbeddingConverter

## Rerank Converters

::: llm_rosetta.converters.rerank.BaseRerankConverter

::: llm_rosetta.JinaRerankConverter

::: llm_rosetta.CohereRerankConverter

::: llm_rosetta.VoyageRerankConverter

## ACP

::: llm_rosetta.AcpConverter
