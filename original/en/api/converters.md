---
title: Converters
---

# Converters API

!!! info "Renamed in v0.13"
    `GoogleGenAIConverter` → **`GoogleGenerateConverter`**.
    `to_google_genai()` / `from_google_genai()` → `to_google_generate()` / `from_google_generate()`.
    The old names were removed in 0.14.0; see [Migrating to 0.14](../guide/migrating-to-0.14.md).

## Convenience Functions

These are importable from `llm_rosetta` (`llm_rosetta.convert()`, `llm_rosetta.get_converter_for_provider()`); the deprecated `llm_rosetta.auto_detect` only forwarded them and is removed in 0.14.0.

::: llm_rosetta.pipeline.convert

::: llm_rosetta.pipeline.convert_response

::: llm_rosetta.converters.registry.get_converter_for_provider

## Conversion Context

::: llm_rosetta.ConversionContext

::: llm_rosetta.StreamContext

## Conversion Warnings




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
