"""
LLM-Rosetta - Google GenAI Configuration Operations

Google GenAI API configuration conversion operations.
Handles bidirectional conversion of generation, stream, reasoning,
cache, and response format configurations.

Google-specific:
- Generation params go into GenerateContentConfig (temperature, top_p, top_k, etc.)
- max_tokens → max_output_tokens
- Response format uses response_mime_type and response_schema
- Reasoning is usually automatic (model-specific, e.g. Gemini 2.0 Thinking)
- Stream is handled by client method choice (generate_content vs generate_content_stream)
"""

from typing import Any, cast

from llm_rosetta.ir.model.configs import (
    CacheConfig,
    GenerationConfig,
    ReasoningConfig,
    ResponseFormatConfig,
    StreamConfig,
)
from ...base import BaseConfigOps
from llm_rosetta.conversion_warnings import report_loss
from ...base.helpers.reasoning import DEFAULT_REASONING_CAPS, apply_reasoning_config
from ...base.helpers.response_format import (
    dropped_envelope_keys,
    schema_to_ir,
    schema_to_raw,
)


class GoogleGenerateConfigOps(BaseConfigOps):
    """Google GenAI configuration conversion operations.

    All methods are static and stateless.
    """

    # ==================== Generation Config ====================

    @staticmethod
    def ir_generation_config_to_p(ir_config: GenerationConfig, **kwargs: Any) -> dict:
        """IR GenerationConfig → Google GenAI generation parameters.

        Field mapping:
        - ``temperature`` → ``temperature`` (direct)
        - ``top_p`` → ``top_p`` (direct)
        - ``top_k`` → ``top_k`` (direct, Google supports this)
        - ``max_tokens`` → ``max_output_tokens``
        - ``stop_sequences`` → ``stop_sequences`` (direct)
        - ``frequency_penalty`` → ``frequency_penalty`` (direct)
        - ``presence_penalty`` → ``presence_penalty`` (direct)
        - ``seed`` → ``seed`` (direct)
        - ``n`` → ``candidate_count`` (Google uses candidate_count)

        Args:
            ir_config: IR generation config.

        Returns:
            Dict of Google config fields to merge.
        """
        result: dict[str, Any] = {}

        # Direct mapping fields
        _DIRECT_FIELDS = [
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
            "frequency_penalty",
            "presence_penalty",
            "seed",
        ]
        for field in _DIRECT_FIELDS:
            if field in ir_config:
                result[field] = cast(dict, ir_config)[field]

        # Renamed fields
        if "max_tokens" in ir_config:
            result["max_output_tokens"] = ir_config["max_tokens"]

        # n → candidate_count (Google uses candidate_count)
        if "n" in ir_config:
            result["candidate_count"] = ir_config["n"]

        # Unsupported fields
        if "logit_bias" in ir_config:
            report_loss(
                "Google GenAI does not support logit_bias; ignored",
                # IR path, not the dialect's field name (#1328).
                subject="generation.logit_bias",
                leg="request",
            )
        if "logprobs" in ir_config:
            report_loss(
                "Google GenAI does not support logprobs; ignored",
                # IR path, not the dialect's field name (#1328).
                subject="generation.logprobs",
                leg="request",
            )
        if "top_logprobs" in ir_config:
            report_loss(
                "Google GenAI does not support top_logprobs; ignored",
                # IR path, not the dialect's field name (#1328).
                subject="generation.top_logprobs",
                leg="request",
            )

        return result

    @staticmethod
    def p_generation_config_to_ir(
        provider_config: Any, **kwargs: Any
    ) -> GenerationConfig:
        """Google GenAI generation parameters → IR GenerationConfig.

        Extracts generation-related fields from the provider config dict.

        Args:
            provider_config: Dict with Google generation fields.

        Returns:
            IR GenerationConfig.
        """
        result: dict[str, Any] = {}

        if not isinstance(provider_config, dict):
            return cast(GenerationConfig, result)

        # Direct mapping fields (same name in both snake_case and camelCase)
        _DIRECT_FIELDS = [
            "temperature",
            "top_p",
            "top_k",
            "seed",
        ]
        for field in _DIRECT_FIELDS:
            if field in provider_config:
                result[field] = provider_config[field]

        # Fields with camelCase variants
        _CAMEL_FIELDS = [
            ("stop_sequences", "stopSequences", "stop_sequences"),
            ("frequency_penalty", "frequencyPenalty", "frequency_penalty"),
            ("presence_penalty", "presencePenalty", "presence_penalty"),
        ]
        for snake, camel, ir_name in _CAMEL_FIELDS:
            val = provider_config.get(snake, provider_config.get(camel))
            if val is not None:
                result[ir_name] = val

        # Renamed fields
        max_tokens = provider_config.get(
            "max_output_tokens", provider_config.get("maxOutputTokens")
        )
        if max_tokens is not None:
            result["max_tokens"] = max_tokens

        # candidate_count → n
        candidate_count = provider_config.get(
            "candidate_count", provider_config.get("candidateCount")
        )
        if candidate_count is not None:
            result["n"] = candidate_count

        return cast(GenerationConfig, result)

    # ==================== Response Format ====================

    @staticmethod
    def ir_response_format_to_p(ir_format: ResponseFormatConfig, **kwargs: Any) -> dict:
        """IR ResponseFormatConfig → Google GenAI response format parameters.

        Google uses ``response_mime_type`` and ``response_schema`` instead of
        a nested response_format object.  ``response_schema`` is the raw JSON
        Schema; the IR carries the OpenAI envelope, so the envelope's ``schema``
        is what goes on the wire (#1327).

        Args:
            ir_format: IR response format config.

        Returns:
            Dict of Google config fields to merge.
        """
        result: dict[str, Any] = {}
        fmt_type = ir_format.get("type", "text")

        if fmt_type == "json_object":
            result["response_mime_type"] = "application/json"
        elif fmt_type == "json_schema":
            result["response_mime_type"] = "application/json"
            json_schema = ir_format.get("json_schema")
            schema = schema_to_raw(json_schema)
            if schema:
                result["response_schema"] = schema
            # Only an envelope loses keys here: in a raw schema ``description``
            # and ``name`` are ordinary keywords and are written as part of it
            # (#1327 follow-up — the first version warned while writing them).
            dropped = dropped_envelope_keys(json_schema)
            if dropped:
                verb = "are" if len(dropped) > 1 else "is"
                report_loss(
                    "Google GenAI takes the raw JSON Schema only; "
                    f"{', '.join(dropped)} {verb} dropped",
                    subject="response_format.json_schema",
                    leg="request",
                )

        return result

    @staticmethod
    def p_response_format_to_ir(
        provider_format: Any, **kwargs: Any
    ) -> ResponseFormatConfig:
        """Google GenAI response format → IR ResponseFormatConfig.

        ``response_schema`` is the raw JSON Schema; the IR stores the OpenAI
        envelope, so the raw schema is wrapped as its ``schema`` (#1327).

        Args:
            provider_format: Dict with ``response_mime_type`` and
                optionally ``response_schema``.

        Returns:
            IR ResponseFormatConfig.
        """
        if not isinstance(provider_format, dict):
            return cast(ResponseFormatConfig, {})

        result: dict[str, Any] = {}
        mime_type = provider_format.get("response_mime_type") or provider_format.get(
            "responseMimeType"
        )

        if mime_type == "application/json":
            schema = provider_format.get("response_schema") or provider_format.get(
                "responseSchema"
            )
            if schema:
                result["type"] = "json_schema"
                result["json_schema"] = schema_to_ir(schema)
            else:
                result["type"] = "json_object"

        return cast(ResponseFormatConfig, result)

    # ==================== Stream Config ====================

    @staticmethod
    def ir_stream_config_to_p(ir_stream: StreamConfig, **kwargs: Any) -> dict:
        """IR StreamConfig → Google GenAI stream parameters.

        Google streaming is controlled by the client method choice
        (generate_content vs generate_content_stream), not by a config field.
        We pass through the enabled flag for the caller to use.

        Args:
            ir_stream: IR stream config.

        Returns:
            Dict with stream flag (for caller to interpret).
        """
        result: dict[str, Any] = {}

        if "enabled" in ir_stream:
            result["stream"] = ir_stream["enabled"]

        return result

    @staticmethod
    def p_stream_config_to_ir(provider_stream: Any, **kwargs: Any) -> StreamConfig:
        """Google GenAI stream parameters → IR StreamConfig.

        Args:
            provider_stream: Dict with stream flag.

        Returns:
            IR StreamConfig.
        """
        result: dict[str, Any] = {}

        if not isinstance(provider_stream, dict):
            return cast(StreamConfig, result)

        stream = provider_stream.get("stream")
        if stream is not None:
            result["enabled"] = stream

        return cast(StreamConfig, result)

    # ==================== Reasoning Config ====================

    @staticmethod
    def ir_reasoning_config_to_p(ir_reasoning: ReasoningConfig, **kwargs: Any) -> dict:
        """IR ReasoningConfig → Google GenAI reasoning parameters.

        Delegates to the shared shim-driven helper.  The policy layer
        (``pipeline/enforcement.py``) now computes the same per-format
        default and hands it in through ``reasoning_cap`` on every
        pipeline-driven call (#1908), so this default is unreachable from
        that path; it stays here as the contract for a caller that uses this
        converter directly, with no pipeline in front of it (see the
        ``chat_completions`` sibling for the measured reason).

        Args:
            ir_reasoning: IR reasoning config.

        Returns:
            Dict of Google config fields to merge (may be empty).
        """
        cap = kwargs.get("reasoning_cap", DEFAULT_REASONING_CAPS["google_generate"])
        return apply_reasoning_config(
            ir_reasoning,
            cap,
            converter_type="google_generate",
        )

    @staticmethod
    def p_reasoning_config_to_ir(
        provider_reasoning: Any, **kwargs: Any
    ) -> ReasoningConfig:
        """Google GenAI reasoning parameters → IR ReasoningConfig.

        Mapping:
        - ``thinking_budget == 0`` → ``mode: "disabled"``
        - ``thinking_budget == -1`` → ``mode: "auto"``
        - ``thinking_budget > 0`` → ``mode: "enabled"`` + ``budget_tokens``
        - ``thinking_level`` only → ``mode: "auto"``

        Args:
            provider_reasoning: Provider request dict (or generation_config
                subset with Google reasoning fields).

        Returns:
            IR ReasoningConfig.
        """
        result: dict[str, Any] = {}

        if not isinstance(provider_reasoning, dict):
            return cast(ReasoningConfig, result)

        thinking_config = provider_reasoning.get(
            "thinking_config"
        ) or provider_reasoning.get("thinkingConfig")
        if thinking_config:
            budget = thinking_config.get("thinking_budget")
            if budget is None:
                budget = thinking_config.get("thinkingBudget")
            if budget is not None:
                if budget == 0:
                    result["mode"] = "disabled"
                elif budget == -1:
                    result["mode"] = "auto"
                else:
                    result["mode"] = "enabled"
                    result["budget_tokens"] = budget

            level = thinking_config.get("thinking_level") or thinking_config.get(
                "thinkingLevel"
            )
            if level is not None:
                result["effort"] = level
                # effort implies active reasoning
                if "mode" not in result:
                    result["mode"] = "auto"

            include = thinking_config.get(
                "include_thoughts", thinking_config.get("includeThoughts")
            )
            if include is True:
                result["include_thoughts"] = True
                if "summary" not in result:
                    result["summary"] = "auto"
            elif include is False:
                result["include_thoughts"] = False
                if "summary" not in result:
                    result["summary"] = "none"

        return cast(ReasoningConfig, result)

    # ==================== Cache Config ====================

    @staticmethod
    def ir_cache_config_to_p(ir_cache: CacheConfig, **kwargs: Any) -> dict:
        """IR CacheConfig → Google GenAI cache parameters.

        Google uses ``cached_content`` for caching, which is a separate
        resource that must be created beforehand.

        Args:
            ir_cache: IR cache config.

        Returns:
            Dict of Google config fields to merge.
        """
        result: dict[str, Any] = {}

        if "key" in ir_cache:
            # Google uses cached_content resource name
            result["cached_content"] = ir_cache["key"]

        if "retention" in ir_cache:
            report_loss(
                "Google GenAI cache retention is managed at the CachedContent "
                "resource level, not per-request; ignored",
                subject="cache.retention",
                leg="request",
            )

        return result

    @staticmethod
    def p_cache_config_to_ir(provider_cache: Any, **kwargs: Any) -> CacheConfig:
        """Google GenAI cache parameters → IR CacheConfig.

        Args:
            provider_cache: Dict with ``cached_content`` field.

        Returns:
            IR CacheConfig.
        """
        result: dict[str, Any] = {}

        if not isinstance(provider_cache, dict):
            return cast(CacheConfig, result)

        # The SDK shape names the field ``cached_content``; a REST body may
        # use the camelCase spelling.  Both carry the same resource name.
        key = provider_cache.get("cached_content") or provider_cache.get(
            "cachedContent"
        )
        if key:
            result["key"] = key

        return cast(CacheConfig, result)
