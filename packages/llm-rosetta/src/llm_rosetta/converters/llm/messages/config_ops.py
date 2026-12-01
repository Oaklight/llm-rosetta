"""
LLM-Rosetta - Anthropic Configuration Operations

Anthropic Messages API configuration conversion operations.
Handles bidirectional conversion of generation, stream, reasoning,
cache, and response format configurations.

Key Anthropic differences:
- ``max_tokens`` is required; the value comes from the dialect's
  ``request_constraints`` (a shim may override it)
- ``temperature`` range is 0.0-1.0, declared and applied as a constraint
- ``top_k`` is supported
- Response format is not supported (use tools or system instructions)
- Cache control is block-level, not request-level
- Reasoning uses ``thinking`` with ``type`` and ``budget_tokens``
"""

from typing import Any, cast

from llm_rosetta.ir.model.configs import (
    CacheConfig,
    GenerationConfig,
    ReasoningConfig,
    ResponseFormatConfig,
    StreamConfig,
)
from llm_rosetta.conversion_warnings import report_loss
from ...base import BaseConfigOps
from ...base.helpers.reasoning import DEFAULT_REASONING_CAPS, apply_reasoning_config


class MessagesConfigOps(BaseConfigOps):
    """Anthropic Messages API configuration conversion operations.

    All methods are static and stateless.
    """

    # ==================== Generation Config ====================

    @staticmethod
    def ir_generation_config_to_p(ir_config: GenerationConfig, **kwargs: Any) -> dict:
        """IR GenerationConfig → Anthropic generation parameters.

        Field mapping:
        - ``temperature`` → ``temperature`` (clamped to 0.0-1.0)
        - ``top_p`` → ``top_p`` (direct)
        - ``top_k`` → ``top_k`` (direct, supported by Anthropic)
        - ``max_tokens`` → ``max_tokens`` (required; the value is supplied by
          the dialect's ``request_constraints`` before this writer runs)
        - ``stop_sequences`` → ``stop_sequences`` (direct)
        - ``frequency_penalty`` → not supported (warning)
        - ``presence_penalty`` → not supported (warning)
        - ``logit_bias`` → not supported (warning)
        - ``seed`` → not supported (warning)
        - ``logprobs`` → not supported (warning)
        - ``n`` → not supported (warning)

        Args:
            ir_config: IR generation config.

        Returns:
            Dict of Anthropic request fields to merge.
        """
        result: dict[str, Any] = {}

        # ``max_tokens`` is required, and its value is never invented here: the
        # dialect's ``request_constraints`` fills it (``BaseConverter`` applies
        # them before this writer runs, and the shim may override the value).
        if ir_config.get("max_tokens") is not None:
            result["max_tokens"] = ir_config["max_tokens"]

        # ``temperature`` was clamped to this dialect's 0.0-1.0 range by the
        # same declaration; the writer only maps what it was given.
        if ir_config.get("temperature") is not None:
            result["temperature"] = float(ir_config["temperature"])

        # Direct mapping fields
        if "top_p" in ir_config:
            result["top_p"] = ir_config["top_p"]

        if "top_k" in ir_config:
            result["top_k"] = ir_config["top_k"]

        # stop_sequences (direct mapping, same name)
        if "stop_sequences" in ir_config:
            result["stop_sequences"] = list(ir_config["stop_sequences"])

        # Unsupported fields
        _UNSUPPORTED = [
            "frequency_penalty",
            "presence_penalty",
            "logit_bias",
            "seed",
            "logprobs",
            "top_logprobs",
            "n",
        ]
        unsupported_found = [f for f in _UNSUPPORTED if f in ir_config]
        if unsupported_found:
            for field in unsupported_found:
                report_loss(
                    f"Anthropic does not support {field}; ignored",
                    # The IR path, not the dialect's field name: the loss is
                    # ``generation.<field>`` and a warning is attributed by
                    # the path it names (#1328).
                    subject=f"generation.{field}",
                    warnings=kwargs.get("warnings"),
                )

        return result

    @staticmethod
    def p_generation_config_to_ir(
        provider_config: Any, **kwargs: Any
    ) -> GenerationConfig:
        """Anthropic generation parameters → IR GenerationConfig.

        Extracts generation-related fields from the provider request dict.

        Args:
            provider_config: Dict with Anthropic generation fields.

        Returns:
            IR GenerationConfig.
        """
        result: dict[str, Any] = {}

        if not isinstance(provider_config, dict):
            return cast(GenerationConfig, result)

        if "max_tokens" in provider_config:
            result["max_tokens"] = provider_config["max_tokens"]

        if "temperature" in provider_config:
            result["temperature"] = provider_config["temperature"]

        if "top_p" in provider_config:
            result["top_p"] = provider_config["top_p"]

        if "top_k" in provider_config:
            result["top_k"] = provider_config["top_k"]

        if "stop_sequences" in provider_config:
            result["stop_sequences"] = provider_config["stop_sequences"]

        return cast(GenerationConfig, result)

    # ==================== Response Format ====================

    @staticmethod
    def ir_response_format_to_p(ir_format: ResponseFormatConfig, **kwargs: Any) -> dict:
        """IR ResponseFormatConfig → Anthropic response format.

        Anthropic does not support response_format parameter.
        Returns empty dict and emits a warning.

        Args:
            ir_format: IR response format config.

        Returns:
            Empty dict (not supported).
        """
        report_loss(
            "Anthropic does not support response_format; use system "
            "instructions or tools instead",
            subject="response_format",
            warnings=kwargs.get("warnings"),
        )
        return {}

    @staticmethod
    def p_response_format_to_ir(
        provider_format: Any, **kwargs: Any
    ) -> ResponseFormatConfig:
        """Anthropic response format → IR ResponseFormatConfig.

        Anthropic does not have response_format, returns empty config.

        Args:
            provider_format: Not applicable for Anthropic.

        Returns:
            Empty IR ResponseFormatConfig.
        """
        return cast(ResponseFormatConfig, {})

    # ==================== Stream Config ====================

    @staticmethod
    def ir_stream_config_to_p(ir_stream: StreamConfig, **kwargs: Any) -> dict:
        """IR StreamConfig → Anthropic stream parameter.

        Mapping:
        - ``enabled`` → ``stream``

        Anthropic does not have ``stream_options`` like OpenAI.

        Args:
            ir_stream: IR stream config.

        Returns:
            Dict of Anthropic request fields to merge.
        """
        result: dict[str, Any] = {}

        if "enabled" in ir_stream:
            result["stream"] = ir_stream["enabled"]

        if ir_stream.get("include_usage"):
            report_loss(
                "Anthropic always includes usage in responses; include_usage ignored",
                subject="include_usage",
                warnings=kwargs.get("warnings"),
            )

        return result

    @staticmethod
    def p_stream_config_to_ir(provider_stream: Any, **kwargs: Any) -> StreamConfig:
        """Anthropic stream parameter → IR StreamConfig.

        Args:
            provider_stream: Dict with ``stream`` field.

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
        """IR ReasoningConfig → Anthropic thinking + output_config parameters.

        Mapping:
        - ``mode: "auto"`` (or ``effort`` without ``mode``)
          → ``thinking.type = "adaptive"``
        - ``mode: "enabled"`` + ``budget_tokens``
          → ``thinking.type = "enabled"`` + ``thinking.budget_tokens``
        - ``mode: "enabled"`` without ``budget_tokens``
          → falls back to ``"adaptive"`` with warning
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
            Dict of Anthropic request fields to merge (``thinking`` and/or
            ``output_config``).
        """
        cap = kwargs.get("reasoning_cap", DEFAULT_REASONING_CAPS["messages"])
        return apply_reasoning_config(
            ir_reasoning,
            cap,
            converter_type="messages",
            max_tokens=kwargs.get("max_tokens"),
        )

    @staticmethod
    def p_reasoning_config_to_ir(
        provider_reasoning: Any, **kwargs: Any
    ) -> ReasoningConfig:
        """Anthropic thinking + output_config → IR ReasoningConfig.

        Extracts ``thinking.type`` → ``mode``, ``thinking.budget_tokens`` →
        ``budget_tokens``, and ``output_config.effort`` → ``effort``; an
        effort with no ``thinking`` object also records ``mode: "auto"``,
        because effort says the model should think.

        Args:
            provider_reasoning: Dict with ``thinking`` and/or ``output_config``
                fields (typically the full provider request).

        Returns:
            IR ReasoningConfig.
        """
        result: dict[str, Any] = {}

        if not isinstance(provider_reasoning, dict):
            return cast(ReasoningConfig, result)

        thinking = provider_reasoning.get("thinking")
        if isinstance(thinking, dict):
            thinking_type = thinking.get("type")
            if thinking_type == "adaptive":
                result["mode"] = "auto"
            elif thinking_type == "enabled":
                result["mode"] = "enabled"
            elif thinking_type == "disabled":
                result["mode"] = "disabled"

            budget_tokens = thinking.get("budget_tokens")
            if budget_tokens is not None:
                result["budget_tokens"] = budget_tokens

            display = thinking.get("display")
            if display == "omitted":
                result["include_thoughts"] = False
                result["summary"] = "none"
            elif display == "summarized":
                result["include_thoughts"] = True
                result["summary"] = "auto"

        # effort lives in output_config, not thinking
        output_config = provider_reasoning.get("output_config")
        if isinstance(output_config, dict):
            effort = output_config.get("effort")
            if effort is not None:
                result["effort"] = effort
                # Effort says how hard to think, so a body that carries it is
                # asking the model to think; record that once here rather than
                # letting the writer infer it from effort alone, which turned
                # a same-format round trip into a different IR (#1299).
                result.setdefault("mode", "auto")

        return cast(ReasoningConfig, result)

    # ==================== Cache Config ====================

    @staticmethod
    def ir_cache_config_to_p(ir_cache: CacheConfig, **kwargs: Any) -> dict:
        """IR CacheConfig → Anthropic cache parameters.

        Anthropic cache control is block-level (``cache_control`` on content blocks),
        not request-level. Returns empty dict and emits a warning.

        Args:
            ir_cache: IR cache config.

        Returns:
            Empty dict (block-level cache not handled here).
        """
        report_loss(
            "Anthropic cache control is block-level; request-level cache "
            "config ignored",
            subject="cache",
            warnings=kwargs.get("warnings"),
        )
        return {}

    @staticmethod
    def p_cache_config_to_ir(provider_cache: Any, **kwargs: Any) -> CacheConfig:
        """Anthropic cache parameters → IR CacheConfig.

        Anthropic does not have request-level cache config.

        Args:
            provider_cache: Not applicable for Anthropic.

        Returns:
            Empty IR CacheConfig.
        """
        return cast(CacheConfig, {})
