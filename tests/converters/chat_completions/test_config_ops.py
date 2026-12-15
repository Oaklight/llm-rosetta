"""
OpenAI Chat ConfigOps unit tests.
"""

from typing import cast

from llm_rosetta.contracts.shim import ReasoningCapability
from llm_rosetta.conversion_warnings import WarningSink, recording_to
from llm_rosetta.converters.llm.chat_completions.config_ops import (
    ChatCompletionsConfigOps,
)
from llm_rosetta.ir.model import CacheConfig, GenerationConfig


class TestChatCompletionsConfigOps:
    """Unit tests for ChatCompletionsConfigOps."""

    # ==================== Generation Config ====================

    def test_ir_generation_config_to_p_direct_fields(self):
        """Test direct mapping fields."""
        ir_config = cast(
            GenerationConfig,
            {
                "temperature": 0.7,
                "top_p": 0.9,
                "frequency_penalty": 0.5,
                "presence_penalty": 0.3,
                "seed": 42,
                "logprobs": True,
                "top_logprobs": 5,
                "n": 2,
            },
        )
        result = ChatCompletionsConfigOps.ir_generation_config_to_p(ir_config)
        assert result["temperature"] == 0.7
        assert result["top_p"] == 0.9
        assert result["frequency_penalty"] == 0.5
        assert result["presence_penalty"] == 0.3
        assert result["seed"] == 42
        assert result["logprobs"] is True
        assert result["top_logprobs"] == 5
        assert result["n"] == 2

    def test_ir_generation_config_max_tokens(self):
        """Test max_tokens → max_completion_tokens."""
        result = ChatCompletionsConfigOps.ir_generation_config_to_p({"max_tokens": 100})
        assert result["max_completion_tokens"] == 100
        assert "max_tokens" not in result

    def test_ir_generation_config_stop_sequences(self):
        """Test stop_sequences → stop."""
        # Single stop sequence
        result = ChatCompletionsConfigOps.ir_generation_config_to_p(
            {"stop_sequences": ["END"]}
        )
        assert result["stop"] == "END"

        # Multiple stop sequences
        result = ChatCompletionsConfigOps.ir_generation_config_to_p(
            {"stop_sequences": ["\n", "END"]}
        )
        assert result["stop"] == ["\n", "END"]

    def test_ir_generation_config_top_k_warning(self):
        """Test top_k produces warning."""
        sink = WarningSink()
        with recording_to(sink):
            ChatCompletionsConfigOps.ir_generation_config_to_p({"top_k": 40})
        assert any("top_k" in warning for warning in sink)

    def test_p_generation_config_to_ir(self):
        """Test OpenAI generation params → IR GenerationConfig."""
        provider = {
            "temperature": 0.5,
            "max_completion_tokens": 200,
            "stop": ["\n"],
            "seed": 123,
        }
        result = ChatCompletionsConfigOps.p_generation_config_to_ir(provider)
        assert result["temperature"] == 0.5
        assert result["max_tokens"] == 200
        assert result["stop_sequences"] == ["\n"]
        assert result["seed"] == 123

    def test_p_generation_config_legacy_max_tokens(self):
        """Test legacy max_tokens field."""
        result = ChatCompletionsConfigOps.p_generation_config_to_ir({"max_tokens": 50})
        assert result["max_tokens"] == 50

    def test_p_generation_config_stop_string(self):
        """Test stop as string → stop_sequences list."""
        result = ChatCompletionsConfigOps.p_generation_config_to_ir({"stop": "END"})
        assert result["stop_sequences"] == ["END"]

    def test_generation_config_round_trip(self):
        """Test generation config round-trip."""
        original = cast(
            GenerationConfig,
            {"temperature": 0.8, "max_tokens": 150, "stop_sequences": ["X"]},
        )
        provider = ChatCompletionsConfigOps.ir_generation_config_to_p(original)
        # Build a provider-like dict for reverse conversion
        restored = ChatCompletionsConfigOps.p_generation_config_to_ir(provider)
        assert restored["temperature"] == 0.8
        assert restored["max_tokens"] == 150

    # ==================== Response Format ====================

    def test_ir_response_format_text(self):
        """Test text response format."""
        result = ChatCompletionsConfigOps.ir_response_format_to_p({"type": "text"})
        assert result["response_format"] == {"type": "text"}

    def test_ir_response_format_json_object(self):
        """Test json_object response format."""
        result = ChatCompletionsConfigOps.ir_response_format_to_p(
            {"type": "json_object"}
        )
        assert result["response_format"] == {"type": "json_object"}

    def test_ir_response_format_json_schema(self):
        """Test json_schema response format."""
        schema = {"name": "test", "schema": {"type": "object"}}
        result = ChatCompletionsConfigOps.ir_response_format_to_p(
            {"type": "json_schema", "json_schema": schema}
        )
        assert result["response_format"]["type"] == "json_schema"
        assert result["response_format"]["json_schema"] == schema

    def test_p_response_format_to_ir(self):
        """Test OpenAI response_format → IR."""
        result = ChatCompletionsConfigOps.p_response_format_to_ir(
            {"type": "json_object"}
        )
        assert result["type"] == "json_object"

    # ==================== Stream Config ====================

    def test_ir_stream_config_to_p(self):
        """Test IR StreamConfig → OpenAI stream params."""
        result = ChatCompletionsConfigOps.ir_stream_config_to_p(
            {"enabled": True, "include_usage": True}
        )
        assert result["stream"] is True
        assert result["stream_options"] == {"include_usage": True}

    def test_ir_stream_config_disabled(self):
        """Test disabled stream."""
        result = ChatCompletionsConfigOps.ir_stream_config_to_p({"enabled": False})
        assert result["stream"] is False
        assert "stream_options" not in result

    def test_p_stream_config_to_ir(self):
        """Test OpenAI stream params → IR StreamConfig."""
        result = ChatCompletionsConfigOps.p_stream_config_to_ir(
            {"stream": True, "stream_options": {"include_usage": True}}
        )
        assert result["enabled"] is True
        assert result["include_usage"] is True

    # ==================== Reasoning Config ====================

    def test_ir_reasoning_config_to_p(self):
        """Test IR ReasoningConfig → OpenAI reasoning_effort."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p({"effort": "high"})
        assert result["reasoning_effort"] == "high"

    def test_ir_reasoning_config_minimal(self):
        """Test 'minimal' effort maps to 'minimal' via shim."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(
            {"effort": "minimal"}
        )
        assert result["reasoning_effort"] == "minimal"

    def test_ir_reasoning_config_xhigh(self):
        """Test 'xhigh' IR effort → 'high' via shim effort_map."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p({"effort": "xhigh"})
        assert result["reasoning_effort"] == "high"

    def test_ir_reasoning_config_max(self):
        """Test 'max' IR effort → 'high' via shim effort_map."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p({"effort": "max"})
        assert result["reasoning_effort"] == "high"

    def test_ir_reasoning_config_budget_tokens_no_thinking_support(self):
        """Test budget_tokens silently dropped for standard OpenAI (no thinking_modes)."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(
            {"budget_tokens": 1000}
        )
        assert "thinking" not in result

    def test_ir_reasoning_config_mode_disabled(self):
        """Test mode: disabled → omit (OpenAI shim strategy)."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(
            {"mode": "disabled", "effort": "high"}
        )
        # OpenAI disabled strategy is 'omit' → empty result
        assert result == {}

    def test_ir_reasoning_config_mode_enabled_no_thinking_support(self):
        """Standard OpenAI: mode=enabled without thinking_modes → no thinking block."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p({"mode": "enabled"})
        assert "thinking" not in result

    def test_ir_reasoning_config_mode_auto_effort_no_thinking_support(self):
        """Standard OpenAI: mode=auto → effort only, no thinking block."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(
            {"mode": "auto", "effort": "medium"}
        )
        assert result["reasoning_effort"] == "medium"
        assert "thinking" not in result

    def test_ir_reasoning_config_all_fields_no_thinking_support(self):
        """Standard OpenAI: all fields but no thinking_modes → effort only."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(
            {"mode": "enabled", "effort": "high", "budget_tokens": 4096}
        )
        assert result["reasoning_effort"] == "high"
        assert "thinking" not in result

    def test_ir_reasoning_config_effort_only_no_thinking(self):
        """Test effort-only does not produce thinking object."""
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p({"effort": "high"})
        assert result["reasoning_effort"] == "high"
        assert "thinking" not in result

    def test_p_reasoning_config_to_ir(self):
        """Test OpenAI reasoning_effort → IR ReasoningConfig."""
        result = ChatCompletionsConfigOps.p_reasoning_config_to_ir(
            {"reasoning_effort": "medium"}
        )
        assert result["effort"] == "medium"

    def test_p_reasoning_config_thinking_to_ir(self):
        """Test thinking object → IR mode + budget_tokens."""
        result = ChatCompletionsConfigOps.p_reasoning_config_to_ir(
            {"thinking": {"type": "enabled", "budget_tokens": 4096}}
        )
        assert result["mode"] == "enabled"
        assert result["budget_tokens"] == 4096

    def test_p_reasoning_config_thinking_and_effort(self):
        """Test reasoning_effort + thinking coexistence in P→IR."""
        result = ChatCompletionsConfigOps.p_reasoning_config_to_ir(
            {
                "reasoning_effort": "high",
                "thinking": {"type": "enabled", "budget_tokens": 2048},
            }
        )
        assert result["effort"] == "high"
        assert result["mode"] == "enabled"
        assert result["budget_tokens"] == 2048

    def test_reasoning_config_roundtrip(self):
        """Test thinking config round-trip: P → IR → P."""
        original = {
            "reasoning_effort": "high",
            "thinking": {"type": "enabled", "budget_tokens": 4096},
        }
        ir = ChatCompletionsConfigOps.p_reasoning_config_to_ir(original)
        # Without thinking_modes cap, thinking block not produced
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(ir)
        assert result["reasoning_effort"] == "high"
        assert "thinking" not in result

    def test_unmapped_visibility_reports_each_loss_once(self):
        sink = WarningSink()
        with recording_to(sink):
            result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(
                {"effort": "high", "summary": "detailed", "include_thoughts": True}
            )
        assert result == {"reasoning_effort": "high"}
        assert [w.subject for w in sink] == [
            "reasoning.summary",
            "reasoning.include_thoughts",
        ]

    def test_p_reasoning_config_summary_to_ir(self):
        """Test inbound: reasoning.summary → IR summary."""
        result = ChatCompletionsConfigOps.p_reasoning_config_to_ir(
            {"reasoning_effort": "high", "reasoning": {"summary": "concise"}}
        )
        assert result["effort"] == "high"
        assert result["summary"] == "concise"

    def test_reasoning_summary_native_round_trip_without_declared_mapping(self):
        original = {"reasoning": {"summary": "detailed"}}
        ir = ChatCompletionsConfigOps.p_reasoning_config_to_ir(original)
        assert ChatCompletionsConfigOps.ir_reasoning_config_to_p(ir) == original
        ir["summary"] = "auto"
        assert not ChatCompletionsConfigOps.ir_reasoning_config_to_p(ir)

    def test_reasoning_summary_round_trip_with_declared_mapping(self):
        original = {
            "reasoning_effort": "high",
            "reasoning": {"summary": "detailed"},
        }
        ir = ChatCompletionsConfigOps.p_reasoning_config_to_ir(original)
        assert ir["summary"] == "detailed"
        cap = ReasoningCapability(
            effort_field="reasoning_effort", visibility_modes={"detailed": "detailed"}
        )
        result = ChatCompletionsConfigOps.ir_reasoning_config_to_p(
            ir, reasoning_cap=cap
        )
        assert result == original

    # ==================== Cache Config ====================

    def test_ir_cache_config_to_p(self):
        """Test IR CacheConfig → OpenAI cache params."""
        result = ChatCompletionsConfigOps.ir_cache_config_to_p(
            {"key": "test-key", "retention": "24h"}
        )
        assert result["prompt_cache_key"] == "test-key"
        assert result["prompt_cache_retention"] == "24h"

    def test_p_cache_config_to_ir(self):
        """Test OpenAI cache params → IR CacheConfig."""
        result = ChatCompletionsConfigOps.p_cache_config_to_ir(
            {"prompt_cache_key": "k1", "prompt_cache_retention": "in_memory"}
        )
        assert result["key"] == "k1"
        assert result["retention"] == "in-memory"

    def test_ir_cache_config_to_p_spells_retention_for_the_wire(self):
        """The IR's ``in-memory`` goes out as the wire's ``in_memory``."""
        result = ChatCompletionsConfigOps.ir_cache_config_to_p(
            cast(CacheConfig, {"retention": "in-memory"})
        )
        assert result["prompt_cache_retention"] == "in_memory"

    def test_cache_config_round_trip(self):
        """Test cache config round-trip."""
        original = cast(CacheConfig, {"key": "my-key", "retention": "24h"})
        provider = ChatCompletionsConfigOps.ir_cache_config_to_p(original)
        restored = ChatCompletionsConfigOps.p_cache_config_to_ir(provider)
        assert restored["key"] == original["key"]
        assert restored["retention"] == original["retention"]
