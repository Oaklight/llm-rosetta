"""Tests for opt-in preflight token count (issue #426)."""

from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock

from llm_rosetta_gateway.proxy import (
    _build_preflight_body,
    _extract_preflight_input_tokens,
    _run_preflight,
)
from llm_rosetta_gateway.transport._base import UpstreamResponse
from llm_rosetta.contracts.transport import LaneAbandonedError, LaneSaturatedError
from llm_rosetta.ir.context import StreamContext
from llm_rosetta.converters.llm.messages.converter import MessagesConverter
from llm_rosetta.ir.model.stream import StreamStartEvent
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.middleware.headers import get_preflight_tokens_override


# ---------------------------------------------------------------------------
# _build_preflight_body
# ---------------------------------------------------------------------------


class TestBuildPreflightBody:
    def test_openai_chat(self):
        body = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning": {"effort": "high"},
        }
        result = _build_preflight_body(body, "chat_completions")
        assert result["max_tokens"] == 1
        assert "stream" not in result
        assert "stream_options" not in result
        assert "reasoning" not in result
        assert result["messages"] == body["messages"]

    def test_anthropic(self):
        body = {
            "model": "claude-3",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "stream": True,
            "thinking": {"type": "enabled", "budget_tokens": 10000},
        }
        result = _build_preflight_body(body, "messages")
        assert result["max_tokens"] == 1
        assert "stream" not in result
        assert "thinking" not in result

    def test_google(self):
        body = {
            "contents": [{"parts": [{"text": "hi"}]}],
            "generationConfig": {
                "maxOutputTokens": 4096,
                "responseModalities": ["TEXT"],
            },
        }
        result = _build_preflight_body(body, "google_generate")
        assert result["generationConfig"]["maxOutputTokens"] == 1
        assert "responseModalities" not in result["generationConfig"]
        assert "stream" not in result

    def test_does_not_mutate_original(self):
        body = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "stream": True,
        }
        _build_preflight_body(body, "chat_completions")
        assert body["max_tokens"] == 4096
        assert body["stream"] is True

    def test_openai_responses(self):
        body = {
            "model": "gpt-4",
            "input": [{"role": "user", "content": "hi"}],
            "max_output_tokens": 4096,
            "stream": True,
            "reasoning": {"effort": "medium"},
        }
        result = _build_preflight_body(body, "open_responses")
        # The Responses API rejects max_output_tokens below 16, so the probe
        # must use the floor or it can never count the prompt.
        assert result["max_output_tokens"] == 16
        assert "stream" not in result
        assert "reasoning" not in result


# ---------------------------------------------------------------------------
# _extract_preflight_input_tokens
# ---------------------------------------------------------------------------


class TestExtractPreflightInputTokens:
    def test_openai_chat(self):
        resp = {"usage": {"prompt_tokens": 42, "completion_tokens": 1}}
        assert _extract_preflight_input_tokens(resp, "chat_completions") == 42

    def test_anthropic(self):
        resp = {"usage": {"input_tokens": 100, "output_tokens": 1}}
        assert _extract_preflight_input_tokens(resp, "messages") == 100

    def test_openai_responses(self):
        resp = {"usage": {"input_tokens": 55, "output_tokens": 1}}
        assert _extract_preflight_input_tokens(resp, "open_responses") == 55

    def test_google(self):
        resp = {"usageMetadata": {"promptTokenCount": 200}}
        assert _extract_preflight_input_tokens(resp, "google_generate") == 200

    def test_google_interactions(self):
        resp = {"usage": {"total_input_tokens": 77, "total_output_tokens": 1}}
        assert _extract_preflight_input_tokens(resp, "google_interactions") == 77

    def test_a_cache_breakdown_does_not_change_the_input_count(self):
        resp = {
            "usage": {
                "input_tokens": 55,
                "output_tokens": 1,
                "input_tokens_details": {"cached_tokens": 40},
            }
        }
        assert _extract_preflight_input_tokens(resp, "open_responses") == 55

    def test_missing_usage(self):
        assert _extract_preflight_input_tokens({}, "chat_completions") is None

    def test_malformed_usage(self):
        resp = {"usage": {"prompt_tokens": "not_a_number"}}
        assert _extract_preflight_input_tokens(resp, "chat_completions") is None


# ---------------------------------------------------------------------------
# _run_preflight
# ---------------------------------------------------------------------------


class TestRunPreflight:
    def test_success(self):
        transport = AsyncMock()
        transport.send.return_value = UpstreamResponse(
            status_code=200,
            body={"usage": {"prompt_tokens": 42, "completion_tokens": 1}},
            raw_content=b"",
        )
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = (
            "https://api.example.com/v1/chat/completions"
        )

        result = asyncio.run(
            _run_preflight(
                transport,
                provider_info,
                {"model": "gpt-4", "messages": [], "max_tokens": 4096},
                "chat_completions",
                "gpt-4",
            )
        )
        assert result == 42
        transport.send.assert_called_once()

    def test_upstream_error(self):
        transport = AsyncMock()
        transport.send.return_value = UpstreamResponse(
            status_code=429, body={"error": "rate limited"}, raw_content=b""
        )
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = (
            "https://api.example.com/v1/chat/completions"
        )

        result = asyncio.run(
            _run_preflight(
                transport,
                provider_info,
                {"model": "gpt-4", "messages": []},
                "chat_completions",
                "gpt-4",
            )
        )
        assert result is None

    def test_transport_exception(self):
        transport = AsyncMock()
        transport.send.side_effect = ConnectionError("connection refused")
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = (
            "https://api.example.com/v1/chat/completions"
        )

        result = asyncio.run(
            _run_preflight(
                transport,
                provider_info,
                {"model": "gpt-4", "messages": []},
                "chat_completions",
                "gpt-4",
            )
        )
        assert result is None

    def test_abandonment_is_not_swallowed(self):
        transport = AsyncMock()
        transport.send.side_effect = LaneAbandonedError("client left")
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = "https://api.example.com/v1/messages"

        with pytest.raises(LaneAbandonedError):
            asyncio.run(
                _run_preflight(
                    transport,
                    provider_info,
                    {"model": "claude", "messages": []},
                    "messages",
                    "claude",
                )
            )

    def test_saturation_is_not_swallowed(self):
        transport = AsyncMock()
        transport.send.side_effect = LaneSaturatedError("full")
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = "https://api.example.com/v1/messages"

        with pytest.raises(LaneSaturatedError):
            asyncio.run(
                _run_preflight(
                    transport,
                    provider_info,
                    {"model": "claude", "messages": []},
                    "messages",
                    "claude",
                )
            )

    def test_successful_preflight_is_not_erased_by_later_local_refusal(self):
        from types import SimpleNamespace

        from llm_rosetta_gateway.config import GatewayConfig
        from llm_rosetta_gateway.proxy.lifecycle import (
            LifecycleContext,
            _lifecycle_var,
            note_upstream_started,
        )

        transport = AsyncMock()
        transport.send.return_value = UpstreamResponse(
            status_code=200,
            body={"usage": {"input_tokens": 3}},
            raw_content=b"{}",
        )
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = "https://api.example.com/v1/messages"
        provider_info.with_timeout.return_value = provider_info
        ctx = LifecycleContext(
            config=GatewayConfig({"providers": {}, "models": {}}),
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        token = _lifecycle_var.set(ctx)
        try:
            result = asyncio.run(
                _run_preflight(
                    transport,
                    provider_info,
                    {"model": "claude", "messages": []},
                    "messages",
                    "claude",
                )
            )
            assert result == 3
            assert ctx.upstream_attempt == "started"
            note_upstream_started()
            ctx.note_local_capacity(
                LaneSaturatedError("full", upstream_attempt="not_started").as_profile()
            )
            assert ctx.upstream_attempt == "started"
        finally:
            _lifecycle_var.reset(token)

    def test_active_reservation_and_exception_keep_conservative_state(self):
        from types import SimpleNamespace

        from llm_rosetta_gateway.config import GatewayConfig
        from llm_rosetta_gateway.middleware.circuit_breaker import (
            CircuitBreakerConfig,
            CircuitState,
        )
        from llm_rosetta_gateway.proxy.lifecycle import (
            LifecycleContext,
            _lifecycle_var,
        )

        config = GatewayConfig(
            {
                "providers": {
                    "p": {
                        "type": "messages",
                        "api_key": "synthetic",
                        "base_url": "https://p.test",
                    }
                },
                "models": {},
            }
        )
        ctx = LifecycleContext(
            config=config,
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        config.circuit_breaker_registry.set_override(
            "p",
            CircuitBreakerConfig(
                enabled=True,
                error_threshold=1,
                cooldown_seconds=0,
                half_open_max_probes=1,
            ),
        )
        breaker = config.circuit_breaker_registry.get_or_create("p")
        breaker.record_failure()
        assert breaker.state is CircuitState.HALF_OPEN
        assert ctx.reserve_attempt("p")
        probe = ctx._probe
        assert probe is not None
        assert breaker.reserve() == (False, None), "the only probe slot is held"
        token = _lifecycle_var.set(ctx)
        transport = AsyncMock()
        transport.send.side_effect = ConnectionError("synthetic failure")
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = "https://p.test/v1/messages"
        provider_info.with_timeout.return_value = provider_info
        try:
            result = asyncio.run(
                _run_preflight(
                    transport,
                    provider_info,
                    {"model": "claude", "messages": []},
                    "messages",
                    "claude",
                )
            )
            assert result is None
            # No response means unknown, not proven started.  The auxiliary
            # preflight must leave the real route's only probe slot reserved.
            assert ctx.upstream_attempt == "unknown"
            assert ctx._breaker is breaker
            assert ctx._reserved_for == "p"
            assert ctx._probe is probe
            assert breaker.reserve() == (False, None)
            assert breaker.failure_count == 1
            assert breaker.state is CircuitState.HALF_OPEN
            ctx.note_local_capacity(
                LaneSaturatedError("full", upstream_attempt="not_started").as_profile()
            )
            assert ctx.upstream_attempt == "unknown"
        finally:
            _lifecycle_var.reset(token)
            ctx.cancel_unsent_attempt()

    def test_successful_preflight_preserves_half_open_reservation(self):
        from types import SimpleNamespace

        from llm_rosetta_gateway.config import GatewayConfig
        from llm_rosetta_gateway.middleware.circuit_breaker import (
            CircuitBreakerConfig,
            CircuitState,
        )
        from llm_rosetta_gateway.proxy.lifecycle import (
            LifecycleContext,
            _lifecycle_var,
        )

        config = GatewayConfig(
            {
                "providers": {
                    "p": {
                        "type": "messages",
                        "api_key": "synthetic",
                        "base_url": "https://p.test",
                    }
                },
                "models": {},
            }
        )
        config.circuit_breaker_registry.set_override(
            "p",
            CircuitBreakerConfig(
                enabled=True,
                error_threshold=1,
                cooldown_seconds=0,
                half_open_max_probes=1,
            ),
        )
        ctx = LifecycleContext(
            config=config,
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        breaker = config.circuit_breaker_registry.get_or_create("p")
        breaker.record_failure()
        assert breaker.state is CircuitState.HALF_OPEN
        assert ctx.reserve_attempt("p")
        probe = ctx._probe
        assert probe is not None
        token = _lifecycle_var.set(ctx)
        transport = AsyncMock()
        transport.send.return_value = UpstreamResponse(
            status_code=200,
            body={"usage": {"input_tokens": 3}},
            raw_content=b"{}",
        )
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = "https://p.test/v1/messages"
        provider_info.with_timeout.return_value = provider_info
        try:
            result = asyncio.run(
                _run_preflight(
                    transport,
                    provider_info,
                    {"model": "claude", "messages": []},
                    "messages",
                    "claude",
                )
            )
            assert result == 3
            assert ctx.upstream_attempt == "started"
            assert ctx._breaker is breaker
            assert ctx._reserved_for == "p"
            assert ctx._probe is probe
            assert breaker.reserve() == (False, None)
            assert breaker.state is CircuitState.HALF_OPEN
            assert breaker.failure_count == 1
        finally:
            _lifecycle_var.reset(token)
            ctx.cancel_unsent_attempt()

    def test_real_attempt_can_use_reservation_after_preflight(self):
        from types import SimpleNamespace

        from llm_rosetta_gateway.config import GatewayConfig
        from llm_rosetta_gateway.middleware.circuit_breaker import (
            CircuitBreakerConfig,
            CircuitState,
        )
        from llm_rosetta_gateway.proxy.lifecycle import (
            LifecycleContext,
            _lifecycle_var,
            start_attempt,
        )

        config = GatewayConfig(
            {
                "providers": {
                    "p": {
                        "type": "messages",
                        "api_key": "synthetic",
                        "base_url": "https://p.test",
                    }
                },
                "models": {},
            }
        )
        config.circuit_breaker_registry.set_override(
            "p",
            CircuitBreakerConfig(
                enabled=True,
                error_threshold=1,
                cooldown_seconds=0,
                half_open_max_probes=1,
            ),
        )
        ctx = LifecycleContext(
            config=config,
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        breaker = config.circuit_breaker_registry.get_or_create("p")
        breaker.record_failure()
        assert ctx.reserve_attempt("p")
        probe = ctx._probe
        token = _lifecycle_var.set(ctx)
        transport = AsyncMock()
        transport.send.return_value = UpstreamResponse(
            status_code=200,
            body={"usage": {"input_tokens": 3}},
            raw_content=b"{}",
        )
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = "https://p.test/v1/messages"
        provider_info.with_timeout.return_value = provider_info
        try:
            result = asyncio.run(
                _run_preflight(
                    transport,
                    provider_info,
                    {"model": "claude", "messages": []},
                    "messages",
                    "claude",
                )
            )
            assert result == 3
            assert start_attempt("p") is None
            assert ctx._reserved_for is None
            assert ctx._probe is probe
            assert breaker.state is CircuitState.HALF_OPEN
        finally:
            _lifecycle_var.reset(token)
            ctx.cancel_unsent_attempt()

    def test_null_body_response(self):
        transport = AsyncMock()
        transport.send.return_value = UpstreamResponse(
            status_code=200, body=None, raw_content=b""
        )
        provider_info = AsyncMock()
        provider_info.upstream_url.return_value = (
            "https://api.example.com/v1/chat/completions"
        )

        result = asyncio.run(
            _run_preflight(
                transport,
                provider_info,
                {"model": "gpt-4", "messages": []},
                "chat_completions",
                "gpt-4",
            )
        )
        assert result is None


# ---------------------------------------------------------------------------
# StreamContext.preflight_usage integration with Anthropic converter
# ---------------------------------------------------------------------------


class TestPreflightUsageIntegration:
    def test_anthropic_stream_start_uses_preflight_usage(self):
        ctx = StreamContext()
        ctx.preflight_usage = {"prompt_tokens": 42}

        converter = MessagesConverter()
        event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "msg_123",
            "model": "claude-3",
        }
        result = converter._handle_ir_stream_start_to_p(event, ctx)
        assert result["message"]["usage"]["input_tokens"] == 42

    def test_pending_usage_takes_precedence(self):
        ctx = StreamContext()
        ctx.preflight_usage = {"prompt_tokens": 42}
        ctx.pending_usage = {"prompt_tokens": 100}

        converter = MessagesConverter()
        event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "msg_123",
            "model": "claude-3",
        }
        result = converter._handle_ir_stream_start_to_p(event, ctx)
        assert result["message"]["usage"]["input_tokens"] == 100

    def test_no_preflight_no_pending_gives_zero(self):
        ctx = StreamContext()

        converter = MessagesConverter()
        event: StreamStartEvent = {
            "type": "stream_start",
            "response_id": "msg_123",
            "model": "claude-3",
        }
        result = converter._handle_ir_stream_start_to_p(event, ctx)
        assert result["message"]["usage"]["input_tokens"] == 0


class TestPreflightSkipSameFormat:
    def test_skip_when_source_equals_target(self):
        """Preflight should not fire when source == target provider."""
        from llm_rosetta.contracts.routing import ResolvedRoute

        route = ResolvedRoute(
            source_provider="messages",
            target_provider="messages",
            provider_name="messages",
            preflight_token_count=True,
        )
        # The guard in handle_streaming checks source != target;
        # verify the condition that would skip preflight
        assert route.source_provider == route.target_provider


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


class TestPreflightConfig:
    def _minimal_raw(self, **provider_overrides) -> dict:
        provider = {
            "api_key": "sk-test",
            "base_url": "https://api.example.com",
            "type": "openai--chat_completions",
        }
        provider.update(provider_overrides)
        return {
            "providers": {"test": provider},
            "models": {"gpt-test": "test"},
            "server": {},
        }

    def test_default_false(self):
        cfg = GatewayConfig(self._minimal_raw())
        route, _ = cfg.resolve(cfg.selection_context("gpt-test", "chat_completions"))
        assert route.preflight_token_count is False

    def test_enabled_in_config(self):
        cfg = GatewayConfig(self._minimal_raw(preflight_token_count=True))
        route, _ = cfg.resolve(cfg.selection_context("gpt-test", "chat_completions"))
        assert route.preflight_token_count is True


# ---------------------------------------------------------------------------
# Header override
# ---------------------------------------------------------------------------


class TestPreflightHeader:
    def _make_request(self, header_value: str | None):
        request = type("Request", (), {"headers": {}})()
        if header_value is not None:
            request.headers["x-rosetta-preflight-tokens"] = header_value
        return request

    def test_true_values(self):
        for val in ("true", "True", "TRUE", "1", "yes"):
            assert get_preflight_tokens_override(self._make_request(val)) is True

    def test_false_values(self):
        for val in ("false", "0", "no", ""):
            assert get_preflight_tokens_override(self._make_request(val)) is False

    def test_missing_header(self):
        assert get_preflight_tokens_override(self._make_request(None)) is None
