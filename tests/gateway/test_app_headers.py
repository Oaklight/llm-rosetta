"""Tests for upstream header forwarding from gateway handlers."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import llm_rosetta_gateway.app as app_module
from llm_rosetta_gateway._vendor.httpserver import JSONResponse
from llm_rosetta_gateway.middleware.headers import build_upstream_extra_headers
from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway.routing import SelectionContext


def test_build_upstream_extra_headers_preserves_user_agent_and_responses_version():
    """Only explicitly supported client headers should be forwarded upstream."""
    request = MagicMock()
    request.headers = {
        "user-agent": "codex-cli/1.2.3",
        "openresponses-version": "2025-06-18",
        "authorization": "Bearer client-key",
    }

    headers = build_upstream_extra_headers(request, "req-123")

    assert headers == {
        "x-request-id": "req-123",
        "x-rosetta-hop-count": "1",
        "User-Agent": "codex-cli/1.2.3",
        "OpenResponses-Version": "2025-06-18",
    }


def test_build_upstream_extra_headers_forwards_session_header():
    """A shim-declared session header is forwarded from the client verbatim."""
    request = MagicMock()
    request.headers = {"x-opencode-session": "ses_client"}

    headers = build_upstream_extra_headers(
        request, "req-1", session_header="x-opencode-session"
    )

    assert headers["x-opencode-session"] == "ses_client"


def test_build_upstream_extra_headers_omits_absent_session_header():
    """No client session header -> nothing forwarded (the gateway derives one)."""
    request = MagicMock()
    request.headers = {}

    headers = build_upstream_extra_headers(
        request, "req-1", session_header="x-opencode-session"
    )

    assert "x-opencode-session" not in headers


def test_proxy_handler_forwards_user_agent_to_non_streaming_proxy(monkeypatch):
    """The main proxy handler should pass client User-Agent to the upstream call."""
    captured_headers: dict[str, str] = {}

    class _Config:
        models = {"gpt-test": "test-provider"}
        error_dumps_enabled = False
        provider_key_affinity: dict[str, bool] = {}

        def __init__(self):
            from llm_rosetta_gateway.middleware.circuit_breaker import (
                CircuitBreakerConfig,
                CircuitBreakerRegistry,
            )

            self.circuit_breaker_registry = CircuitBreakerRegistry(
                CircuitBreakerConfig(enabled=False)
            )

        def selection_context(
            self,
            model,
            source_format,
            pinned_provider=None,
            pinned_lane=None,
            capability_probe=False,
        ):
            return SelectionContext(model, source_format)

        def resolve(self, ctx):
            return (
                ResolvedRoute(
                    source_provider=ctx.source_format,
                    target_provider="chat_completions",
                    provider_name="test-provider",
                ),
                MagicMock(),
            )

    async def _fake_handle_non_streaming(*args: Any, **kwargs: Any):
        captured_headers.update(kwargs["extra_headers"])
        return JSONResponse({"ok": True}), {}

    monkeypatch.setattr(
        app_module.routes_llm, "handle_non_streaming", _fake_handle_non_streaming
    )

    request = MagicMock()
    request.headers = {"user-agent": "codex-cli/1.2.3"}
    request.json.return_value = {
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "hello"}],
    }
    request.app.gateway_config = _Config()
    request.app.metadata_store = MagicMock()
    request.app.metrics = None
    request.app.request_log = None
    request.app.persistence = None
    request.app.profiler_state = None

    response = asyncio.run(app_module._proxy_handler(request, "chat_completions"))

    assert response.status_code == 200
    assert captured_headers["User-Agent"] == "codex-cli/1.2.3"
    assert "x-request-id" in captured_headers
