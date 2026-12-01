"""Reading each vendor's own models listing, and the cache in front of it."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.transport.http import model_limits

# ---------------------------------------------------------------------------
# Normalisation: one shape per vendor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            # Anthropic /v1/models
            {
                "data": [
                    {"id": "claude-x", "max_input_tokens": 200000, "max_tokens": 64000}
                ]
            },
            {"claude-x": {"context_window": 200000, "max_output_tokens": 64000}},
        ),
        (
            # Google /v1beta/models
            {
                "models": [
                    {
                        "name": "models/gemini-x",
                        "inputTokenLimit": 1048576,
                        "outputTokenLimit": 65536,
                    }
                ]
            },
            {"gemini-x": {"context_window": 1048576, "max_output_tokens": 65536}},
        ),
        (
            # OpenRouter
            {
                "data": [
                    {
                        "id": "vendor/model",
                        "context_length": 128000,
                        "top_provider": {"max_completion_tokens": 16384},
                    }
                ]
            },
            {"vendor/model": {"context_window": 128000, "max_output_tokens": 16384}},
        ),
        (
            # DeepSeek and a compatible gateway
            {
                "data": [
                    {
                        "id": "deepseek-chat",
                        "context_window": 65536,
                        "max_output_tokens": 8192,
                    }
                ]
            },
            {"deepseek-chat": {"context_window": 65536, "max_output_tokens": 8192}},
        ),
        (
            # xAI and Cohere publish the window only
            {"models": [{"name": "command-a", "context_length": 256000}]},
            {"command-a": {"context_window": 256000}},
        ),
        (
            # OpenCode
            {
                "data": [
                    {"id": "opencode-x", "limit": {"context": 200000, "output": 32000}}
                ]
            },
            {"opencode-x": {"context_window": 200000, "max_output_tokens": 32000}},
        ),
    ],
    ids=["anthropic", "google", "openrouter", "deepseek", "cohere", "opencode"],
)
def test_each_vendor_shape_is_read(payload: Any, expected: dict[str, Any]) -> None:
    assert model_limits.normalize_limits(payload) == expected


def test_a_string_of_digits_is_read():
    payload = {"data": [{"id": "m", "context_length": " 128000 "}]}
    assert model_limits.normalize_limits(payload) == {"m": {"context_window": 128000}}


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.5, "many", "", None, [1]])
def test_an_invalid_figure_is_skipped(bad):
    payload = {"data": [{"id": "m", "context_length": bad, "max_tokens": 8}]}
    assert model_limits.normalize_limits(payload) == {"m": {"max_output_tokens": 8}}


def test_an_entry_with_no_figure_and_no_id_is_left_out():
    payload = {
        "data": [
            {"id": "with-limits", "context_length": 5},
            {"id": "without-limits"},
            {"context_length": 9},
            "not-a-dict",
        ]
    }
    assert model_limits.normalize_limits(payload) == {
        "with-limits": {"context_window": 5}
    }


def test_a_list_body_is_read_too():
    assert model_limits.normalize_limits([{"id": "m", "context_window": 7}]) == {
        "m": {"context_window": 7}
    }


def test_a_body_with_no_model_list_is_empty():
    assert model_limits.normalize_limits({"error": "nope"}) == {}
    assert model_limits.normalize_limits("nope") == {}


# ---------------------------------------------------------------------------
# The request itself
# ---------------------------------------------------------------------------


class _Response:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Client:
    """A stand-in for the vendored async client, recording each request."""

    def __init__(self, response: Any, calls: list[dict[str, Any]], **options: Any):
        self._response = response
        self._calls = calls
        self.options = options

    async def __aenter__(self) -> _Client:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    async def get(self, url: str, headers: dict[str, str] | None = None) -> Any:
        self._calls.append({"url": url, "headers": headers, "options": self.options})
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _provider(**overrides: Any) -> Any:
    base = {
        "name": "openai",
        "config_name": "openai",
        "base_url": "https://api.example.com/v1",
        "extra_headers": {"X-Shared": "1"},
        "proxy_url": None,
        "auth_headers": lambda: {"authorization": "Bearer k"},
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _patch_client(
    monkeypatch: pytest.MonkeyPatch, response: Any
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def make(**options: Any) -> _Client:
        return _Client(response, calls, **options)

    monkeypatch.setattr(model_limits.httpclient, "AsyncClient", make)
    # The reader accepts only a buffered response; the stand-in is one.
    monkeypatch.setattr(model_limits.httpclient, "Response", _Response)
    return calls


def test_the_base_url_and_path_join_and_the_credential_is_sent(monkeypatch):
    calls = _patch_client(
        monkeypatch, _Response(200, {"data": [{"id": "m", "context_length": 5}]})
    )

    found = asyncio.run(model_limits.fetch_model_limits(_provider(), "/v1/models"))

    assert found == {"m": {"context_window": 5}}
    assert calls[0]["url"] == "https://api.example.com/v1/v1/models"
    assert calls[0]["headers"] == {
        "X-Shared": "1",
        "authorization": "Bearer k",
    }


def test_an_absolute_models_path_is_used_as_written(monkeypatch):
    calls = _patch_client(monkeypatch, _Response(200, {"data": []}))

    asyncio.run(
        model_limits.fetch_model_limits(_provider(), "https://cat.example.com/models")
    )

    assert calls[0]["url"] == "https://cat.example.com/models"


def test_the_providers_proxy_and_timeout_reach_the_client(monkeypatch):
    calls = _patch_client(monkeypatch, _Response(200, {"data": []}))

    asyncio.run(
        model_limits.fetch_model_limits(
            _provider(proxy_url="http://proxy:8080"), "/models", timeout=3.0
        )
    )

    assert calls[0]["options"] == {"timeout": 3.0, "proxy": "http://proxy:8080"}


@pytest.mark.parametrize("status", [400, 404, 500])
def test_a_non_2xx_answer_is_no_data(monkeypatch, status):
    _patch_client(monkeypatch, _Response(status, {"data": []}))

    assert asyncio.run(model_limits.fetch_model_limits(_provider(), "/models")) is None


def test_a_transport_error_is_no_data(monkeypatch):
    _patch_client(monkeypatch, OSError("no route to host"))

    assert asyncio.run(model_limits.fetch_model_limits(_provider(), "/models")) is None


def test_a_body_that_is_not_json_is_no_data(monkeypatch):
    _patch_client(monkeypatch, _Response(200, ValueError("bad json")))

    assert asyncio.run(model_limits.fetch_model_limits(_provider(), "/models")) is None


def test_a_body_with_no_limits_is_no_data(monkeypatch):
    _patch_client(monkeypatch, _Response(200, {"data": [{"id": "m"}]}))

    assert asyncio.run(model_limits.fetch_model_limits(_provider(), "/models")) is None
