"""The resolver is the one lookup for a provider's lane."""

from __future__ import annotations

from typing import Any, cast

import pytest

from llm_rosetta_gateway.transport import (
    MissingLaneTransport,
    TransportResolver,
    resolver_for_app,
)


class _Transport:
    def __init__(self, name: str) -> None:
        self.name = name


class _Provider:
    def __init__(
        self,
        name: str,
        *,
        transport_key: str | None = None,
        transport: str = "http",
        config_name: str | None = None,
    ) -> None:
        self.name = name
        self.transport = transport
        self.config_name = config_name
        if transport_key is not None:
            self.transport_key = transport_key


class _App:
    def __init__(self, http: Any, lanes: dict[str, Any]) -> None:
        self.transport = http
        self.transports = lanes


def _resolver(
    http: Any | None = None, lanes: dict[str, Any] | None = None
) -> TransportResolver:
    return TransportResolver(
        cast(Any, http if http is not None else _Transport("http")), lanes or {}
    )


def test_for_key_returns_the_http_slot() -> None:
    http = _Transport("http")
    assert _resolver(http).for_key("http") is http


def test_for_key_returns_the_named_lane() -> None:
    lane = _Transport("acme:pigeon")
    assert _resolver(lanes={"acme:pigeon": lane}).for_key("acme:pigeon") is lane


def test_for_key_names_the_provider_and_missing_key() -> None:
    resolver = _resolver()
    with pytest.raises(MissingLaneTransport) as raised:
        resolver.for_key("acme:pigeon", provider_name="pigeon-provider")
    assert raised.value.provider_name == "pigeon-provider"
    assert raised.value.transport_key == "acme:pigeon"
    assert "pigeon-provider" in str(raised.value)


def test_for_provider_prefers_the_lane_key() -> None:
    http = _Transport("http")
    lane = _Transport("acme:pigeon")
    provider = _Provider("pigeon-provider", transport_key="acme:pigeon")
    assert _resolver(http, {"acme:pigeon": lane}).for_provider(provider) is lane


def test_for_provider_falls_back_to_the_transport_name() -> None:
    lane = _Transport("acme:pigeon")
    provider = _Provider("pigeon-provider", transport="acme:pigeon")
    assert _resolver(lanes={"acme:pigeon": lane}).for_provider(provider) is lane


def test_for_provider_defaults_to_http() -> None:
    http = _Transport("http")
    assert _resolver(http).for_provider(object()) is http


def test_for_provider_names_the_configured_provider() -> None:
    """The refusal names the operator's entry, not the shim behind it."""
    provider = _Provider(
        "chat_completions", transport_key="acme:pigeon", config_name="p"
    )
    with pytest.raises(MissingLaneTransport) as raised:
        _resolver().for_provider(provider)
    assert raised.value.provider_name == "p"
    assert "Provider 'p' declares transport" in str(raised.value)


def test_resolver_for_app_reads_the_current_attributes() -> None:
    http = _Transport("http")
    lane = _Transport("acme:pigeon")
    app = _App(http, {"acme:pigeon": lane})
    resolver = resolver_for_app(app)
    assert resolver.for_key("http") is http
    assert resolver.for_key("acme:pigeon") is lane


def test_resolver_for_app_requires_an_http_transport() -> None:
    with pytest.raises(RuntimeError, match="no HTTP transport"):
        resolver_for_app(object())
