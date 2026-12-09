"""Tests for configurable gateway timeouts (server.upstream_timeout, server.read_timeout)."""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.config import GatewayConfig


def _minimal_raw(**server_overrides) -> dict:
    raw = {
        "providers": {
            "test": {
                "api_key": "sk-test",
                "base_url": "https://api.example.com",
                "type": "openai--chat_completions",
            }
        },
        "models": {"gpt-test": "test"},
        "server": {},
    }
    raw["server"].update(server_overrides)
    return raw


class TestTimeoutConfig:
    @pytest.mark.asyncio
    async def test_defaults(self):
        cfg = GatewayConfig(_minimal_raw())
        assert cfg.upstream_timeout == 300.0
        assert cfg.read_timeout == 300.0

    @pytest.mark.asyncio
    async def test_custom_upstream_timeout(self):
        cfg = GatewayConfig(_minimal_raw(upstream_timeout=600))
        assert cfg.upstream_timeout == 600.0

    @pytest.mark.asyncio
    async def test_custom_read_timeout(self):
        cfg = GatewayConfig(_minimal_raw(read_timeout=120))
        assert cfg.read_timeout == 120.0

    @pytest.mark.asyncio
    async def test_both_custom(self):
        cfg = GatewayConfig(_minimal_raw(upstream_timeout=900, read_timeout=60))
        assert cfg.upstream_timeout == 900.0
        assert cfg.read_timeout == 60.0

    @pytest.mark.asyncio
    async def test_float_coercion_from_int(self):
        cfg = GatewayConfig(_minimal_raw(upstream_timeout=10, read_timeout=20))
        assert isinstance(cfg.upstream_timeout, float)
        assert isinstance(cfg.read_timeout, float)

    @pytest.mark.asyncio
    async def test_float_coercion_from_string(self):
        cfg = GatewayConfig(_minimal_raw(upstream_timeout="450", read_timeout="90"))
        assert cfg.upstream_timeout == 450.0
        assert cfg.read_timeout == 90.0

    @pytest.mark.asyncio
    async def test_clamp_zero(self):
        cfg = GatewayConfig(_minimal_raw(upstream_timeout=0, read_timeout=0))
        assert cfg.upstream_timeout == 1.0
        assert cfg.read_timeout == 1.0

    @pytest.mark.asyncio
    async def test_clamp_negative(self):
        cfg = GatewayConfig(_minimal_raw(upstream_timeout=-10, read_timeout=-5))
        assert cfg.upstream_timeout == 1.0
        assert cfg.read_timeout == 1.0


class TestTimeoutWiring:
    @pytest.mark.asyncio
    async def test_transport_receives_upstream_timeout(self):
        from llm_rosetta_gateway.app import create_app

        cfg = GatewayConfig(_minimal_raw(upstream_timeout=600))
        app = await create_app(cfg)
        assert app.transport._pool._timeout == 600.0  # ty: ignore[unresolved-attribute]

    @pytest.mark.asyncio
    async def test_transport_receives_default_timeout(self):
        from llm_rosetta_gateway.app import create_app

        cfg = GatewayConfig(_minimal_raw())
        app = await create_app(cfg)
        assert app.transport._pool._timeout == 300.0  # ty: ignore[unresolved-attribute]

    @pytest.mark.asyncio
    async def test_app_receives_read_timeout(self):
        from llm_rosetta_gateway.app import create_app

        cfg = GatewayConfig(_minimal_raw(read_timeout=120))
        app = await create_app(cfg)
        assert app.read_timeout == 120.0

    @pytest.mark.asyncio
    async def test_app_receives_default_read_timeout(self):
        from llm_rosetta_gateway.app import create_app

        cfg = GatewayConfig(_minimal_raw())
        app = await create_app(cfg)
        assert app.read_timeout == 300.0


def test_the_transports_use_the_one_default():
    """A literal 300.0 in a transport would still pass a value-only test."""
    import inspect

    from llm_rosetta_gateway.transport.defaults import DEFAULT_UPSTREAM_TIMEOUT
    from llm_rosetta_gateway.transport.http.client_pool import HttpClientPool
    from llm_rosetta_gateway.transport.http.transport import HttpTransport

    for cls in (HttpTransport, HttpClientPool):
        default = inspect.signature(cls.__init__).parameters["timeout"].default
        assert default is DEFAULT_UPSTREAM_TIMEOUT
