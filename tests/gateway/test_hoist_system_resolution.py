"""A format with no inline system role forces hoisting at resolution.

Google generateContent and interactions accept system text only through a
top-level ``system_instruction``.  A mid-conversation system message left in
place is dropped, so the format's requirement outranks a shim or per-provider
``hoist_system_messages: false``; the admin panel shows the switch locked on.

Messages accepts the role on current models, so its switch stays configurable.
"""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.config import GatewayConfig


def _config(provider_type: str, **overrides) -> GatewayConfig:
    provider = {
        "api_key": "sk-test",
        "base_url": "https://api.example.com",
        "type": provider_type,
    }
    provider.update(overrides)
    return GatewayConfig(
        {
            "providers": {"test": provider},
            "models": {"model-test": "test"},
            "server": {},
        }
    )


def _route(cfg: GatewayConfig):
    route, _ = cfg.resolve(cfg.selection_context("model-test", "messages"))
    return route


@pytest.mark.parametrize("provider_type", ["google_generate", "google_interactions"])
class TestAHoistRequiredFormat:
    def test_defaults_on(self, provider_type: str) -> None:
        assert _route(_config(provider_type)).hoist_system_messages is True

    def test_an_off_override_is_ignored(self, provider_type: str) -> None:
        route = _route(_config(provider_type, hoist_system_messages=False))

        assert route.hoist_system_messages is True

    def test_a_vendor_shim_answers_the_same(self, provider_type: str) -> None:
        route = _route(_config(f"google--{provider_type}", hoist_system_messages=False))

        assert route.hoist_system_messages is True


class TestAnHoistOptionalFormat:
    def test_an_off_override_is_honoured(self) -> None:
        route = _route(_config("anthropic--messages", hoist_system_messages=False))

        assert route.hoist_system_messages is False

    def test_the_default_stays_on(self) -> None:
        assert _route(_config("anthropic--messages")).hoist_system_messages is True
