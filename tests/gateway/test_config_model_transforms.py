"""Model-level overrides of provider transform switches."""

from __future__ import annotations

from llm_rosetta_gateway.config import GatewayConfig


def _config(extra: dict | None = None) -> GatewayConfig:
    model = {
        "provider": "p",
        "upstream_model": "vendor/x",
        "supports_custom_tools": False,
        "hoist_system_messages": False,
        "preflight_token_count": True,
        "max_tool_description_length": 123,
    }
    if extra:
        model.update(extra)
    return GatewayConfig(
        {
            "providers": {
                "p": {
                    "type": "openai--chat_completions",
                    "base_url": "https://p.test",
                    "supports_custom_tools": True,
                    "hoist_system_messages": True,
                    "preflight_token_count": False,
                }
            },
            "models": {"m": model},
        }
    )


def test_model_transform_overrides_are_read() -> None:
    config = _config()

    assert config.model_supports_custom_tools == {"m": False}
    assert config.model_hoist_system_messages == {"m": False}
    assert config.model_preflight_token_count == {"m": True}
    assert config.model_max_tool_description_length == {"m": 123}


def test_a_model_without_overrides_inherits_the_provider_values() -> None:
    model = {
        "provider": "p",
        "upstream_model": "vendor/x",
    }
    config = GatewayConfig(
        {
            "providers": {
                "p": {
                    "type": "openai--chat_completions",
                    "base_url": "https://p.test",
                    "supports_custom_tools": True,
                    "hoist_system_messages": False,
                    "preflight_token_count": True,
                }
            },
            "models": {"m": model},
        }
    )

    assert config.model_supports_custom_tools == {}
    assert config.model_hoist_system_messages == {}
    assert config.model_preflight_token_count == {}


def test_a_model_override_outranks_the_provider_value() -> None:
    config = _config()
    config.provider_max_tool_description_length = {"p": 999}

    route, _ = config.resolve(config.selection_context("m", "chat_completions"))

    assert route.supports_custom_tools is False
    assert route.hoist_system_messages is False
    assert route.preflight_token_count is True
    assert route.max_tool_description_length == 123


def test_a_model_without_overrides_resolves_the_provider_values() -> None:
    config = GatewayConfig(
        {
            "providers": {
                "p": {
                    "type": "openai--chat_completions",
                    "base_url": "https://p.test",
                    "supports_custom_tools": True,
                    "hoist_system_messages": True,
                    "preflight_token_count": True,
                    "max_tool_description_length": 999,
                }
            },
            "models": {"m": {"provider": "p", "upstream_model": "vendor/x"}},
        }
    )

    route, _ = config.resolve(config.selection_context("m", "chat_completions"))

    assert route.supports_custom_tools is True
    assert route.hoist_system_messages is True
    assert route.preflight_token_count is True
    assert route.max_tool_description_length == 999
