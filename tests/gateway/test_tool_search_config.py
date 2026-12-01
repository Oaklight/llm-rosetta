"""The gateway's ``tool_search`` config section (#394)."""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.config.core import GatewayConfig


def test_the_bridge_is_off_by_default() -> None:
    config = GatewayConfig({})
    assert config.tool_search_bridge is False
    assert config.tool_search_top_k == 10
    assert config.tool_search_min_relative_score == 0.3


def test_the_section_is_read() -> None:
    config = GatewayConfig(
        {"tool_search": {"bridge": True, "top_k": 5, "min_relative_score": 0.5}}
    )
    assert config.tool_search_bridge is True
    assert config.tool_search_top_k == 5
    assert config.tool_search_min_relative_score == 0.5


@pytest.mark.parametrize(
    "section",
    [
        {"bridge": "yes"},
        {"top_k": 0},
        {"top_k": 1.5},
        {"min_relative_score": 2},
        {"min_relative_score": "high"},
        "not-an-object",
    ],
)
def test_a_malformed_section_fails_the_load(section) -> None:
    with pytest.raises(ValueError):
        GatewayConfig({"tool_search": section})
