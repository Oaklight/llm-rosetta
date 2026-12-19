"""Tests for routing loop detection (hop-count header + config validation)."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from llm_rosetta_gateway.config import detect_routing_loops
from llm_rosetta_gateway.middleware.headers import (
    HOP_COUNT_HEADER,
    MAX_HOPS,
    build_upstream_extra_headers,
    get_hop_count,
)
from llm_rosetta_gateway.middleware.hop_limit import create_hop_limit_hook
from llm_rosetta_gateway.routing import ModelRoute, ProviderEntry


# ---------------------------------------------------------------------------
# Hop-count header tests
# ---------------------------------------------------------------------------


def test_get_hop_count_absent():
    request = MagicMock()
    request.headers = {}
    assert get_hop_count(request) == 0


def test_get_hop_count_present():
    request = MagicMock()
    request.headers = {HOP_COUNT_HEADER: "2"}
    assert get_hop_count(request) == 2


def test_get_hop_count_invalid():
    request = MagicMock()
    request.headers = {HOP_COUNT_HEADER: "garbage"}
    assert get_hop_count(request) == 0


def test_get_hop_count_negative():
    request = MagicMock()
    request.headers = {HOP_COUNT_HEADER: "-5"}
    assert get_hop_count(request) == 0


def test_build_upstream_extra_headers_increments_hop_count():
    request = MagicMock()
    request.headers = {}
    headers = build_upstream_extra_headers(request, "req-1")
    assert headers[HOP_COUNT_HEADER] == "1"


def test_build_upstream_extra_headers_increments_existing_hop_count():
    request = MagicMock()
    request.headers = {HOP_COUNT_HEADER: "2"}
    headers = build_upstream_extra_headers(request, "req-1")
    assert headers[HOP_COUNT_HEADER] == "3"


# ---------------------------------------------------------------------------
# Config-time loop detection tests
# ---------------------------------------------------------------------------


def _route(provider: str, upstream: str | None = None) -> ModelRoute:
    return ModelRoute(
        [ProviderEntry(provider, upstream_model=upstream)], f"route-{provider}"
    )


def test_no_loops():
    models = {
        "argo:gpt-5.6-luna": _route("argo"),
        "claude-opus": _route("anthropic"),
    }
    upstream = {"argo:gpt-5.6-luna": "gpt56luna"}
    assert detect_routing_loops(models, upstream) == []


def test_upstream_collision():
    """upstream_model collides with another model key (non-cyclic chain)."""
    models = {
        "argo:gpt-5.6-luna": _route("argo"),
        "gpt56luna": _route("argo"),
    }
    upstream = {"argo:gpt-5.6-luna": "gpt56luna"}
    warnings = detect_routing_loops(models, upstream)
    assert len(warnings) == 1
    assert "argo:gpt-5.6-luna" in warnings[0]
    assert "gpt56luna" in warnings[0]
    assert "collision" in warnings[0]


def test_transitive_cycle():
    models = {
        "model-a": _route("p1"),
        "model-b": _route("p2"),
        "model-c": _route("p3"),
    }
    upstream = {
        "model-a": "model-b",
        "model-b": "model-c",
        "model-c": "model-a",
    }
    warnings = detect_routing_loops(models, upstream)
    assert len(warnings) == 1
    assert "routing loop" in warnings[0]
    assert "model-a" in warnings[0]


def test_per_entry_upstream_collision():
    """Per-provider upstream_model collides with another model key."""
    models = {
        "display-name": ModelRoute(
            [ProviderEntry("p1", upstream_model="internal-name")], "display-name"
        ),
        "internal-name": _route("p1"),
    }
    warnings = detect_routing_loops(models, {})
    assert len(warnings) == 1
    assert "display-name" in warnings[0]
    assert "internal-name" in warnings[0]


def test_no_loop_upstream_not_in_models():
    models = {
        "argo:gpt-5.6-luna": _route("argo"),
    }
    upstream = {"argo:gpt-5.6-luna": "gpt56luna"}
    assert detect_routing_loops(models, upstream) == []


def test_an_external_provider_collision_is_an_alias_not_a_loop():
    """An alias whose upstream happens to name another model is not a loop."""
    models = {
        "ergo-tara": _route("alcf-tara", "ergo"),
        "ergo": _route("alcf-minerva"),
    }
    providers = {
        "alcf-tara": "https://inference-api.alcf.anl.gov/tara/api/v1",
        "alcf-minerva": "https://inference-api.alcf.anl.gov/minerva/api/v1",
    }

    assert detect_routing_loops(models, {}, providers=providers) == []


def test_a_provider_back_at_the_gateway_is_a_loop():
    models = {
        "ergo-tara": _route("alcf-tara", "ergo"),
        "ergo": _route("alcf-minerva"),
    }
    providers = {"alcf-tara": "http://127.0.0.1:8765/v1"}

    warnings = detect_routing_loops(
        models, {}, providers=providers, host="0.0.0.0", port=8765
    )

    assert len(warnings) == 1
    assert "collision" in warnings[0]


def test_a_provider_on_the_configured_host_and_port_is_a_loop():
    models = {"alias": _route("gateway", "real"), "real": _route("other")}
    providers = {"gateway": "https://gateway.internal:8443/v1"}

    warnings = detect_routing_loops(
        models, {}, providers=providers, host="gateway.internal", port=8443
    )

    assert len(warnings) == 1
    assert "collision" in warnings[0]


def test_a_loopback_provider_on_another_port_is_not_a_loop():
    models = {"alias": _route("local", "real"), "real": _route("other")}
    providers = {"local": "http://127.0.0.1:11434/v1"}

    assert (
        detect_routing_loops(models, {}, providers=providers, host="0.0.0.0", port=8765)
        == []
    )


def test_a_lan_provider_address_matches_a_wildcard_bind(monkeypatch):
    from llm_rosetta_gateway.config import resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_local_addresses", lambda: {"192.168.1.10"})
    models = {"alias": _route("gateway", "real"), "real": _route("other")}
    providers = {"gateway": "http://192.168.1.10:8765/v1"}

    warnings = detect_routing_loops(
        models, {}, providers=providers, host="0.0.0.0", port=8765
    )

    assert len(warnings) == 1
    assert "collision" in warnings[0]


def test_a_wildcard_provider_url_matches_a_wildcard_bind():
    models = {"alias": _route("gateway", "real"), "real": _route("other")}
    providers = {"gateway": "http://0.0.0.0:8765/v1"}

    warnings = detect_routing_loops(
        models, {}, providers=providers, host="0.0.0.0", port=8765
    )

    assert len(warnings) == 1


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost.:8765/v1",
        "http://[::ffff:127.0.0.1]:8765/v1",
        "127.0.0.1:8765/v1",
    ],
)
def test_loopback_spellings_match_the_gateway_port(base_url):
    models = {"alias": _route("gateway", "real"), "real": _route("other")}
    providers = {"gateway": base_url}

    warnings = detect_routing_loops(
        models, {}, providers=providers, host="0.0.0.0", port=8765
    )

    assert len(warnings) == 1


def test_a_specific_loopback_bind_does_not_match_another_loopback_address():
    models = {"alias": _route("gateway", "real"), "real": _route("other")}
    providers = {"gateway": "http://127.0.0.2:8765/v1"}

    assert (
        detect_routing_loops(
            models, {}, providers=providers, host="127.0.0.1", port=8765
        )
        == []
    )


def test_a_specific_lan_bind_does_not_match_a_loopback_url():
    models = {"alias": _route("gateway", "real"), "real": _route("other")}
    providers = {"gateway": "http://127.0.0.1:8765/v1"}

    assert (
        detect_routing_loops(
            models, {}, providers=providers, host="192.168.1.10", port=8765
        )
        == []
    )


def test_a_scheme_less_url_without_a_port_is_not_a_loop():
    models = {"alias": _route("gateway", "real"), "real": _route("other")}
    providers = {"gateway": "127.0.0.1/v1"}

    assert (
        detect_routing_loops(models, {}, providers=providers, host="0.0.0.0", port=8765)
        == []
    )


def test_a_lane_without_a_base_url_logs_at_debug(monkeypatch):
    from llm_rosetta_gateway.config import resolve as resolve_mod

    messages: list[str] = []
    monkeypatch.setattr(
        resolve_mod.logger,
        "debug",
        lambda message, *args: messages.append(message % args),
    )
    models = {"alias": _route("gateway", "real"), "real": _route("other")}

    assert (
        detect_routing_loops(models, {}, providers={}, host="0.0.0.0", port=8765) == []
    )
    assert any("provider 'gateway' has no base_url" in m for m in messages)


def test_max_hops_constant():
    assert MAX_HOPS >= 2


# ---------------------------------------------------------------------------
# Hop-limit middleware tests
# ---------------------------------------------------------------------------


def _make_request(path: str = "/v1/chat/completions", hop_count: int | None = None):
    req = MagicMock()
    req.path = path
    req.headers = {}
    if hop_count is not None:
        req.headers[HOP_COUNT_HEADER] = str(hop_count)
    return req


def test_middleware_allows_normal_request():
    hook = create_hop_limit_hook()
    result = asyncio.run(hook(_make_request()))
    assert result is None


def test_middleware_allows_below_limit():
    hook = create_hop_limit_hook()
    result = asyncio.run(hook(_make_request(hop_count=MAX_HOPS - 1)))
    assert result is None


def test_middleware_rejects_at_limit():
    hook = create_hop_limit_hook()
    result = asyncio.run(hook(_make_request(hop_count=MAX_HOPS)))
    assert result is not None
    assert result.status_code == 508


def test_middleware_rejects_above_limit():
    hook = create_hop_limit_hook()
    result = asyncio.run(hook(_make_request(hop_count=MAX_HOPS + 5)))
    assert result is not None
    assert result.status_code == 508


def test_middleware_skips_admin_paths():
    hook = create_hop_limit_hook()
    result = asyncio.run(
        hook(_make_request(path="/admin/api/config", hop_count=MAX_HOPS + 1))
    )
    assert result is None


def test_middleware_skips_health_paths():
    hook = create_hop_limit_hook()
    result = asyncio.run(hook(_make_request(path="/health", hop_count=MAX_HOPS + 1)))
    assert result is None
