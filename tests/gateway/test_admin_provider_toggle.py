"""Runtime coverage for the provider toggle response (#1106).

The toggle endpoint reports the *effective* post-revalidation state: turning a
provider on clears the automatic-disable marker, but the reload validates the
config again, so a provider that is still invalid stays disabled and the
response says so instead of echoing the request.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.admin.routes.config.providers import toggle_provider
from llm_rosetta_gateway.config import JsoncConfigIO


def _request(tmp_path, raw: dict) -> SimpleNamespace:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    app = SimpleNamespace(
        config_path=str(path),
        config_io=JsoncConfigIO(),
        gateway_config=None,
        provider_validation_warnings=[],
        shim_source_signature=None,
        rate_limit_state=None,
    )
    app.admin = GatewayAdminContext(app)
    request = SimpleNamespace(
        app=app, path_params={"name": "p"}, method="POST", headers={}, body=b""
    )
    request.json = lambda: json.loads(request.body)
    return request


def _on_disk(request) -> dict:
    return json.loads(
        (request.app.config_path and open(request.app.config_path)).read()
    )


@pytest.mark.asyncio
async def test_toggle_off_then_on_returns_the_effective_state(tmp_path):
    raw = {
        "providers": {
            "p": {
                "type": "openai--chat_completions",
                "base_url": "https://a.example/v1",
            }
        },
        "models": {"m": {"providers": [{"name": "p"}]}},
    }
    request = _request(tmp_path, raw)

    off = json.loads((await toggle_provider(request)).body)
    assert off == {"ok": True, "provider": "p", "enabled": False}
    assert _on_disk(request)["providers"]["p"]["enabled"] is False

    on = json.loads((await toggle_provider(request)).body)
    assert on == {"ok": True, "provider": "p", "enabled": True}
    assert "enabled" not in _on_disk(request)["providers"]["p"]


@pytest.mark.asyncio
async def test_turning_on_a_still_invalid_provider_writes_nothing(tmp_path):
    """Enable is the moment a broken entry becomes loadable, or fatal.

    The document is built in memory first: a config the loader rejects must
    not reach the file, because the next process start would fail on it.
    """
    raw = {
        "providers": {"p": {"type": "open_responses", "enabled": False}},
        "models": {},
    }
    request = _request(tmp_path, raw)

    response = await toggle_provider(request)

    assert response.status_code == 400
    assert b"base_url" in response.body
    assert _on_disk(request)["providers"]["p"]["enabled"] is False


@pytest.mark.asyncio
async def test_a_desired_state_body_sets_the_state_instead_of_flipping(tmp_path):
    """The panel coalesces a burst into one write carrying the final value."""
    raw = {
        "providers": {
            "p": {
                "type": "openai--chat_completions",
                "base_url": "https://a.example/v1",
            }
        },
        "models": {"m": {"providers": [{"name": "p"}]}},
    }
    request = _request(tmp_path, raw)
    request.body = b'{"enabled": false}'

    off = json.loads((await toggle_provider(request)).body)
    assert off == {"ok": True, "provider": "p", "enabled": False}
    assert _on_disk(request)["providers"]["p"]["enabled"] is False

    # The same desired state is idempotent: it does not flip back on.
    again = json.loads((await toggle_provider(request)).body)
    assert again == {"ok": True, "provider": "p", "enabled": False}
    assert _on_disk(request)["providers"]["p"]["enabled"] is False


@pytest.mark.asyncio
async def test_a_bad_desired_state_body_is_refused(tmp_path):
    raw = {"providers": {"p": {"type": "openai--chat_completions", "base_url": "x"}}}
    request = _request(tmp_path, raw)
    request.body = b'{"enabled": "no"}'

    response = await toggle_provider(request)

    assert response.status_code == 400
    assert "enabled" in json.loads(response.body)["error"]
