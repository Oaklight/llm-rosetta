"""The model switch accepts a desired state, not only a flip.

The panel coalesces a burst of flips and writes the final value once.  A
``{"enabled": bool}`` body must therefore set the state; an empty body keeps
the historical flip for other callers.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.admin.routes.config.models import toggle_model
from llm_rosetta_gateway.config import JsoncConfigIO


def _request(tmp_path) -> SimpleNamespace:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "p": {
                        "type": "openai--chat_completions",
                        "base_url": "https://a.example/v1",
                    }
                },
                "models": {"m": {"providers": [{"name": "p"}]}},
            }
        ),
        encoding="utf-8",
    )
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
        app=app, path_params={"name": "m"}, method="POST", headers={}, body=b""
    )
    request.json = lambda: json.loads(request.body)
    return request


def _on_disk(request) -> dict:
    return json.loads(open(request.app.config_path).read())


@pytest.mark.asyncio
async def test_a_desired_state_body_is_idempotent(tmp_path):
    request = _request(tmp_path)
    request.body = b'{"enabled": false}'

    first = json.loads((await toggle_model(request)).body)
    assert first == {"ok": True, "model": "m", "enabled": False}
    assert _on_disk(request)["models"]["m"]["enabled"] is False

    second = json.loads((await toggle_model(request)).body)
    assert second == {"ok": True, "model": "m", "enabled": False}


@pytest.mark.asyncio
async def test_an_empty_body_still_flips(tmp_path):
    request = _request(tmp_path)

    off = json.loads((await toggle_model(request)).body)
    assert off["enabled"] is False
    on = json.loads((await toggle_model(request)).body)
    assert on["enabled"] is True
