"""The admin panel's permission-widening switch (#1922).

``allow_permission_widening`` is the one opt-out from the 400 that refuses a
conversion dropping a client restriction (#1865).  The provider editor now
writes it through the existing provider save path, and the save reloads the
config, so the served route carries the new value before the response returns.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.admin.routes.config.providers import put_provider
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import JsoncConfigIO


def _app(tmp_path: Any, raw: dict[str, Any]) -> tuple[SimpleNamespace, Any]:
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
    return app, path


def _request(app: SimpleNamespace, name: str, body: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        app=app,
        path_params={"name": name},
        method="PUT",
        headers={},
        json=lambda: body,
    )


def _raw(**provider_flags: Any) -> dict[str, Any]:
    provider: dict[str, Any] = {
        "type": "messages",
        "base_url": "https://a.example",
        "api_key": "sk-test",
    }
    provider.update(provider_flags)
    return {
        "providers": {"p": provider},
        "models": {"m": {"provider": "p", "capabilities": ["text", "tools"]}},
    }


def _body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "type": "messages",
        "base_url": "https://a.example",
        "api_key": "sk-test",
        "enabled": True,
    }
    body.update(overrides)
    return body


@pytest.mark.asyncio
async def test_the_switch_is_written_and_the_served_config_carries_it(
    tmp_path,
) -> None:
    app, path = _app(tmp_path, _raw())

    response = await put_provider(
        _request(app, "p", _body(allow_permission_widening=True))
    )

    assert response.status_code == 200
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["providers"]["p"]["allow_permission_widening"] is True
    assert app.gateway_config is not None
    assert app.gateway_config.provider_allow_permission_widening["p"] is True


@pytest.mark.asyncio
async def test_turning_it_off_reaches_the_served_config(tmp_path) -> None:
    app, path = _app(tmp_path, _raw(allow_permission_widening=True))

    response = await put_provider(
        _request(app, "p", _body(allow_permission_widening=False))
    )

    assert response.status_code == 200
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["providers"]["p"]["allow_permission_widening"] is False
    assert app.gateway_config.provider_allow_permission_widening["p"] is False


@pytest.mark.asyncio
async def test_the_default_stays_off(tmp_path) -> None:
    app, _ = _app(tmp_path, _raw())

    response = await put_provider(_request(app, "p", _body()))

    assert response.status_code == 200
    assert (
        app.gateway_config.provider_allow_permission_widening.get("p", False) is False
    )
