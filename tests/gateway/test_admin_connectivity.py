"""The Connectivity settings pane: status, config save, start and stop.

Exposure reaches the admin panel, so it is refused unless the admin password
is strong and the API requires authentication.  The save route validates
through the same rules, persists through ``config_mutate`` and drives the
runtime manager, so the panel shows the real exposure state.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.admin.routes.config.connectivity import (
    get_connectivity,
    post_connectivity_start,
    post_connectivity_stop,
    put_connectivity,
)
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import JsoncConfigIO

STRONG = "".join(map(chr, (65, 97, 49, 33))) + "x" * 8
WEAK = "sec" + "ret"


class _FakeManager:
    """Records start and stop calls and reports a small status machine."""

    def __init__(self) -> None:
        self.socket = None
        self.port = 8765
        self.events: list[tuple[Any, ...]] = []
        self._state = "disabled"
        self._provider = "none"
        self._origin = None
        self._error = None

    def status(self) -> dict[str, Any]:
        return {
            "provider": self._provider,
            "status": self._state,
            "origin": self._origin,
            "error": self._error,
        }

    def start(self, config: Any) -> dict[str, Any]:
        self.events.append(("start", config.provider, dict(config.options)))
        self._provider = config.provider
        self._state = "active"
        self._origin = "https://tunnel.example.com"
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.events.append(("stop",))
        self._state = "stopped" if self._provider != "none" else "disabled"
        self._origin = None
        return self.status()


def _app(
    tmp_path: Any,
    raw: dict[str, Any],
    *,
    manager: _FakeManager | None = None,
) -> tuple[SimpleNamespace, Any, _FakeManager]:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    manager = manager or _FakeManager()
    app = SimpleNamespace(
        config_path=str(path),
        config_io=JsoncConfigIO(),
        gateway_config=None,
        connectivity_manager=manager,
        auth_state=None,
        provider_validation_warnings=[],
        shim_source_signature=None,
        rate_limit_state=None,
        transports={},
    )
    app.admin = GatewayAdminContext(app)
    return app, path, manager


def _request(app: Any, body: Any = None, method: str = "GET") -> SimpleNamespace:
    return SimpleNamespace(
        app=app,
        path_params={},
        method=method,
        headers={},
        query_params={},
        json=lambda: body,
    )


def _on_disk(path: Any) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _base(password: str = STRONG, **extra: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "providers": {},
        "models": {},
        "server": {"admin_password": password, "open_on_no_keys": False},
    }
    raw.update(extra)
    return raw


@pytest.mark.asyncio
async def test_view_reports_status_and_masks_the_token(tmp_path):
    raw = _base(
        connectivity={
            "provider": "cloudflare_auth",
            "options": {
                "token": "super-secret-token",
                "hostname": "llm.example.com",
                "binary": _binary(tmp_path),
            },
        }
    )
    app, _, manager = _app(tmp_path, raw)
    manager._provider = "cloudflare_auth"
    manager._state = "active"
    manager._origin = "https://llm.example.com"

    # Load the config from disk as the loader would.
    from llm_rosetta_gateway.app.admin_context import GatewayAdminContext

    manager_stub = manager
    manager_stub.port = 8765
    ctx = GatewayAdminContext(app)
    app.gateway_config = _served(raw)
    response = await get_connectivity(_request(app))
    payload = json.loads(response.body)

    assert payload["status"]["provider"] == "cloudflare_auth"
    assert payload["status"]["status"] == "active"
    assert payload["connectivity"]["provider"] == "cloudflare_auth"
    assert "token" not in payload["connectivity"]["options"]
    assert payload["token_set"] is True
    assert payload["password_error"] is None
    assert payload["refusal"] is None
    assert "cloudflare_quick" in payload["providers"]
    assert b"super-secret-token" not in response.body
    assert ctx.served_config() is app.gateway_config


def _served(raw: dict[str, Any]) -> Any:
    from llm_rosetta_gateway.config import GatewayConfig

    return GatewayConfig(raw)


def _binary(tmp_path: Any) -> str:
    path = tmp_path / "cloudflared"
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return str(path)


@pytest.mark.asyncio
async def test_view_reports_a_weak_password(tmp_path):
    app, _, manager = _app(tmp_path, _base(password=WEAK))
    manager.port = 8765
    app.gateway_config = _served(_base(password=WEAK))

    response = await get_connectivity(_request(app))
    payload = json.loads(response.body)

    assert payload["password_error"] is not None
    assert "strong" in payload["password_error"]


@pytest.mark.asyncio
async def test_save_with_weak_password_is_refused(tmp_path):
    raw = _base(password=WEAK)
    app, path, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)
    body = {
        "provider": "cloudflare_quick",
        "fallback": False,
        "options": {"binary": _binary(tmp_path)},
    }

    response = await put_connectivity(_request(app, body, method="PUT"))

    assert response.status_code == 400
    assert "strong" in json.loads(response.body)["error"]
    assert "connectivity" not in _on_disk(path)
    assert manager.events == []


@pytest.mark.asyncio
async def test_save_with_strong_password_persists_and_starts(tmp_path):
    raw = _base()
    binary = _binary(tmp_path)
    app, path, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)
    body = {
        "provider": "cloudflare_quick",
        "fallback": False,
        "options": {"binary": binary},
    }

    response = await put_connectivity(_request(app, body, method="PUT"))
    payload = json.loads(response.body)

    assert response.status_code == 200
    assert payload["ok"] is True
    assert payload["status"]["status"] == "active"
    assert payload["status"]["origin"] == "https://tunnel.example.com"
    assert _on_disk(path)["connectivity"] == {
        "provider": "cloudflare_quick",
        "fallback": False,
        "options": {"binary": binary},
    }
    assert manager.events == [("start", "cloudflare_quick", {"binary": binary})]


@pytest.mark.asyncio
async def test_save_keeps_the_stored_token_when_the_field_is_blank(tmp_path):
    binary = _binary(tmp_path)
    raw = _base(
        connectivity={
            "provider": "cloudflare_auth",
            "options": {
                "token": "stored-token",
                "hostname": "old.example.com",
                "binary": binary,
            },
        }
    )
    app, path, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)
    body = {
        "provider": "cloudflare_auth",
        "fallback": False,
        "options": {"hostname": "new.example.com", "binary": binary},
    }

    response = await put_connectivity(_request(app, body, method="PUT"))

    assert response.status_code == 200
    assert _on_disk(path)["connectivity"]["options"]["token"] == "stored-token"
    assert _on_disk(path)["connectivity"]["options"]["hostname"] == "new.example.com"
    assert manager.events[-1][0] == "start"


@pytest.mark.asyncio
async def test_save_none_disables_and_stops(tmp_path):
    binary = _binary(tmp_path)
    raw = _base(
        connectivity={
            "provider": "cloudflare_quick",
            "options": {"binary": binary},
        }
    )
    app, path, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)
    manager._provider = "cloudflare_quick"
    manager._state = "active"

    response = await put_connectivity(
        _request(app, {"provider": "none", "options": {}}, method="PUT")
    )

    assert response.status_code == 200
    assert "connectivity" not in _on_disk(path)
    assert manager.events[-1] == ("stop",)
    assert json.loads(response.body)["status"]["status"] == "stopped"


@pytest.mark.asyncio
async def test_start_and_stop_routes_drive_the_manager(tmp_path):
    binary = _binary(tmp_path)
    raw = _base(
        connectivity={
            "provider": "cloudflare_quick",
            "options": {"binary": binary},
        }
    )
    app, _, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)

    started = await post_connectivity_start(_request(app, method="POST"))
    assert started.status_code == 200
    assert manager.events[-1][0] == "start"
    assert json.loads(started.body)["status"]["status"] == "active"

    stopped = await post_connectivity_stop(_request(app, method="POST"))
    assert stopped.status_code == 200
    assert manager.events[-1] == ("stop",)
    assert json.loads(stopped.body)["status"]["status"] == "stopped"


@pytest.mark.asyncio
async def test_start_without_a_configured_provider_is_refused(tmp_path):
    raw = _base()
    app, _, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)

    response = await post_connectivity_start(_request(app, method="POST"))

    assert response.status_code == 400
    assert "No connectivity provider" in json.loads(response.body)["error"]
    assert manager.events == []


@pytest.mark.asyncio
async def test_start_refuses_a_weak_password(tmp_path):
    binary = _binary(tmp_path)
    raw = _base(
        password=WEAK,
        connectivity={
            "provider": "cloudflare_quick",
            "options": {"binary": binary},
        },
    )
    app, _, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)

    response = await post_connectivity_start(_request(app, method="POST"))

    assert response.status_code == 400
    assert "strong" in json.loads(response.body)["error"]
    assert manager.events == []


@pytest.mark.asyncio
async def test_reload_gate_stops_exposure_when_password_becomes_weak(tmp_path):
    binary = _binary(tmp_path)
    raw = _base(
        connectivity={
            "provider": "cloudflare_quick",
            "options": {"binary": binary},
        }
    )
    app, path, manager = _app(tmp_path, raw)
    app.gateway_config = _served(raw)
    manager._provider = "cloudflare_quick"
    manager._state = "active"
    manager._origin = "https://tunnel.example.com"

    weak = _base(
        password=WEAK,
        connectivity={
            "provider": "cloudflare_quick",
            "options": {"binary": binary},
        },
    )
    path.write_text(json.dumps(weak), encoding="utf-8")
    new_config = await app.admin.reload_config(str(path))

    assert new_config.admin_password == WEAK
    assert manager.events[-1] == ("stop",)
    assert manager._state == "stopped"


@pytest.mark.asyncio
async def test_save_preserves_env_placeholder_token(tmp_path, monkeypatch):
    monkeypatch.setenv("CF_TUNNEL_TOKEN", "expanded-secret")
    binary = _binary(tmp_path)
    on_disk = _base(
        connectivity={
            "provider": "cloudflare_auth",
            "options": {
                "token": "${CF_TUNNEL_TOKEN}",
                "hostname": "old.example.com",
                "binary": binary,
            },
        }
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(on_disk), encoding="utf-8")
    manager = _FakeManager()
    app = SimpleNamespace(
        config_path=str(path),
        config_io=JsoncConfigIO(),
        gateway_config=_served(
            _base(
                connectivity={
                    "provider": "cloudflare_auth",
                    "options": {
                        "token": "expanded-secret",
                        "hostname": "old.example.com",
                        "binary": binary,
                    },
                }
            )
        ),
        connectivity_manager=manager,
        auth_state=None,
        provider_validation_warnings=[],
        shim_source_signature=None,
        rate_limit_state=None,
        transports={},
    )
    app.admin = GatewayAdminContext(app)
    body = {
        "provider": "cloudflare_auth",
        "fallback": False,
        "options": {"hostname": "new.example.com", "binary": binary},
    }

    response = await put_connectivity(_request(app, body, method="PUT"))

    assert response.status_code == 200
    saved = _on_disk(path)["connectivity"]["options"]
    assert saved["token"] == "${CF_TUNNEL_TOKEN}"
    assert saved["hostname"] == "new.example.com"
    assert manager.events[-1][2]["token"] == "expanded-secret"


def test_config_payload_masks_the_connectivity_token():
    from llm_rosetta_gateway.admin.routes.config.payload import (
        _mask_connectivity_section,
    )

    masked = _mask_connectivity_section(
        {
            "provider": "cloudflare_auth",
            "options": {"token": "abcdefghijklmnop", "hostname": "llm.example.com"},
        }
    )
    assert masked["options"]["token"] != "abcdefghijklmnop"
    assert masked["options"]["hostname"] == "llm.example.com"
    assert _mask_connectivity_section(None) == {}


@pytest.mark.asyncio
async def test_view_reports_cloudflared_state(tmp_path):
    from llm_rosetta_gateway.connectivity import PINNED_VERSION

    raw = _base()
    app, _, _ = _app(tmp_path, raw)
    app.gateway_config = _served(raw)

    response = await get_connectivity(_request(app))
    payload = json.loads(response.body)

    assert payload["cloudflared_pinned"] == PINNED_VERSION
    assert isinstance(payload["cloudflared_supported"], bool)
    assert "cloudflared" in payload
    assert "cloudflared_update_available" in payload


@pytest.mark.asyncio
async def test_install_cloudflared_route(tmp_path, monkeypatch):
    from llm_rosetta_gateway.admin.routes.config.connectivity import (
        post_connectivity_install_cloudflared,
    )

    raw = _base()
    app, _, _ = _app(tmp_path, raw)
    app.gateway_config = _served(raw)
    calls: list[Any] = []

    def fake_install(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {
            "status": "installed",
            "path": "/tmp/tools/bin/cloudflared",
            "version": "2026.12.2",
            "previous_version": None,
            "sha256": "a" * 64,
            "size": 42,
        }

    monkeypatch.setattr(
        "llm_rosetta_gateway.connectivity.install_cloudflared", fake_install
    )
    response = await post_connectivity_install_cloudflared(_request(app, method="POST"))
    payload = json.loads(response.body)

    assert response.status_code == 200
    assert payload["ok"] is True
    assert payload["installed"]["version"] == "2026.12.2"
    assert calls and calls[0]["proxy"] is None


@pytest.mark.asyncio
async def test_install_cloudflared_route_maps_errors(tmp_path, monkeypatch):
    from llm_rosetta_gateway.admin.routes.config.connectivity import (
        post_connectivity_install_cloudflared,
    )
    from llm_rosetta_gateway.connectivity import ConnectivityError

    raw = _base()
    app, _, _ = _app(tmp_path, raw)
    app.gateway_config = _served(raw)

    def unsupported(**kwargs: Any) -> dict[str, Any]:
        raise ValueError("no cloudflared release is available for this platform")

    monkeypatch.setattr(
        "llm_rosetta_gateway.connectivity.install_cloudflared", unsupported
    )
    refused = await post_connectivity_install_cloudflared(_request(app, method="POST"))
    assert refused.status_code == 400

    def broken(**kwargs: Any) -> dict[str, Any]:
        raise ConnectivityError("checksum mismatch")

    monkeypatch.setattr("llm_rosetta_gateway.connectivity.install_cloudflared", broken)
    failed = await post_connectivity_install_cloudflared(_request(app, method="POST"))
    assert failed.status_code == 502
