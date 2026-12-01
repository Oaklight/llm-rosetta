"""The MCP settings panel: the fetch allowlist and the exec bounds (#1922).

Both settings were reachable only through the config file.  The panel reads
the section through the same parsers the loader runs, and a save goes through
``config_mutate``, so the served policy changes before the route answers.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import fields
from types import SimpleNamespace
from typing import Any

import pytest

from _admin_app import fake_app

from llm_rosetta_gateway.admin.routes.config import payload
from llm_rosetta_gateway.admin.routes.config.mcp import put_mcp_settings
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import GatewayConfig, JsoncConfigIO
from llm_rosetta_gateway.transport.mcp_exec import ExecPolicy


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


def _request(app: SimpleNamespace, body: Any) -> SimpleNamespace:
    return SimpleNamespace(
        app=app,
        path_params={},
        method="PUT",
        headers={},
        json=lambda: body,
    )


def _on_disk(path: Any) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _defaults() -> dict[str, Any]:
    return {
        field.name: getattr(ExecPolicy(), field.name) for field in fields(ExecPolicy)
    }


async def _put(
    tmp_path: Any, raw: dict[str, Any], body: Any
) -> tuple[Any, SimpleNamespace, Any]:
    app, path = _app(tmp_path, raw)
    response = await put_mcp_settings(_request(app, body))
    return response, app, path


@pytest.mark.asyncio
async def test_a_save_writes_the_section_and_reloads_the_policy(tmp_path) -> None:
    response, app, path = await _put(
        tmp_path,
        {"providers": {}, "models": {}},
        {
            "fetch": {"allow_hosts": ["localhost", "10.0.0.0/8"]},
            "exec": {"max_steps": 3, "concurrency": 2},
        },
    )

    assert response.status_code == 200
    assert json.loads(response.body)["mcp"]["fetch"]["allow_hosts"] == [
        "10.0.0.0/8",
        "localhost",
    ]
    assert _on_disk(path)["mcp"] == {
        "fetch": {"allow_hosts": ["localhost", "10.0.0.0/8"]},
        "exec": {"max_steps": 3, "concurrency": 2},
    }
    served = app.gateway_config
    assert served is not None
    assert served.mcp_fetch_policy.allow_names == frozenset({"localhost"})
    assert served.mcp_exec_policy.max_steps == 3
    assert served.mcp_exec_policy.concurrency == 2
    # A bound the save did not name keeps the policy default.
    assert served.mcp_exec_policy.call_time_s == ExecPolicy().call_time_s


@pytest.mark.asyncio
async def test_a_partial_exec_save_keeps_the_stored_bounds(tmp_path) -> None:
    response, _, path = await _put(
        tmp_path,
        {
            "providers": {},
            "models": {},
            "mcp": {"exec": {"max_steps": 5, "total_time_s": 10.0}},
        },
        {"exec": {"max_steps": 7}},
    )

    assert response.status_code == 200
    assert _on_disk(path)["mcp"]["exec"] == {"max_steps": 7, "total_time_s": 10.0}


@pytest.mark.asyncio
async def test_an_empty_allowlist_drops_the_fetch_block(tmp_path) -> None:
    response, app, path = await _put(
        tmp_path,
        {
            "providers": {},
            "models": {},
            "mcp": {"fetch": {"allow_hosts": ["localhost"]}},
        },
        {"fetch": {"allow_hosts": []}},
    )

    assert response.status_code == 200
    assert "mcp" not in _on_disk(path)
    assert app.gateway_config.mcp_fetch_policy.allow_names == frozenset()


@pytest.mark.asyncio
async def test_an_empty_body_reloads_and_reports_the_defaults(tmp_path) -> None:
    response, app, path = await _put(tmp_path, {"providers": {}, "models": {}}, {})

    assert response.status_code == 200
    assert json.loads(response.body)["mcp"]["exec"] == _defaults()
    assert "mcp" not in _on_disk(path)
    assert app.gateway_config.mcp_exec_policy == ExecPolicy()


@pytest.mark.asyncio
async def test_an_env_placeholder_survives_a_partial_save(
    tmp_path, monkeypatch
) -> None:
    """The loader expands ``${ENV}`` first; the panel must not reject it."""
    monkeypatch.setenv("ALLOWED_HOST", "localhost")
    response, app, path = await _put(
        tmp_path,
        {
            "providers": {},
            "models": {},
            "mcp": {"fetch": {"allow_hosts": ["${ALLOWED_HOST}"]}},
        },
        {"exec": {"concurrency": 2}},
    )

    assert response.status_code == 200
    assert _on_disk(path)["mcp"]["fetch"] == {"allow_hosts": ["${ALLOWED_HOST}"]}
    assert app.gateway_config.mcp_fetch_policy.allow_names == frozenset({"localhost"})


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ({"fetch": {"allow_hosts": ["http://169.254.169.254"]}}, "allow_hosts"),
        ({"fetch": {"allow_hosts": "localhost"}}, "list of strings"),
        ({"fetch": {"allow_hosts": [""]}}, "empty entry"),
        ({"fetch": {"nope": []}}, "unknown key"),
        ({"exec": {"max_steps": 0}}, "max_steps"),
        ({"exec": {"max_steps": "8"}}, "max_steps"),
        ({"exec": {"nope": 1}}, "unknown key"),
        ({"other": {}}, "unknown key"),
    ],
)
@pytest.mark.asyncio
async def test_a_refused_save_writes_nothing(tmp_path, body, fragment) -> None:
    stored = {"providers": {}, "models": {}, "mcp": {"exec": {"max_steps": 5}}}
    response, app, path = await _put(tmp_path, stored, body)

    assert response.status_code == 400
    assert fragment in json.loads(response.body)["error"]
    # The loader may record its schema version on read; the MCP section is
    # what must not move.
    assert _on_disk(path)["mcp"] == stored["mcp"]
    assert app.gateway_config is None


@pytest.mark.asyncio
async def test_a_non_object_body_is_refused(tmp_path) -> None:
    response, _, path = await _put(tmp_path, {"providers": {}, "models": {}}, [])

    assert response.status_code == 400
    assert "must be an object" in json.loads(response.body)["error"]
    assert "mcp" not in _on_disk(path)


class TestTheConfigPayload:
    """The panel paints its form from the GET payload, not from the file."""

    @staticmethod
    def _request(monkeypatch, raw: dict[str, Any]) -> SimpleNamespace:
        monkeypatch.setattr(payload, "_get_config_path", lambda request: "/tmp/c.jsonc")
        monkeypatch.setattr(
            payload,
            "_get_config_io",
            lambda request: SimpleNamespace(load_raw=lambda path: raw),
        )
        monkeypatch.setattr(payload, "_shim_status_payload", lambda request: {})
        config = GatewayConfig({"providers": {}, "models": {}, "server": {}})
        config.credential_visible = False
        config.api_keys_db = None
        config.admin_session_idle_minutes = 30
        config.admin_session_remember_days = 30
        return SimpleNamespace(app=fake_app(gateway_config=config))

    def test_defaults_are_filled_in(self, monkeypatch) -> None:
        body = json.loads(
            asyncio.run(
                payload.get_config(
                    self._request(monkeypatch, {"providers": {}, "models": {}})
                )
            ).body
        )

        assert body["mcp"]["fetch"]["allow_hosts"] == []
        assert body["mcp"]["exec"] == _defaults()

    def test_the_stored_values_reach_the_panel(self, monkeypatch) -> None:
        body = json.loads(
            asyncio.run(
                payload.get_config(
                    self._request(
                        monkeypatch,
                        {
                            "providers": {},
                            "models": {},
                            "mcp": {
                                "fetch": {"allow_hosts": ["Example.COM."]},
                                "exec": {"max_steps": 2},
                            },
                        },
                    )
                )
            ).body
        )

        assert body["mcp"]["fetch"]["allow_hosts"] == ["example.com"]
        assert body["mcp"]["exec"]["max_steps"] == 2

    def test_a_placeholder_is_shown_resolved(self, monkeypatch) -> None:
        monkeypatch.setenv("ALLOWED_HOST", "localhost")
        body = json.loads(
            asyncio.run(
                payload.get_config(
                    self._request(
                        monkeypatch,
                        {"mcp": {"fetch": {"allow_hosts": ["${ALLOWED_HOST}"]}}},
                    )
                )
            ).body
        )

        assert body["mcp"]["fetch"]["allow_hosts"] == ["localhost"]

    def test_a_malformed_section_is_a_read_error(self, monkeypatch) -> None:
        response = asyncio.run(
            payload.get_config(self._request(monkeypatch, {"mcp": {"fetch": 3}}))
        )

        assert response.status_code == 500
        assert b"mcp.fetch" in response.body
