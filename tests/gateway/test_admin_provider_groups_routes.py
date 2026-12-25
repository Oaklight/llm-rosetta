"""Route-level tests for the provider-group card.

A group is one account with several LLM channels.  These tests pin the card's
writes: a channel add/edit/remove/rename edits the grouped document (never the
compiled runtime entries), a rename rewrites the model lanes that name it, a
removal reports every lane before cascading, and the explicit alias action
never merges channels automatically.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.admin.routes.config import register_config_routes
from llm_rosetta_gateway.admin.routes.config.payload import _provider_groups_payload
from llm_rosetta_gateway.admin.routes.config.provider_groups import (
    apply_group_models,
    create_group_alias,
    delete_group_channel,
    delete_provider_group,
    get_group_channel_impact,
    put_group_channel,
    put_provider_group,
    toggle_group_channel,
)
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import GatewayConfig, JsoncConfigIO


def _group_document() -> dict[str, Any]:
    return {
        "provider_groups": {
            "argo": {
                "label": "Argo",
                "logo": "argo",
                "api_key": "sk-group-secret",
                "models_path": "/v1/models",
                "channels": {
                    "chat": {
                        "shim": "openai--chat_completions",
                        "base_url": "https://argo.test",
                    },
                    "resp": {
                        "shim": "openai--open_responses",
                        "base_url": "https://argo.test",
                    },
                },
            }
        },
        "models": {},
    }


def _request(
    tmp_path: Path,
    raw: dict[str, Any],
    *,
    path_params: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    query: dict[str, list[str]] | None = None,
    method: str = "PUT",
) -> SimpleNamespace:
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
    return SimpleNamespace(
        app=app,
        path_params=path_params or {},
        method=method,
        headers={},
        query_params=query or {},
        json=lambda: dict(body or {}),
    )


def _on_disk(request: SimpleNamespace) -> dict[str, Any]:
    return json.loads(Path(request.app.config_path).read_text(encoding="utf-8"))


def _accepts(request: SimpleNamespace) -> GatewayConfig:
    return GatewayConfig(_on_disk(request))


@pytest.mark.asyncio
async def test_add_channel_compiles_to_a_runtime_id(tmp_path: Path):
    raw = _group_document()
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "mini"},
        body={
            "shim": "minimax--messages",
            "base_url": "https://argo.test/mini",
            "enabled": True,
        },
    )

    payload = json.loads((await put_group_channel(request)).body)

    assert payload["ok"] is True
    assert payload["id"] == "argo/mini"
    on_disk = _on_disk(request)
    # The compiled id is never written into ``providers``.
    assert "providers" not in on_disk or "argo/mini" not in on_disk["providers"]
    assert on_disk["provider_groups"]["argo"]["channels"]["mini"] == {
        "shim": "minimax--messages",
        "base_url": "https://argo.test/mini",
    }
    assert "argo/mini" in _accepts(request).providers


@pytest.mark.asyncio
async def test_edit_channel_keeps_fields_the_form_omitted(tmp_path: Path):
    raw = _group_document()
    raw["provider_groups"]["argo"]["channels"]["chat"]["timeout"] = 30
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "chat"},
        body={"base_url": "https://changed.test"},
    )

    await put_group_channel(request)

    channel = _on_disk(request)["provider_groups"]["argo"]["channels"]["chat"]
    assert channel["base_url"] == "https://changed.test"
    assert channel["timeout"] == 30, "an omitted key keeps its stored value"


@pytest.mark.asyncio
async def test_channel_cannot_carry_the_group_credential(tmp_path: Path):
    request = _request(
        tmp_path,
        _group_document(),
        path_params={"group": "argo", "channel": "chat"},
        body={"api_key": "sk-channel"},
    )

    response = await put_group_channel(request)

    assert response.status_code == 400
    assert "group credential" in json.loads(response.body)["error"]


@pytest.mark.asyncio
async def test_rename_channel_rewrites_every_model_lane(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {
        "shared": {
            "providers": [
                {"name": "argo/chat", "upstream_model": "u1"},
                {"name": "argo/resp", "upstream_model": "u1"},
            ]
        }
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "chat2"},
        body={
            "rename_from": "chat",
            "shim": "openai--chat_completions",
            "base_url": "https://argo.test",
        },
    )

    payload = json.loads((await put_group_channel(request)).body)

    assert payload["renamed_lanes"] == [{"model": "shared", "upstream_model": "u1"}]
    on_disk = _on_disk(request)
    assert "chat" not in on_disk["provider_groups"]["argo"]["channels"]
    lanes = on_disk["models"]["shared"]["providers"]
    assert [lane["name"] for lane in lanes] == ["argo/chat2", "argo/resp"]
    config = _accepts(request)
    assert [lane.name for lane in config.models["shared"].providers] == [
        "argo/chat2",
        "argo/resp",
    ]


@pytest.mark.asyncio
async def test_remove_reports_every_lane_and_refuses_the_default(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {
        "shared": {
            "providers": [
                {"name": "argo/chat", "upstream_model": "u1"},
                {"name": "argo/resp", "upstream_model": "u1"},
            ]
        },
        "solo": {"provider": "argo/chat", "upstream_model": "u2"},
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "chat"},
        method="DELETE",
    )

    response = await delete_group_channel(request)

    assert response.status_code == 409
    payload = json.loads(response.body)
    assert payload["impact"]["deleted"] == ["solo"]
    assert payload["impact"]["trimmed"] == ["shared"]
    assert {
        (lane["model"], lane["upstream_model"]) for lane in payload["impact"]["lanes"]
    } == {
        ("shared", "u1"),
        ("solo", "u2"),
    }
    assert "chat" in _on_disk(request)["provider_groups"]["argo"]["channels"]


@pytest.mark.asyncio
async def test_remove_trim_keeps_models_with_another_lane(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {
        "shared": {
            "providers": [
                {"name": "argo/chat", "upstream_model": "u1"},
                {"name": "argo/resp", "upstream_model": "u1"},
            ]
        },
        "solo": {"provider": "argo/chat", "upstream_model": "u2"},
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "chat"},
        query={"cascade": ["trim"]},
        method="DELETE",
    )

    payload = json.loads((await delete_group_channel(request)).body)

    assert payload["cascade_deleted_models"] == ["solo"]
    assert payload["cascade_trimmed_models"] == ["shared"]
    on_disk = _on_disk(request)
    assert "chat" not in on_disk["provider_groups"]["argo"]["channels"]
    assert "solo" not in on_disk["models"]
    assert on_disk["models"]["shared"]["provider"] == "argo/resp"


@pytest.mark.asyncio
async def test_one_channel_may_not_be_removed_alone(tmp_path: Path):
    raw = _group_document()
    del raw["provider_groups"]["argo"]["channels"]["resp"]
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "chat"},
        method="DELETE",
    )

    response = await delete_group_channel(request)

    assert response.status_code == 409
    assert json.loads(response.body)["kind"] == "last_channel"
    assert "chat" in _on_disk(request)["provider_groups"]["argo"]["channels"]


@pytest.mark.asyncio
async def test_impact_endpoint_reads_the_document(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {"m": {"provider": "argo/chat", "upstream_model": "u"}}
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "chat"},
        method="GET",
    )

    payload = json.loads((await get_group_channel_impact(request)).body)

    assert payload["ok"] is True
    assert payload["lanes"] == [{"model": "m", "upstream_model": "u"}]
    assert payload["deleted"] == ["m"]


@pytest.mark.asyncio
async def test_toggle_channel_only_touches_its_own_entry(tmp_path: Path):
    raw = _group_document()
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo", "channel": "chat"},
        method="POST",
    )

    payload = json.loads((await toggle_group_channel(request)).body)

    assert payload["enabled"] is False
    channels = _on_disk(request)["provider_groups"]["argo"]["channels"]
    assert channels["chat"]["enabled"] is False
    assert "enabled" not in channels["resp"]
    assert "argo/chat" not in _accepts(request).providers


@pytest.mark.asyncio
async def test_alias_creates_one_explicit_multi_lane_model(tmp_path: Path):
    request = _request(
        tmp_path,
        _group_document(),
        path_params={"group": "argo"},
        body={
            "model": "claude-sonnet",
            "lanes": [
                {"channel": "chat", "upstream_model": "claude-sonnet"},
                {"channel": "resp", "upstream_model": "claude-sonnet"},
            ],
            "capabilities": ["text", "tools"],
        },
        method="POST",
    )

    payload = json.loads((await create_group_alias(request)).body)

    assert payload["ok"] is True
    assert [lane["channel"] for lane in payload["added"]] == ["chat", "resp"]
    config = _accepts(request)
    route = config.models["claude-sonnet"]
    assert [lane.name for lane in route.providers] == ["argo/chat", "argo/resp"]
    assert [lane.upstream_model for lane in route.providers] == [
        "claude-sonnet",
        "claude-sonnet",
    ]


@pytest.mark.asyncio
async def test_alias_does_not_merge_an_existing_lane_twice(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {"existing": {"provider": "argo/chat", "upstream_model": "u"}}
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo"},
        body={
            "model": "existing",
            "lanes": [{"channel": "chat", "upstream_model": "u"}],
        },
        method="POST",
    )

    response = await create_group_alias(request)

    assert response.status_code == 409
    assert "already routes every requested" in json.loads(response.body)["error"]
    assert _on_disk(request)["models"]["existing"] == {
        "provider": "argo/chat",
        "upstream_model": "u",
    }


@pytest.mark.asyncio
async def test_alias_adds_the_missing_lane_and_keeps_the_rest(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {"existing": {"provider": "argo/chat", "upstream_model": "u"}}
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo"},
        body={
            "model": "existing",
            "lanes": [
                {"channel": "chat", "upstream_model": "u"},
                {"channel": "resp", "upstream_model": "u"},
            ],
        },
        method="POST",
    )

    payload = json.loads((await create_group_alias(request)).body)

    assert payload["skipped"] == [{"channel": "chat", "upstream_model": "u"}]
    assert payload["added"] == [{"channel": "resp", "upstream_model": "u"}]
    route = _accepts(request).models["existing"]
    assert [lane.name for lane in route.providers] == ["argo/chat", "argo/resp"]


def test_group_payload_is_visible_by_default():
    """Groups are a released feature: no environment gate hides the card."""
    config = GatewayConfig(_group_document())
    assert "argo" in _provider_groups_payload(config)


def test_group_payload_carries_status_and_no_secret():
    raw = _group_document()
    raw["provider_groups"]["argo"]["channels"]["resp"]["enabled"] = False
    raw["models"] = {"m": {"provider": "argo/chat", "upstream_model": "u"}}
    config = GatewayConfig(raw)

    payload = _provider_groups_payload(config)

    group = payload["argo"]
    assert group["status"] == "ok", "one enabled channel keeps the group serving"
    assert group["model_count"] == 1
    assert group["channels"]["chat"]["status"] == "ok"
    assert group["channels"]["chat"]["model_count"] == 1
    assert group["channels"]["chat"]["format"] == "chat_completions"
    assert group["channels"]["resp"]["status"] == "off"
    assert group["channels"]["resp"]["format"] == "open_responses"
    assert group["channels"]["chat"]["base_url"] == "https://argo.test"
    assert "sk-group-secret" not in json.dumps(payload)


def test_group_payload_reports_a_failed_channel():
    raw = _group_document()
    config = GatewayConfig(raw)
    # The startup validation records the failure on the compiled raw entry (the
    # same marker a flat provider would carry); the payload reads it.
    config.raw_providers["argo/chat"]["_auto_disabled"] = {
        "reason": "unknown shim",
        "category": "unknown_shim",
        "shim": "no--such_shim",
    }

    payload = _provider_groups_payload(config)

    channel = payload["argo"]["channels"]["chat"]
    assert channel["status"] == "failed"
    assert channel["_auto_disabled"]["category"]
    assert payload["argo"]["status"] == "failed"


@pytest.mark.asyncio
async def test_group_settings_update_only_the_group_entry(tmp_path: Path):
    request = _request(
        tmp_path,
        _group_document(),
        path_params={"group": "argo"},
        body={"label": "Argo Two", "models_path": "/v2/models"},
    )

    payload = json.loads((await put_provider_group(request)).body)

    assert payload == {"ok": True, "group": "argo"}
    group = _on_disk(request)["provider_groups"]["argo"]
    assert group["label"] == "Argo Two"
    assert group["models_path"] == "/v2/models"
    # The channels and the credential are untouched by the settings form.
    assert group["api_key"] == "sk-group-secret"
    assert set(group["channels"]) == {"chat", "resp"}


def _group_with_models() -> dict[str, Any]:
    raw = _group_document()
    raw["providers"] = {
        "flat": {
            "type": "openai--chat_completions",
            "base_url": "https://flat.test",
            "api_key": "sk-flat",
        }
    }
    raw["models"] = {
        "shared": {"providers": ["argo/chat", "flat"]},
        "only": "argo/resp",
    }
    return raw


@pytest.mark.asyncio
async def test_delete_group_refuses_by_default_then_trims_on_request(tmp_path: Path):
    raw = _group_with_models()
    refusal = await delete_provider_group(
        _request(tmp_path, raw, path_params={"group": "argo"}, method="DELETE")
    )

    assert refusal.status_code == 409
    assert "shared" in json.loads(refusal.body)["error"]

    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo"},
        query={"cascade": ["trim"]},
        method="DELETE",
    )
    payload = json.loads((await delete_provider_group(request)).body)

    assert payload["ok"] is True
    assert payload["cascade_deleted_models"] == ["only"]
    assert payload["cascade_trimmed_models"] == ["shared"]
    on_disk = _on_disk(request)
    assert "argo" not in on_disk["provider_groups"]
    assert "argo/chat" not in json.dumps(on_disk["models"])
    assert _accepts(request).models["shared"].providers[0].name == "flat"


@pytest.mark.asyncio
async def test_delete_group_sees_a_typed_model_naming_the_group_id(tmp_path: Path):
    raw = _group_document()
    raw["provider_groups"]["argo"]["embeddings"] = {
        "format": "openai",
        "base_url": "https://embed.test",
    }
    raw["models"] = {"embed": {"provider": "argo", "type": "embeddings"}}

    response = await delete_provider_group(
        _request(tmp_path, raw, path_params={"group": "argo"}, method="DELETE")
    )

    assert response.status_code == 409
    assert "embed" in json.loads(response.body)["error"]


def _fetch_all_body(*models: dict[str, Any]) -> dict[str, Any]:
    return {"models": list(models)}


def _fetch_all_model(name: str, *lanes: tuple[str, str | None]) -> dict[str, Any]:
    return {
        "name": name,
        "lanes": [
            {"channel": channel, "upstream_model": upstream}
            for channel, upstream in lanes
        ],
        "capabilities": ["text", "tools"],
    }


@pytest.mark.asyncio
async def test_fetch_all_apply_merges_selected_models_with_their_own_upstreams(
    tmp_path: Path,
):
    request = _request(
        tmp_path,
        _group_document(),
        path_params={"group": "argo"},
        body=_fetch_all_body(
            _fetch_all_model("shared", ("chat", "u-chat"), ("resp", "u-resp")),
            _fetch_all_model("solo", ("chat", "u-solo")),
        ),
        method="POST",
    )

    response = await apply_group_models(request)

    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["created_models"] == ["shared", "solo"]
    assert len(payload["added"]) == 3
    assert payload["skipped"] == []
    config = _accepts(request)
    shared = config.models["shared"]
    assert [lane.name for lane in shared.providers] == ["argo/chat", "argo/resp"]
    assert [lane.upstream_model for lane in shared.providers] == ["u-chat", "u-resp"]
    assert config.models["solo"].providers[0].name == "argo/chat"
    on_disk = _on_disk(request)
    assert set(on_disk["provider_groups"]["argo"]["channels"]) == {"chat", "resp"}
    assert on_disk["providers"] == {}, "compiled channels are never written flat"


@pytest.mark.asyncio
async def test_fetch_all_apply_preserves_existing_lanes_and_settings(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {
        "shared": {
            "provider": "argo/chat",
            "upstream_model": "u-chat",
            "capabilities": ["text"],
        }
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo"},
        body=_fetch_all_body(
            _fetch_all_model("shared", ("chat", "u-chat"), ("resp", "u-resp"))
        ),
        method="POST",
    )

    payload = json.loads((await apply_group_models(request)).body)

    assert [(row["channel"], row["upstream_model"]) for row in payload["added"]] == [
        ("resp", "u-resp")
    ]
    assert payload["skipped"] == [
        {"model": "shared", "channel": "chat", "upstream_model": "u-chat"}
    ]
    entry = _on_disk(request)["models"]["shared"]
    assert entry["capabilities"] == ["text"]
    assert entry["providers"] == [
        {"name": "argo/chat", "upstream_model": "u-chat", "weight": 1},
        {"name": "argo/resp", "upstream_model": "u-resp"},
    ]


@pytest.mark.asyncio
async def test_fetch_all_apply_validates_every_row_before_writing(tmp_path: Path):
    request = _request(
        tmp_path,
        _group_document(),
        path_params={"group": "argo"},
        body=_fetch_all_body(
            _fetch_all_model("would-be-new", ("chat", "u-chat")),
            _fetch_all_model("bad", ("missing", "u-missing")),
        ),
        method="POST",
    )

    response = await apply_group_models(request)

    assert response.status_code == 404
    assert _on_disk(request)["models"] == {}


@pytest.mark.asyncio
async def test_fetch_all_apply_refuses_a_disabled_channel_without_partial_write(
    tmp_path: Path,
):
    raw = _group_document()
    raw["provider_groups"]["argo"]["channels"]["resp"]["enabled"] = False
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo"},
        body=_fetch_all_body(
            _fetch_all_model("new", ("chat", "u-chat"), ("resp", "u-resp"))
        ),
        method="POST",
    )

    response = await apply_group_models(request)

    assert response.status_code == 409
    assert "disabled" in json.loads(response.body)["error"]
    assert _on_disk(request)["models"] == {}


@pytest.mark.asyncio
async def test_fetch_all_apply_rejects_duplicate_aliases(tmp_path: Path):
    request = _request(
        tmp_path,
        _group_document(),
        path_params={"group": "argo"},
        body=_fetch_all_body(
            _fetch_all_model("same", ("chat", "u1")),
            _fetch_all_model("same", ("resp", "u2")),
        ),
        method="POST",
    )

    response = await apply_group_models(request)

    assert response.status_code == 400
    assert "more than once" in json.loads(response.body)["error"]
    assert _on_disk(request)["models"] == {}


@pytest.mark.asyncio
async def test_fetch_all_apply_reports_when_every_lane_already_exists(tmp_path: Path):
    raw = _group_document()
    raw["models"] = {"same": {"provider": "argo/chat", "upstream_model": "u"}}
    before_models = raw["models"]
    request = _request(
        tmp_path,
        raw,
        path_params={"group": "argo"},
        body=_fetch_all_body(_fetch_all_model("same", ("chat", "u"))),
        method="POST",
    )

    response = await apply_group_models(request)

    assert response.status_code == 409
    assert len(json.loads(response.body)["skipped"]) == 1
    assert _on_disk(request)["models"] == before_models


def test_fetch_all_apply_route_is_registered_for_the_group_account():
    class App:
        def __init__(self):
            self.routes = []

        def route(self, path, methods):
            def register(handler):
                self.routes.append((path, tuple(methods), handler))
                return handler

            return register

    app = App()
    register_config_routes(app)

    matches = [
        (path, methods)
        for path, methods, _handler in app.routes
        if path == "/admin/api/config/provider-groups/<group>/models/apply"
    ]
    assert matches == [
        ("/admin/api/config/provider-groups/<group>/models/apply", ("POST",))
    ]
