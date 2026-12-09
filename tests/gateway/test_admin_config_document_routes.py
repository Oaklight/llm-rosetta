"""Route-level model and bulk edits leave a document the gateway loads.

Each migrated route mutates the raw document through ``ConfigDocument``.  The
one law these tests pin is the report's: a document a route saved is a
document ``GatewayConfig`` accepts, and no provider reference the edit moved
survives under its old name.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.admin.routes.config.bulk import bulk_add_models
from llm_rosetta_gateway.admin.routes.config.model_providers import (
    remove_model_provider,
    reorder_model_providers,
)
from llm_rosetta_gateway.admin.routes.config.models import (
    bulk_update_models,
    put_model,
)
from llm_rosetta_gateway.admin.routes.config.providers import (
    delete_provider,
    put_provider,
)
from llm_rosetta_gateway.admin.routes.routing import put_model_routing
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import GatewayConfig, JsoncConfigIO
from llm_rosetta_gateway.config.edit import ConfigDraft

PROVIDER = {"type": "openai--chat_completions", "base_url": "https://p.test"}


def _request(
    tmp_path: Path,
    raw: dict[str, Any],
    *,
    path_params: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    query_params: dict[str, list[str]] | None = None,
    method: str = "PUT",
) -> SimpleNamespace:
    """A request against a temporary config file, with the admin context set."""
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
        query_params=query_params or {},
        json=lambda: dict(body or {}),
    )


def _on_disk(request: SimpleNamespace) -> dict[str, Any]:
    return json.loads(Path(request.app.config_path).read_text(encoding="utf-8"))


def _accepts(request: SimpleNamespace) -> GatewayConfig:
    """Build the saved document the way the next start does."""
    return GatewayConfig(_on_disk(request))


@pytest.mark.asyncio
async def test_put_model_rename_leaves_a_loadable_document(tmp_path: Path):
    raw = {
        "providers": {"p": dict(PROVIDER)},
        "models": {"old": {"provider": "p", "upstream_model": "u"}},
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "new"},
        body={"provider": "p", "rename_from": "old", "upstream_model": "u"},
    )

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    on_disk = _on_disk(request)
    assert "old" not in on_disk["models"]
    assert on_disk["models"]["new"] == {
        "provider": "p",
        "upstream_model": "u",
        "capabilities": ["text"],
    }
    config = _accepts(request)
    assert [lane.name for lane in config.models["new"].providers] == ["p"]


@pytest.mark.asyncio
async def test_put_model_merge_keeps_both_lanes_and_the_document_loads(
    tmp_path: Path,
):
    raw = {
        "providers": {"p": dict(PROVIDER), "q": dict(PROVIDER)},
        "models": {
            "target": {"provider": "p", "upstream_model": "t"},
            "source": {"provider": "q", "upstream_model": "s"},
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "target"},
        body={"provider": "q", "rename_from": "source", "merge": True},
    )

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    on_disk = _on_disk(request)
    assert "source" not in on_disk["models"]
    lanes = on_disk["models"]["target"]["providers"]
    assert [(lane["name"], lane.get("upstream_model")) for lane in lanes] == [
        ("p", "t"),
        ("q", "s"),
    ]
    config = _accepts(request)
    assert [lane.name for lane in config.models["target"].providers] == ["p", "q"]


@pytest.mark.asyncio
async def test_bulk_add_appends_a_lane_and_the_document_loads(tmp_path: Path):
    raw = {
        "providers": {"p": dict(PROVIDER), "q": dict(PROVIDER)},
        "models": {"m": {"provider": "p", "upstream_model": "u"}},
    }
    request = _request(
        tmp_path,
        raw,
        body={"provider": "q", "models_append": ["m"]},
        method="POST",
    )

    payload = json.loads((await bulk_add_models(request)).body)

    assert payload["ok"] is True
    assert payload["appended"] == ["m"]
    on_disk = _on_disk(request)
    lanes = on_disk["models"]["m"]["providers"]
    assert [(lane["name"], lane.get("upstream_model")) for lane in lanes] == [
        ("p", "u"),
        ("q", None),
    ]
    config = _accepts(request)
    assert [lane.name for lane in config.models["m"].providers] == ["p", "q"]


@pytest.mark.asyncio
async def test_bulk_add_creates_models_and_the_document_loads(tmp_path: Path):
    raw = {"providers": {"p": dict(PROVIDER)}, "models": {}}
    request = _request(
        tmp_path,
        raw,
        body={"provider": "p", "models": ["a", "b"]},
        method="POST",
    )

    payload = json.loads((await bulk_add_models(request)).body)

    assert payload["added"] == ["a", "b"]
    config = _accepts(request)
    assert set(config.models) == {"a", "b"}


@pytest.mark.asyncio
async def test_bulk_update_delete_leaves_a_loadable_document(tmp_path: Path):
    raw = {
        "providers": {"p": dict(PROVIDER)},
        "models": {"m": {"provider": "p"}},
    }
    request = _request(
        tmp_path,
        raw,
        body={"action": "delete", "models": ["m"]},
        method="POST",
    )

    payload = json.loads((await bulk_update_models(request)).body)

    assert payload["affected"] == ["m"]
    assert _on_disk(request)["models"] == {}
    _accepts(request)


@pytest.mark.asyncio
async def test_remove_lane_route_collapses_and_the_document_loads(tmp_path: Path):
    raw = {
        "providers": {"p": dict(PROVIDER)},
        "models": {
            "m": {
                "providers": [
                    {"name": "p", "upstream_model": "fast"},
                    {"name": "p", "upstream_model": "eco"},
                ]
            }
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "m"},
        body={"provider": "p", "upstream_model": "eco"},
        method="POST",
    )

    payload = json.loads((await remove_model_provider(request)).body)

    assert payload["ok"] is True
    on_disk = _on_disk(request)
    assert on_disk["models"]["m"] == {"provider": "p", "upstream_model": "fast"}
    config = _accepts(request)
    assert [lane.name for lane in config.models["m"].providers] == ["p"]


@pytest.mark.asyncio
async def test_reorder_route_writes_order_and_the_document_loads(tmp_path: Path):
    raw = {
        "providers": {"a": dict(PROVIDER), "b": dict(PROVIDER)},
        "models": {"m": {"providers": ["a", "b"]}},
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "m"},
        body={"providers": ["b", "a"]},
        method="POST",
    )

    payload = json.loads((await reorder_model_providers(request)).body)

    assert payload["ok"] is True
    assert _on_disk(request)["models"]["m"]["providers"] == ["b", "a"]
    config = _accepts(request)
    assert [lane.name for lane in config.models["m"].providers] == ["b", "a"]


@pytest.mark.asyncio
async def test_routing_rule_write_leaves_a_loadable_document(tmp_path: Path):
    raw = {
        "providers": {"a": dict(PROVIDER), "b": dict(PROVIDER)},
        "models": {"m": {"providers": ["a", "b"]}},
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"model": "m"},
        body={
            "routing": {
                "strategy": "ordered",
                "rules": [{"when": {"images": True}, "use": "b"}],
            }
        },
    )

    payload = json.loads((await put_model_routing(request)).body)

    assert payload["ok"] is True
    config = _accepts(request)
    assert config.models["m"].routing.rules[0].use == "b"


SHADOWING_PROVIDER = {**PROVIDER, "embeddings": {"format": "openai"}}


@pytest.mark.asyncio
async def test_provider_rename_updates_a_shadowed_legacy_section_and_loads(
    tmp_path: Path,
):
    raw = {
        "providers": {"old": dict(SHADOWING_PROVIDER)},
        "models": {"m": {"provider": "old"}},
        "embeddings_providers": {
            "old": {"format": "openai", "base_url": "https://e.test"}
        },
        "embeddings_models": {"embed": "old"},
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "new"},
        body={
            "rename_from": "old",
            "type": "openai--chat_completions",
            "base_url": "https://p.test",
            "api_key": "test-key",
            "embeddings": {"format": "openai"},
        },
    )

    response = await put_provider(request)

    assert response.status_code == 200
    on_disk = _on_disk(request)
    assert "old" not in json.dumps(on_disk)
    assert on_disk["embeddings_models"]["embed"] == "new"
    config = _accepts(request)
    assert "new" in config.providers


@pytest.mark.asyncio
async def test_provider_rename_leaves_a_legacy_entry_it_does_not_shadow(
    tmp_path: Path,
):
    """The chat entry and a same-named embeddings entry are two accounts."""
    raw = {
        "providers": {"old": dict(PROVIDER)},
        "models": {"m": {"provider": "old"}},
        "embeddings_providers": {
            "old": {"format": "openai", "base_url": "https://e.test"}
        },
        "embeddings_models": {"embed": "old"},
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "new"},
        body={
            "rename_from": "old",
            "type": "openai--chat_completions",
            "base_url": "https://p.test",
            "api_key": "test-key",
        },
    )

    response = await put_provider(request)

    assert response.status_code == 200
    on_disk = _on_disk(request)
    assert on_disk["embeddings_providers"]["old"]["base_url"] == "https://e.test"
    assert "new" not in on_disk["embeddings_providers"]
    assert on_disk["embeddings_models"]["embed"] == "old"
    assert _accepts(request).embeddings_models["embed"] == "old"


@pytest.mark.asyncio
async def test_provider_rename_onto_a_shadowed_legacy_name_is_a_409(
    tmp_path: Path,
):
    raw = {
        "providers": {"old": dict(SHADOWING_PROVIDER)},
        "models": {"m": {"provider": "old"}},
        "embeddings_providers": {
            "new": {"format": "openai", "base_url": "https://other.test"}
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "new"},
        body={
            "rename_from": "old",
            "type": "openai--chat_completions",
            "base_url": "https://p.test",
            "api_key": "test-key",
            "embeddings": {"format": "openai"},
        },
    )

    response = await put_provider(request)

    assert response.status_code == 409
    on_disk = _on_disk(request)
    assert "old" in on_disk["providers"]
    assert "new" not in on_disk["providers"]
    assert on_disk["models"]["m"]["provider"] == "old"


@pytest.mark.asyncio
async def test_provider_delete_leaves_a_legacy_entry_it_does_not_shadow(
    tmp_path: Path,
):
    """Deleting the chat entry neither refuses nor removes the embeddings lane."""
    raw = {
        "providers": {"p": dict(PROVIDER)},
        "models": {},
        "embeddings_providers": {
            "p": {"format": "openai", "base_url": "https://e.test"}
        },
        "embeddings_models": {"embed": "p"},
    }
    request = _request(tmp_path, raw, path_params={"name": "p"}, method="DELETE")

    response = await delete_provider(request)

    assert response.status_code == 200
    on_disk = _on_disk(request)
    assert "p" not in on_disk["providers"]
    assert on_disk["embeddings_providers"]["p"]["base_url"] == "https://e.test"
    assert on_disk["embeddings_models"]["embed"] == "p"
    assert _accepts(request).embeddings_models["embed"] == "p"


def _normalized(document: dict[str, Any]) -> str:
    """One document as JSON with a stable key order, for content comparison.

    Field order inside a provider entry is not compared: the admin save
    rebuilds the entry from the form, while ``ConfigDraft`` renames the key in
    place.  The order the rename does promise — the provider definitions
    themselves — is asserted separately where it matters.
    """
    return json.dumps(document, sort_keys=True)


def _draft(tmp_path: Path, raw: dict[str, Any]) -> ConfigDraft:
    """A draft loaded the way the CLI loads one, from the same raw document."""
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return ConfigDraft.load(str(path))


PARITY_PROVIDER = {
    "type": "chat_completions",
    "base_url": "https://api.example/v1",
    "api_key": "test-key",
}


@pytest.mark.asyncio
async def test_admin_and_draft_rename_produce_the_same_document(tmp_path: Path):
    raw = {
        "server": {},
        "providers": {"old": dict(PARITY_PROVIDER), "other": dict(PARITY_PROVIDER)},
        "models": {
            "bare": "old",
            "single": {"provider": "old"},
            "lanes": {"providers": ["old", "other"]},
            "objects": {
                "providers": [
                    {"name": "old", "upstream_model": "a"},
                    {"name": "other"},
                ]
            },
            "rules": {
                "providers": ["old", "other"],
                "routing": {
                    "rules": [
                        {"when": {}, "use": "old"},
                        {"when": {}, "pause": "old"},
                    ]
                },
            },
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "new"},
        body={
            "rename_from": "old",
            "type": "chat_completions",
            "base_url": "https://api.example/v1",
            "api_key": "test-key",
        },
    )

    response = await put_provider(request)

    assert response.status_code == 200
    draft = _draft(tmp_path, copy.deepcopy(raw))
    draft.rename_provider("old", "new")
    assert _normalized(_on_disk(request)) == _normalized(draft.data)
    # The entry keeps its position on both paths; a content-only comparison
    # would not catch a reorder.
    assert list(_on_disk(request)["providers"]) == ["new", "other"]
    assert list(draft.data["providers"]) == ["new", "other"]


@pytest.mark.asyncio
async def test_admin_and_draft_delete_with_lanes_produce_the_same_document(
    tmp_path: Path,
):
    raw = {
        "server": {},
        "providers": {"p": dict(PARITY_PROVIDER), "q": dict(PARITY_PROVIDER)},
        "models": {
            "only_p": {"provider": "p"},
            "shared": {"providers": ["p", "q"]},
            "other": {"provider": "q"},
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "p"},
        query_params={"cascade": ["trim"]},
        method="DELETE",
    )

    response = await delete_provider(request)

    assert response.status_code == 200
    draft = _draft(tmp_path, copy.deepcopy(raw))
    draft.remove_provider("p", cascade="trim")
    assert _normalized(_on_disk(request)) == _normalized(draft.data)


@pytest.mark.asyncio
async def test_admin_and_draft_lane_removal_produce_the_same_document(tmp_path: Path):
    raw = {
        "server": {},
        "providers": {"p": dict(PARITY_PROVIDER), "q": dict(PARITY_PROVIDER)},
        "models": {
            "m": {
                "providers": [
                    {"name": "p", "upstream_model": "fast"},
                    {"name": "p", "upstream_model": "eco"},
                    {"name": "q"},
                ],
                "routing": {"rules": [{"when": {}, "use": "p"}]},
            }
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "m"},
        body={"provider": "p", "upstream_model": "eco"},
        method="POST",
    )

    response = await remove_model_provider(request)

    assert response.status_code == 200
    draft = _draft(tmp_path, copy.deepcopy(raw))
    draft.remove_lane("m", "p", "eco")
    assert _normalized(_on_disk(request)) == _normalized(draft.data)


GROUP_PROVIDER = {
    "provider_groups": {
        "argo": {
            "api_key": "sk-group",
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
    }
}


@pytest.mark.asyncio
async def test_put_model_may_name_a_group_channel(tmp_path: Path):
    raw = {**copy.deepcopy(GROUP_PROVIDER), "models": {}}
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "m"},
        body={"provider": "argo/chat"},
    )

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    assert _on_disk(request)["models"]["m"]["provider"] == "argo/chat"
    assert "argo/chat" in _accepts(request).providers


@pytest.mark.asyncio
async def test_bulk_add_may_name_a_group_channel(tmp_path: Path):
    raw = {**copy.deepcopy(GROUP_PROVIDER), "models": {}}
    request = _request(
        tmp_path,
        raw,
        body={"provider": "argo/chat", "models": ["a", "b"]},
        method="POST",
    )

    payload = json.loads((await bulk_add_models(request)).body)

    assert payload["added"] == ["a", "b"]
    on_disk = _on_disk(request)
    assert on_disk["models"]["a"]["provider"] == "argo/chat"
    assert set(_accepts(request).models) == {"a", "b"}


@pytest.mark.asyncio
async def test_put_model_refuses_an_unknown_group_channel(tmp_path: Path):
    raw = {**copy.deepcopy(GROUP_PROVIDER), "models": {}}
    request = _request(
        tmp_path,
        raw,
        path_params={"name": "m"},
        body={"provider": "argo/nope"},
    )

    response = await put_model(request)

    assert response.status_code == 400
    assert _on_disk(request)["models"] == {}
