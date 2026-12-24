"""Vendor group presets: one registration from a vendor's declared channels.

The preset is declared by the shim tree (a vendor manifest's ``provider_group``
block).  Registration collects the auth once, writes the group (or one flat
provider), discovers each channel's models and binds every discovered model to
exactly one channel: an exact measured route first, then the single reporter,
then the default channel.  An existing model entry is never rewritten.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta.contracts.shim import GroupChannelPreset, ProviderGroupPreset
from llm_rosetta_gateway.admin.routes.config import provider_groups as routes
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import GatewayConfig, JsoncConfigIO
from llm_rosetta_gateway.config.vendor_groups import (
    bind_discovered_models,
    group_entry_from_preset,
    plan_registration,
    single_entry_from_preset,
)

PRESET = ProviderGroupPreset(
    vendor="acme",
    label="Acme",
    channels=(
        GroupChannelPreset(id="chat", shim="openai--chat_completions"),
        GroupChannelPreset(id="messages", shim="anthropic--messages"),
        GroupChannelPreset(id="resp", shim="openai--open_responses"),
    ),
    default_channel="chat",
    typed_faces=(("embeddings", "openai--embedding"),),
    model_routes=(("aws-bedrock-claude-1", "messages"),),
)


def _vendor_tree(tmp_path: Path) -> Path:
    root = tmp_path / "shims"
    vendor = root / "acme"
    leaves = {
        "llm/chat_completions": "name: acme--chat\nmodel_type: llm\nformat: chat_completions\n",
        "llm/messages": "name: acme--messages\nmodel_type: llm\nformat: messages\n",
        "llm/open_responses": "name: acme--resp\nmodel_type: llm\nformat: open_responses\n",
        "embeddings": "name: acme--embed\nmodel_type: embeddings\nformat: openai\n",
    }
    for rel, body in leaves.items():
        leaf = vendor / rel
        leaf.mkdir(parents=True, exist_ok=True)
        (leaf / "provider.yaml").write_text(body)
    (vendor / "provider.yaml").write_text(
        "connection:\n  api_key_env: ACME_KEY\n"
        "fields:\n  - key: email\n    label: Account email\n"
    )
    (vendor / "provider_group.yaml").write_text(
        textwrap.dedent(
            """\
            label: Acme
            default_channel: chat
            channels:
              chat: openai--chat_completions
              messages: anthropic--messages
              resp: openai--open_responses
            typed_faces:
              embeddings: openai--embedding
            model_routes:
              aws-bedrock-claude-1: messages
            """
        )
    )
    return root


def _request(
    tmp_path: Path,
    raw: dict[str, Any],
    *,
    path_params: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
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
        method="POST",
        headers={},
        query_params={},
        json=lambda: dict(body or {}),
    )


def _on_disk(request: SimpleNamespace) -> dict[str, Any]:
    return json.loads(Path(request.app.config_path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- pure rules


def test_group_entry_collects_the_credential_once():
    entry = group_entry_from_preset(
        PRESET, api_key="secret", auth_fields={"email": "a@b"}
    )
    assert entry["api_key"] == "secret"
    assert entry["auth_fields"] == {"email": "a@b"}
    assert entry["embeddings_shim"] == "openai--embedding"
    for channel in entry["channels"].values():
        assert "api_key" not in channel
        assert "auth_fields" not in channel
    assert entry["channels"]["messages"] == {"shim": "anthropic--messages"}


def test_a_channel_cannot_override_the_group_credential():
    with pytest.raises(ValueError, match="cannot override the group credential"):
        group_entry_from_preset(PRESET, channel_overrides={"chat": {"api_key": "x"}})


def test_a_channel_may_override_its_endpoint():
    entry = group_entry_from_preset(
        PRESET, channel_overrides={"chat": {"base_url": "https://tenant"}}
    )
    assert entry["channels"]["chat"]["base_url"] == "https://tenant"


def test_single_entry_uses_the_chosen_or_default_channel():
    default = single_entry_from_preset(PRESET, api_key="k")
    assert default == {"shim": "openai--chat_completions", "api_key": "k"}
    chosen = single_entry_from_preset(PRESET, channel="messages", api_key="k")
    assert chosen["shim"] == "anthropic--messages"
    with pytest.raises(ValueError, match="not declared"):
        single_entry_from_preset(PRESET, channel="nope")


def test_binding_prefers_the_exact_route_then_the_single_reporter():
    discovered = {
        "chat": {"models": ["gpt-1", "both"], "upstream_map": {"gpt-1": "g1"}},
        "messages": {
            "models": ["aws-bedrock-claude-1", "both"],
            "upstream_map": {"aws-bedrock-claude-1": "c1"},
        },
    }
    bound, unbound = bind_discovered_models(PRESET, discovered)
    assert bound["aws-bedrock-claude-1"] == ("acme/messages", "c1")
    assert bound["gpt-1"] == ("acme/chat", "g1")
    assert bound["both"] == ("acme/chat", None)  # default channel reporter
    assert unbound == ()


def test_binding_leaves_a_multi_reporter_unbound_without_a_route_or_default():
    discovered = {
        "messages": {"models": ["m"]},
        "resp": {"models": ["m"]},
    }
    bound, unbound = bind_discovered_models(PRESET, discovered)
    assert bound == {}
    assert unbound == ("m",)


def test_binding_preserves_an_existing_model():
    discovered = {"chat": {"models": ["gpt-1"]}}
    bound, unbound = bind_discovered_models(PRESET, discovered, existing={"gpt-1"})
    assert bound == {} and unbound == ()


def test_plan_registration_binds_into_the_group_runtime_ids():
    plan = plan_registration(
        PRESET,
        discovered={"chat": {"models": ["gpt-1"]}},
        api_key="k",
    )
    assert plan.group_id == "acme"
    assert plan.models == {"gpt-1": ("acme/chat", None)}


# ---------------------------------------------------------------- routes


@pytest.mark.asyncio
async def test_preset_listing_reads_the_installed_tree(tmp_path, monkeypatch):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])
    request = _request(tmp_path, {})

    payload = json.loads((await routes.list_vendor_group_presets(request)).body)

    assert payload["errors"] == []
    assert [p["vendor"] for p in payload["presets"]] == ["acme"]
    row = payload["presets"][0]
    assert row["default_channel"] == "chat"
    assert row["available"] is True
    assert [c["id"] for c in row["channels"]] == ["chat", "messages", "resp"]
    assert row["typed_faces"][0]["shim"] == "openai--embedding"
    assert row["auth_fields"][0]["key"] == "email"
    assert row["registered"] is False


@pytest.mark.asyncio
async def test_register_group_collects_auth_once_and_binds_models(
    tmp_path, monkeypatch
):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])

    async def fake_discover(request, provider, model_type=None):
        assert provider.startswith("acme/")
        if provider == "acme/messages":
            return {
                "models": ["aws-bedrock-claude-1"],
                "upstream_map": {"aws-bedrock-claude-1": "claude-internal"},
            }, 200
        if provider == "acme/chat":
            return {"models": ["gpt-1"]}, 200
        return {"error": "upstream unavailable"}, 200

    monkeypatch.setattr(routes, "discover_upstream_models", fake_discover)
    raw = {"models": {"gpt-1": {"providers": [{"name": "other"}]}}}
    request = _request(
        tmp_path,
        raw,
        path_params={"vendor": "acme"},
        body={
            "mode": "group",
            "api_key": "acme-secret",
            "auth_fields": {"email": "op@example.gov"},
        },
    )

    payload = json.loads((await routes.register_vendor_group(request)).body)

    assert payload["ok"] is True
    assert payload["mode"] == "group"
    assert payload["group"] == "acme"
    assert payload["created_models"] == ["aws-bedrock-claude-1"]
    assert payload["discovery_errors"] == {"resp": "upstream unavailable"}
    on_disk = _on_disk(request)
    group = on_disk["provider_groups"]["acme"]
    assert group["api_key"] == "acme-secret"
    assert group["auth_fields"] == {"email": "op@example.gov"}
    assert set(group["channels"]) == {"chat", "messages", "resp"}
    assert group["embeddings_shim"] == "openai--embedding"
    # The existing model entry keeps its lane untouched.
    assert on_disk["models"]["gpt-1"] == {"providers": [{"name": "other"}]}
    assert on_disk["models"]["aws-bedrock-claude-1"] == {
        "provider": "acme/messages",
        "upstream_model": "claude-internal",
    }


@pytest.mark.asyncio
async def test_register_group_refuses_an_existing_group_without_replace(
    tmp_path, monkeypatch
):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])
    raw = {
        "config_version": 6,
        "provider_groups": {
            "acme": {
                "label": "Old",
                "channels": {"c": {"shim": "openai--chat_completions"}},
            }
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"vendor": "acme"},
        body={"mode": "group", "discover": False},
    )
    response = await routes.register_vendor_group(request)
    assert response.status_code == 409
    assert _on_disk(request) == raw


@pytest.mark.asyncio
async def test_register_single_writes_one_flat_provider(tmp_path, monkeypatch):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])

    async def fake_discover(request, provider, model_type=None):
        return {"models": ["m1"], "upstream_map": {"m1": "u1"}}, 200

    monkeypatch.setattr(routes, "discover_upstream_models", fake_discover)
    request = _request(
        tmp_path,
        {},
        path_params={"vendor": "acme"},
        body={
            "mode": "single",
            "channel": "messages",
            "name": "acme-messages",
            "api_key": "k",
        },
    )

    payload = json.loads((await routes.register_vendor_group(request)).body)

    assert payload["mode"] == "single"
    assert payload["provider"] == "acme-messages"
    on_disk = _on_disk(request)
    assert "provider_groups" not in on_disk
    assert on_disk["providers"]["acme-messages"]["shim"] == "anthropic--messages"
    assert on_disk["models"]["m1"] == {
        "provider": "acme-messages",
        "upstream_model": "u1",
    }


def test_the_registered_group_loads_as_a_gateway_config(tmp_path, monkeypatch):
    """The registration document is one GatewayConfig accepts."""
    deep = tmp_path / "doc.json"
    deep.write_text(
        json.dumps(
            {
                "provider_groups": {
                    "acme": {
                        "label": "Acme",
                        "api_key": "k",
                        "auth_fields": {"email": "a@b"},
                        "channels": {
                            "chat": {"shim": "openai--chat_completions"},
                            "messages": {"shim": "anthropic--messages"},
                        },
                        "embeddings_shim": "openai--embedding",
                    }
                },
                "models": {"m": "acme/messages"},
            }
        )
    )
    config = GatewayConfig(json.loads(deep.read_text()))
    assert "acme/messages" in config.providers
    assert "acme/messages" in config.providers


def test_binding_never_targets_an_excluded_channel():
    """A route to a channel the registration did not write is ineligible."""
    preset = ProviderGroupPreset(
        vendor="acme",
        label="Acme",
        channels=(
            GroupChannelPreset(id="chat", shim="openai--chat_completions"),
            GroupChannelPreset(id="messages", shim="anthropic--messages"),
            GroupChannelPreset(id="resp", shim="openai--open_responses"),
        ),
        default_channel="messages",
        model_routes=(("m", "messages"),),
    )
    discovered = {"chat": {"models": ["m"]}, "resp": {"models": ["m"]}}
    bound, unbound = bind_discovered_models(
        preset, discovered, enabled_channels={"chat", "resp"}
    )
    # The route and the default both name `messages`, which is not enabled:
    # the model is reported by two channels and must not be guessed.
    assert bound == {}
    assert unbound == ("m",)


@pytest.mark.asyncio
async def test_malformed_overrides_and_undeclared_auth_fields_are_400(
    tmp_path, monkeypatch
):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])

    async def fake_discover(request, provider, model_type=None):
        return {"models": []}, 200

    monkeypatch.setattr(routes, "discover_upstream_models", fake_discover)

    bad_overrides = _request(
        tmp_path,
        {},
        path_params={"vendor": "acme"},
        body={"mode": "group", "channel_overrides": {"chat": "nope"}},
    )
    assert (await routes.register_vendor_group(bad_overrides)).status_code == 400

    bad_auth = _request(
        tmp_path,
        {},
        path_params={"vendor": "acme"},
        body={"mode": "group", "auth_fields": {"nope": "x"}},
    )
    assert (await routes.register_vendor_group(bad_auth)).status_code == 400


@pytest.mark.asyncio
async def test_replace_keeps_the_stored_credential(tmp_path, monkeypatch):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])

    async def fake_discover(request, provider, model_type=None):
        return {"models": []}, 200

    monkeypatch.setattr(routes, "discover_upstream_models", fake_discover)
    raw = {
        "config_version": 6,
        "provider_groups": {
            "acme": {
                "label": "Old",
                "api_key": "stored-secret",
                "channels": {"chat": {"shim": "openai--chat_completions"}},
            }
        },
    }
    request = _request(
        tmp_path,
        raw,
        path_params={"vendor": "acme"},
        body={"mode": "group", "replace": True, "discover": False},
    )

    payload = json.loads((await routes.register_vendor_group(request)).body)

    assert payload["ok"] is True
    group = _on_disk(request)["provider_groups"]["acme"]
    assert group["api_key"] == "stored-secret"
    assert set(group["channels"]) == {"chat", "messages", "resp"}


@pytest.mark.asyncio
async def test_a_model_write_failure_rolls_the_new_group_back(tmp_path, monkeypatch):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])

    async def fake_discover(request, provider, model_type=None):
        return {"models": ["m1"]}, 200

    monkeypatch.setattr(routes, "discover_upstream_models", fake_discover)

    async def refuse(request, bound):
        return [], routes.JSONResponse({"error": "refused"}, status_code=400)

    monkeypatch.setattr(routes, "_write_bound_models", refuse)
    request = _request(
        tmp_path,
        {},
        path_params={"vendor": "acme"},
        body={"mode": "group", "api_key": "k"},
    )

    payload = json.loads((await routes.register_vendor_group(request)).body)

    assert payload["rolled_back"] is True
    assert payload["saved"] is False
    assert payload["created_models"] == []
    assert _on_disk(request)["provider_groups"] == {}


@pytest.mark.asyncio
async def test_a_single_model_write_failure_does_not_claim_success(
    tmp_path, monkeypatch
):
    root = _vendor_tree(tmp_path)
    monkeypatch.setattr(routes, "_shim_roots", lambda request: [("builtin", "", root)])

    async def fake_discover(request, provider, model_type=None):
        return {"models": ["m1"]}, 200

    monkeypatch.setattr(routes, "discover_upstream_models", fake_discover)

    async def refuse(request, bound):
        return [], routes.JSONResponse({"error": "refused"}, status_code=500)

    monkeypatch.setattr(routes, "_write_bound_models", refuse)
    request = _request(
        tmp_path,
        {},
        path_params={"vendor": "acme"},
        body={"mode": "single", "name": "acme-one", "api_key": "k"},
    )

    response = await routes.register_vendor_group(request)
    payload = json.loads(response.body)

    assert response.status_code == 500
    assert payload["saved"] is True
    assert payload["created_models"] == []
    assert "refused" in payload["error"]
