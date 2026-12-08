"""Reference-aware mutations of a raw gateway config document."""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_rosetta_gateway.config import (
    ConfigDocument,
    ConfigDocumentError,
    GatewayConfig,
)
from llm_rosetta_gateway.config.edit import ConfigDraft

PROVIDER = {
    "type": "chat_completions",
    "base_url": "https://api.example/v1",
    "api_key": "test-key",
}


def test_rename_rewrites_every_reference_shape_and_keeps_provider_order():
    data: dict[str, Any] = {
        "providers": {"old": dict(PROVIDER), "other": dict(PROVIDER)},
        "models": {
            "legacy-string": "old",
            "legacy-dict": {"provider": "old"},
            "lane-strings": {"providers": ["old", "other"]},
            "lane-objects": {
                "providers": [
                    {"name": "old", "upstream_model": "claude-3"},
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

    ConfigDocument(data).rename_provider("old", "new")

    assert list(data["providers"]) == ["new", "other"]
    assert data["models"]["legacy-string"] == "new"
    assert data["models"]["legacy-dict"]["provider"] == "new"
    assert data["models"]["lane-strings"]["providers"] == ["new", "other"]
    assert data["models"]["lane-objects"]["providers"][0] == {
        "name": "new",
        "upstream_model": "claude-3",
    }
    assert data["models"]["rules"]["routing"]["rules"] == [
        {"when": {}, "use": "new"},
        {"when": {}, "pause": "new"},
    ]
    assert "old" not in json.dumps(data)


def test_rename_refuses_a_missing_or_existing_provider():
    document = ConfigDocument(
        {"providers": {"old": dict(PROVIDER), "new": dict(PROVIDER)}, "models": {}}
    )

    with pytest.raises(ConfigDocumentError) as missing:
        document.rename_provider("absent", "another")
    assert missing.value.kind == "missing_provider"

    with pytest.raises(ConfigDocumentError) as existing:
        document.rename_provider("old", "new")
    assert existing.value.kind == "provider_exists"

    with pytest.raises(ConfigDocumentError) as empty:
        document.rename_provider("old", "")
    assert empty.value.kind == "invalid_provider_name"


def test_remove_lane_can_address_the_lane_without_an_upstream():
    data: dict[str, Any] = {
        "models": {
            "m": {
                "providers": [
                    {"name": "p", "upstream_model": "fast"},
                    {"name": "p"},
                ]
            }
        }
    }
    document = ConfigDocument(data)

    with pytest.raises(ConfigDocumentError) as ambiguous:
        document.remove_lane("m", "p")
    assert ambiguous.value.kind == "ambiguous_lane"

    assert document.remove_lane("m", "p", None, exact=True) is True
    assert data["models"]["m"]["provider"] == "p"
    assert data["models"]["m"]["upstream_model"] == "fast"


def test_remove_lane_refuses_the_last_lane():
    document = ConfigDocument({"models": {"m": {"provider": "p"}}})

    with pytest.raises(ConfigDocumentError) as last:
        document.remove_lane("m", "p")

    assert last.value.kind == "last_lane"


def test_remove_provider_lanes_trims_rules_and_deletes_an_empty_entry():
    data: dict[str, Any] = {
        "models": {
            "trimmed": {
                "providers": ["p", "q"],
                "routing": {
                    "rules": [
                        {"when": {}, "use": "p"},
                        {"when": {}, "pause": "q"},
                    ]
                },
            },
            "deleted": {"providers": ["p"]},
        }
    }
    document = ConfigDocument(data)

    assert document.remove_provider_lanes("trimmed", "p") == "trimmed"
    assert document.remove_provider_lanes("deleted", "p") == "deleted"

    assert data["models"]["trimmed"]["provider"] == "q"
    assert data["models"]["trimmed"]["routing"]["rules"] == [{"when": {}, "pause": "q"}]
    assert "deleted" not in data["models"]


def test_remove_provider_refuses_or_deletes_referencing_models():
    data: dict[str, Any] = {
        "providers": {"p": dict(PROVIDER)},
        "models": {"m": {"provider": "p"}},
    }
    document = ConfigDocument(data)

    with pytest.raises(ConfigDocumentError) as used:
        document.remove_provider("p")
    assert used.value.kind == "provider_in_use"

    assert document.remove_provider("p", remove_models=True) == ["m"]
    assert "p" not in data["providers"]
    assert "m" not in data["models"]


def test_gateway_config_accepts_a_document_after_a_rename():
    data: dict[str, Any] = {
        "providers": {"old": dict(PROVIDER), "other": dict(PROVIDER)},
        "models": {
            "m": {
                "providers": ["old", "other"],
                "routing": {"rules": [{"when": {}, "use": "old"}]},
            }
        },
    }

    ConfigDocument(data).rename_provider("old", "new")
    config = GatewayConfig(data)

    assert [lane.name for lane in config.models["m"].providers] == ["new", "other"]
    assert config.models["m"].routing.rules[0].use == "new"


def test_config_draft_rename_uses_the_document_layer(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "providers": {"old": dict(PROVIDER)},
                "models": {
                    "m": {
                        "providers": ["old"],
                        "routing": {"rules": [{"when": {}, "use": "old"}]},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    draft = ConfigDraft.load(str(path))

    draft.rename_provider("old", "new")

    assert draft.data["models"]["m"]["providers"] == ["new"]
    assert draft.data["models"]["m"]["routing"]["rules"][0]["use"] == "new"
