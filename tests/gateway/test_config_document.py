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
from llm_rosetta_gateway.config.references import (
    document_references,
    lanes_named,
    model_provider_names,
    routing_references,
)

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


def test_remove_provider_cascade_trims_lanes_and_keeps_shared_models():
    data: dict[str, Any] = {
        "providers": {"p": dict(PROVIDER), "q": dict(PROVIDER)},
        "models": {
            "shared": {"providers": ["p", "q"]},
            "only_p": {"provider": "p"},
        },
    }
    document = ConfigDocument(data)

    with pytest.raises(ConfigDocumentError) as used:
        document.remove_provider("p")
    assert used.value.kind == "provider_in_use"

    result = document.remove_provider("p", cascade="trim")

    assert result.deleted_models == ("only_p",)
    assert result.trimmed_models == ("shared",)
    assert "p" not in data["providers"]
    assert data["models"]["shared"] == {"provider": "q"}
    assert "only_p" not in data["models"]


def test_remove_provider_delete_cascade_removes_whole_models():
    data: dict[str, Any] = {
        "providers": {"p": dict(PROVIDER), "q": dict(PROVIDER)},
        "models": {
            "shared": {"providers": ["p", "q"]},
            "only_p": {"provider": "p"},
            "other": {"provider": "q"},
        },
    }
    document = ConfigDocument(data)

    result = document.remove_provider("p", cascade="delete")

    assert result.deleted_models == ("shared", "only_p")
    assert result.trimmed_models == ()
    assert "p" not in data["providers"]
    assert "shared" not in data["models"]
    assert "only_p" not in data["models"]
    assert data["models"]["other"] == {"provider": "q"}


def test_remove_provider_rejects_an_unknown_cascade():
    document = ConfigDocument({"providers": {"p": dict(PROVIDER)}, "models": {}})

    with pytest.raises(ConfigDocumentError) as bad:
        document.remove_provider("p", cascade="sometimes")

    assert bad.value.kind == "invalid_cascade"
    assert "p" in document.data["providers"]


def test_collapse_keeps_the_models_declared_token_limits():
    data: dict[str, Any] = {
        "providers": {"a": dict(PROVIDER), "b": dict(PROVIDER)},
        "models": {
            "m": {
                "providers": ["a", "b"],
                "context_window": 200000,
                "max_output_tokens": 8192,
            }
        },
    }
    document = ConfigDocument(data)

    assert document.remove_lane("m", "a") is True

    assert data["models"]["m"] == {
        "provider": "b",
        "context_window": 200000,
        "max_output_tokens": 8192,
    }
    config = GatewayConfig(data)
    assert config.model_context_windows["m"] == 200000
    assert config.model_max_output_tokens["m"] == 8192


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("context_window", 1000),
        ("contextWindow", 1000),
        ("max_output_tokens", 100),
        ("maxOutputTokens", 100),
        ("max_tokens", 100),
        ("maxTokens", 100),
    ],
)
def test_collapse_keeps_every_limit_spelling(key, value):
    data: dict[str, Any] = {"models": {"m": {"providers": ["a", "b"], key: value}}}

    ConfigDocument(data).remove_lane("m", "a")

    assert data["models"]["m"][key] == value


def test_provider_key_precedence_is_shared_by_both_reference_helpers():
    entry = {"provider": "single", "providers": ["listed"]}

    assert model_provider_names(entry) == ["single"]
    assert lanes_named(entry, "single") == [("single", None)]
    assert lanes_named(entry, "listed") == []

    malformed = {"provider": None, "providers": ["listed"]}

    assert model_provider_names(malformed) == ["listed"]
    assert lanes_named(malformed, "listed") == [("listed", None)]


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


def test_rename_cascades_into_a_shadowed_legacy_entry():
    """A legacy entry the unified one outranks for its type follows the rename."""
    data: dict[str, Any] = {
        "providers": {"old": {**PROVIDER, "embeddings_format": "openai"}},
        "models": {"m": {"provider": "old"}},
        "embeddings_providers": {
            "old": {"format": "openai", "base_url": "https://e.test"}
        },
        "embeddings_models": {"embed": "old"},
    }

    ConfigDocument(data).rename_provider("old", "new")

    assert "old" not in json.dumps(data)
    assert "new" in data["embeddings_providers"]
    assert data["embeddings_models"]["embed"] == "new"
    # A document the gateway accepts after the cascade.
    GatewayConfig(data)


def test_remove_provider_cascades_into_a_shadowed_legacy_entry():
    data: dict[str, Any] = {
        "providers": {
            "p": {**PROVIDER, "embeddings_format": "openai"},
            "q": dict(PROVIDER),
        },
        "models": {
            "trimmed": {"providers": ["p", "q"]},
            "only_p": {"provider": "p"},
        },
        "embeddings_providers": {
            "p": {"format": "openai", "base_url": "https://e.test"}
        },
        "embeddings_models": {"embed": "p"},
    }

    removal = ConfigDocument(data).remove_provider("p", cascade="trim")

    assert set(removal.deleted_models) == {"only_p", "embed"}
    assert removal.trimmed_models == ("trimmed",)
    assert "p" not in data["providers"]
    assert "p" not in data["embeddings_providers"]
    assert "embed" not in data["embeddings_models"]
    GatewayConfig(data)


def test_rename_leaves_a_legacy_entry_the_unified_entry_does_not_shadow():
    """A chat-only provider and a same-named embeddings account are distinct.

    The loader only lets the unified entry win a type it declares, so renaming
    the chat provider must not move the live embeddings account.
    """
    data: dict[str, Any] = {
        "providers": {"old": dict(PROVIDER)},
        "models": {"m": {"provider": "old"}},
        "embeddings_providers": {
            "old": {"format": "openai", "base_url": "https://e.test"}
        },
        "embeddings_models": {"embed": "old"},
    }

    ConfigDocument(data).rename_provider("old", "new")

    assert data["models"]["m"]["provider"] == "new"
    assert "old" in data["embeddings_providers"]
    assert "new" not in data["embeddings_providers"]
    assert data["embeddings_models"]["embed"] == "old"
    assert GatewayConfig(data).embeddings_models["embed"] == "old"


def test_remove_provider_leaves_a_legacy_entry_it_does_not_shadow():
    """Deleting the chat provider must not refuse or delete a live embeddings lane."""
    data: dict[str, Any] = {
        "providers": {"p": dict(PROVIDER)},
        "models": {},
        "embeddings_providers": {
            "p": {"format": "openai", "base_url": "https://e.test"}
        },
        "embeddings_models": {"embed": "p"},
    }
    document = ConfigDocument(data)

    removal = document.remove_provider("p")  # default cascade="refuse"

    assert removal.deleted_models == ()
    assert "p" not in data["providers"]
    assert "p" in data["embeddings_providers"]
    assert data["embeddings_models"]["embed"] == "p"
    assert GatewayConfig(data).embeddings_models["embed"] == "p"


def test_rename_refuses_to_shadow_a_legacy_name_and_changes_nothing():
    """A rename onto a live legacy account of a shadowed type is a conflict."""
    data: dict[str, Any] = {
        "providers": {"old": {**PROVIDER, "embeddings_format": "openai"}},
        "models": {"m": {"provider": "old"}},
        "embeddings_providers": {
            "new": {"format": "openai", "base_url": "https://other.test"}
        },
    }

    with pytest.raises(ConfigDocumentError) as caught:
        ConfigDocument(data).rename_provider("old", "new")

    assert caught.value.kind == "legacy_conflict"
    assert "old" in data["providers"]
    assert "new" not in data["providers"]
    assert data["models"]["m"]["provider"] == "old"


def test_add_lane_converts_a_single_provider_entry_and_keeps_its_upstream():
    data: dict[str, Any] = {
        "providers": {"a": dict(PROVIDER), "b": dict(PROVIDER)},
        "models": {
            "m": {
                "provider": "a",
                "upstream_model": "a-model",
                "capabilities": ["text", "vision"],
            }
        },
    }

    assert ConfigDocument(data).add_lane("m", "b", upstream="b-model") == "merged"

    entry = data["models"]["m"]
    assert entry["providers"] == [
        {"name": "a", "weight": 1, "upstream_model": "a-model"},
        {"name": "b", "upstream_model": "b-model"},
    ]
    assert entry["capabilities"] == ["text", "vision"]
    GatewayConfig(data)


def test_set_model_routing_promotes_a_bare_provider_name():
    data: dict[str, Any] = {
        "providers": {"p": dict(PROVIDER)},
        "models": {"m": "p"},
    }

    ConfigDocument(data).set_model_routing("m", {"strategy": "ordered"})

    assert data["models"]["m"] == {
        "provider": "p",
        "routing": {"strategy": "ordered"},
    }
    config = GatewayConfig(data)
    assert config.models["m"].routing.strategy == "ordered"


def test_routing_references_keeps_rule_order_and_skips_malformed_rules():
    entry = {
        "routing": {
            "rules": [
                {"when": {}, "use": "a"},
                "not-a-rule",
                {"when": {}, "pause": "b"},
                {"when": {}, "use": 3},
            ]
        }
    }

    assert routing_references(entry) == [
        {"action": "use", "provider": "a"},
        {"action": "pause", "provider": "b"},
    ]
    assert routing_references({"routing": {"rules": "nope"}}) == []


def test_document_references_keeps_lane_identities_and_routing_targets():
    data: dict[str, Any] = {
        "providers": {"a": dict(PROVIDER), "b": dict(PROVIDER)},
        "models": {
            "m": {
                "providers": [
                    {"name": "a", "upstream_model": "fast"},
                    {"name": "a", "upstream_model": "slow"},
                    {"name": "b"},
                ],
                "routing": {
                    "rules": [
                        {"when": {"images": True}, "pause": "b"},
                        {"when": {}, "use": "a"},
                    ]
                },
            },
            "bare": "a",
        },
        "embeddings_models": {"embed": "b"},
    }

    refs = document_references(data)

    assert refs["model_to_providers"] == {
        "embed": ["b"],
        "m": ["a", "a", "b"],
        "bare": ["a"],
    }
    assert refs["provider_to_models"] == {
        "a": ["m", "m", "bare"],
        "b": ["embed", "m"],
    }
    assert refs["model_lanes"] == {
        "embed": [{"provider": "b", "upstream_model": None}],
        "m": [
            {"provider": "a", "upstream_model": "fast"},
            {"provider": "a", "upstream_model": "slow"},
            {"provider": "b", "upstream_model": None},
        ],
        "bare": [{"provider": "a", "upstream_model": None}],
    }
    assert refs["routing_rules"]["m"] == [
        {"action": "pause", "provider": "b"},
        {"action": "use", "provider": "a"},
    ]
    assert refs["routing_rules"]["bare"] == []


def test_document_references_filters_models_and_providers_but_not_their_detail():
    data: dict[str, Any] = {
        "providers": {"owned-a": dict(PROVIDER), "other": dict(PROVIDER)},
        "models": {
            "mixed": {
                "providers": [
                    {"name": "owned-a", "upstream_model": "up"},
                    "other",
                ],
                "routing": {"rules": [{"when": {}, "pause": "other"}]},
            },
            "other-only": "other",
        },
    }

    refs = document_references(data, prefix="owned")

    assert refs["model_to_providers"] == {"mixed": ["owned-a", "other"]}
    assert refs["provider_to_models"] == {"owned-a": ["mixed"]}
    assert refs["model_lanes"] == {
        "mixed": [
            {"provider": "owned-a", "upstream_model": "up"},
            {"provider": "other", "upstream_model": None},
        ]
    }
    assert refs["routing_rules"] == {
        "mixed": [{"action": "pause", "provider": "other"}]
    }


def test_document_references_skips_lanes_without_a_provider_name():
    data: dict[str, Any] = {
        "models": {
            "m": {
                "providers": [
                    "",
                    {"name": ""},
                    "a",
                    {"upstream_model": "ignored"},
                ]
            }
        }
    }

    refs = document_references(data)

    assert refs["model_to_providers"] == {"m": ["a"]}
    assert refs["provider_to_models"] == {"a": ["m"]}
    assert refs["model_lanes"] == {"m": [{"provider": "a", "upstream_model": None}]}
    assert refs["routing_rules"] == {"m": []}
