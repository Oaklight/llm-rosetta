"""Renaming or removing a provider keeps every config reference in step.

A provider name is not stored in one place.  A model may name it as a bare
string, as ``provider``, as a lane in ``providers[]`` (a bare name or a
``{"name": ...}`` mapping), and as the target of a ``routing.rules`` action.
The rename path used to rewrite only the two legacy single-provider shapes, so
a renamed provider left every multi-lane model pointing at a name that no
longer existed.  Removing a provider had the mirror problem: a rule that named
it survived and made the document fail its next load.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.admin.routes._shared import _handle_provider_rename
from llm_rosetta_gateway.admin.routes.config.model_providers import (
    _remove_all_lanes_of_provider,
    _remove_provider_from_entry,
)
from llm_rosetta_gateway.admin.routes.config.providers import put_provider
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import ConfigDocument, GatewayConfig, JsoncConfigIO

OLD = "anthropic claude"
NEW = "claude school"
PROVIDER = {
    "type": "chat_completions",
    "base_url": "https://api.example/v1",
    "api_key": "test-key",
}


def _request(
    tmp_path: Path,
    raw: dict[str, Any],
    *,
    name: str = NEW,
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
        path_params={"name": name},
        method="PUT",
        headers={},
        json=lambda: dict(body or {}),
    )


def _on_disk(request: SimpleNamespace) -> dict[str, Any]:
    return json.loads(Path(request.app.config_path).read_text(encoding="utf-8"))


class TestProviderRenameCascade:
    def test_every_reference_shape_is_rewritten(self):
        data: dict[str, Any] = {
            "providers": {OLD: dict(PROVIDER), "other": dict(PROVIDER)},
            "models": {
                "legacy-string": OLD,
                "legacy-dict": {"provider": OLD, "capabilities": ["text"]},
                "lane-strings": {"providers": [OLD, "other"]},
                "lane-objects": {
                    "providers": [
                        {"name": OLD, "weight": 3, "upstream_model": "claude-3"},
                        {"name": "other"},
                    ]
                },
                "rules": {
                    "providers": [OLD, "other"],
                    "routing": {
                        "strategy": "weighted",
                        "rules": [
                            {"when": {"images": True}, "use": OLD},
                            {"when": {"agents": ["codex"]}, "pause": OLD},
                            {"when": {}, "use": "other"},
                        ],
                    },
                },
            },
        }

        assert _handle_provider_rename(ConfigDocument(data), OLD, NEW) is None

        assert OLD not in data["providers"]
        assert "other" in data["providers"]
        assert data["models"]["legacy-string"] == NEW
        assert data["models"]["legacy-dict"]["provider"] == NEW
        assert data["models"]["lane-strings"]["providers"] == [NEW, "other"]
        assert data["models"]["lane-objects"]["providers"][0] == {
            "name": NEW,
            "weight": 3,
            "upstream_model": "claude-3",
        }
        assert data["models"]["rules"]["routing"]["rules"] == [
            {"when": {"images": True}, "use": NEW},
            {"when": {"agents": ["codex"]}, "pause": NEW},
            {"when": {}, "use": "other"},
        ]
        # The old name must not survive anywhere, including a lane's upstream
        # model, which is a vendor name and must stay exactly as written.
        assert OLD not in json.dumps(data)
        assert (
            data["models"]["lane-objects"]["providers"][0]["upstream_model"]
            == "claude-3"
        )

    def test_unrelated_lanes_and_rules_are_left_alone(self):
        data: dict[str, Any] = {
            "providers": {OLD: dict(PROVIDER), "other": dict(PROVIDER)},
            "models": {
                "m": {
                    "providers": [
                        {"name": OLD, "upstream_model": "a"},
                        {"name": "other", "weight": 2, "upstream_model": "b"},
                    ],
                    "routing": {
                        "strategy": "ordered",
                        "rules": [{"when": {}, "pause": "other"}],
                    },
                }
            },
        }

        assert _handle_provider_rename(ConfigDocument(data), OLD, NEW) is None

        lane = data["models"]["m"]["providers"][1]
        assert lane == {"name": "other", "weight": 2, "upstream_model": "b"}
        assert data["models"]["m"]["routing"] == {
            "strategy": "ordered",
            "rules": [{"when": {}, "pause": "other"}],
        }

    @pytest.mark.asyncio
    async def test_the_admin_route_rewrites_the_document_and_reloads(
        self, tmp_path: Path
    ):
        raw = {
            "providers": {OLD: dict(PROVIDER)},
            "models": {
                "claude-haiku-5.5": {
                    "providers": [
                        {"name": OLD, "upstream_model": "claude-haiku-5.5"},
                    ],
                    "routing": {"rules": [{"when": {}, "use": OLD}]},
                }
            },
        }
        request = _request(
            tmp_path,
            raw,
            body={
                "rename_from": OLD,
                "type": "chat_completions",
                "base_url": PROVIDER["base_url"],
                "api_key": PROVIDER["api_key"],
            },
        )

        response = await put_provider(request)

        assert response.status_code == 200
        stored = _on_disk(request)
        assert OLD not in stored["providers"]
        assert NEW in stored["providers"]
        assert stored["models"]["claude-haiku-5.5"]["providers"][0]["name"] == NEW
        assert stored["models"]["claude-haiku-5.5"]["routing"]["rules"][0] == {
            "when": {},
            "use": NEW,
        }
        assert request.app.gateway_config is not None


class TestProviderRemovalKeepsRulesValid:
    def test_removing_the_last_lane_drops_its_rules(self):
        models: dict[str, Any] = {
            "m": {
                "providers": ["p", "q"],
                "routing": {
                    "strategy": "ordered",
                    "rules": [
                        {"when": {"images": True}, "use": "p"},
                        {"when": {}, "pause": "q"},
                    ],
                },
            }
        }

        assert (
            _remove_provider_from_entry(ConfigDocument({"models": models}), "m", "p")
            is None
        )

        assert models["m"]["provider"] == "q"
        assert models["m"]["routing"]["rules"] == [{"when": {}, "pause": "q"}]

    def test_removing_one_lane_keeps_a_rule_while_another_lane_remains(self):
        models: dict[str, Any] = {
            "m": {
                "providers": [
                    {"name": "p", "upstream_model": "a"},
                    {"name": "p", "upstream_model": "b"},
                    {"name": "q"},
                ],
                "routing": {"rules": [{"when": {}, "use": "p"}]},
            }
        }

        assert (
            _remove_provider_from_entry(
                ConfigDocument({"models": models}), "m", "p", "a"
            )
            is None
        )

        assert models["m"]["routing"]["rules"] == [{"when": {}, "use": "p"}]

    def test_deleting_a_provider_drops_rules_naming_it(self):
        models: dict[str, Any] = {
            "m": {
                "providers": ["p", "q"],
                "routing": {
                    "strategy": "ordered",
                    "rules": [
                        {"when": {"images": True}, "use": "p"},
                        {"when": {}, "use": "q"},
                    ],
                },
            }
        }

        assert (
            _remove_all_lanes_of_provider(ConfigDocument({"models": models}), "m", "p")
            == "trimmed"
        )

        assert models["m"]["provider"] == "q"
        assert models["m"]["routing"]["rules"] == [{"when": {}, "use": "q"}]

    def test_a_routing_block_that_only_held_the_dropped_rule_is_removed(self):
        models: dict[str, Any] = {
            "m": {
                "providers": ["p", "q"],
                "routing": {"rules": [{"when": {}, "pause": "p"}]},
            }
        }

        assert (
            _remove_all_lanes_of_provider(ConfigDocument({"models": models}), "m", "p")
            == "trimmed"
        )

        assert "routing" not in models["m"]


def test_a_lane_the_document_layer_cannot_remove_is_not_a_silent_success():
    """A lane the document layer cannot find is a 404, not a successful save."""
    models: dict[str, Any] = {"m": {"providers": ["q"]}}

    response = _remove_provider_from_entry(ConfigDocument({"models": models}), "m", "p")

    assert response is not None
    assert response.status_code == 404
    assert "not found on model" in json.loads(response.body)["error"]
    assert models == {"m": {"providers": ["q"]}}


class TestRulesMayNameADeclaredButOffProvider:
    def test_a_disabled_provider_is_still_a_valid_rule_target(self):
        raw = {
            "providers": {
                "p": dict(PROVIDER),
                "q": {**PROVIDER, "enabled": False},
            },
            "models": {
                "m": {
                    "providers": ["p", "q"],
                    "routing": {"rules": [{"when": {"images": True}, "use": "q"}]},
                }
            },
        }

        config = GatewayConfig(raw)

        assert [lane.name for lane in config.models["m"].providers] == ["p"]
        assert config.models["m"].routing.rules[0].use == "q"

    def test_a_lane_switched_off_is_still_a_valid_rule_target(self):
        raw = {
            "providers": {"p": dict(PROVIDER), "q": dict(PROVIDER)},
            "models": {
                "m": {
                    "providers": ["p", {"name": "q", "enabled": False}],
                    "routing": {"rules": [{"when": {}, "pause": "q"}]},
                }
            },
        }

        config = GatewayConfig(raw)

        assert [lane.name for lane in config.models["m"].providers] == ["p"]
        assert config.models["m"].routing.rules[0].pause == "q"

    def test_a_provider_the_document_does_not_define_is_still_refused(self):
        raw = {
            "providers": {"p": dict(PROVIDER)},
            "models": {
                "m": {
                    "providers": ["p", "ghost"],
                    "routing": {"rules": [{"when": {}, "use": "ghost"}]},
                }
            },
        }

        with pytest.raises(ValueError, match="not a provider of this model"):
            GatewayConfig(raw)
