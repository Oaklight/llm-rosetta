"""Tests for ``provider_groups``: one account, several LLM channels.

A group declares one credential scope and compiles each channel into an
ordinary flat runtime entry with the id ``<group>/<channel>``.  The grouped
document is additive and survives a load/save round trip.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.config.loader import load_gateway_config
from llm_rosetta_gateway.config.io import JsoncConfigIO, write_config
from llm_rosetta_gateway.config.groups import RESERVED_IDS
from llm_rosetta_gateway.routing import EligibilityStage, ProviderEntry
from _moved_vendors import load_providers_with_moved


@pytest.fixture(autouse=True)
def _register_shims():
    """The compiled channels resolve their shim and format through the registry."""
    load_providers_with_moved()


def _argo_document(**overrides):
    """A document with one group and three channels in two formats."""
    document = {
        "provider_groups": {
            "argo": {
                "label": "Argo",
                "logo": "argo",
                "api_key": "sk-group",
                "models_path": "/v1/models",
                "channels": {
                    "claude": {
                        "shim": "anthropic--messages",
                        "base_url": "https://argo.example.com",
                    },
                    "gpt": {
                        "shim": "openai--open_responses",
                        "base_url": "https://argo.example.com",
                    },
                    "gemini": {
                        "shim": "openai--chat_completions",
                        "base_url": "https://argo.example.com/gemini",
                        "models_path": "/gemini/models",
                    },
                },
            }
        },
        "models": {
            "claude-sonnet": {
                "providers": [
                    {
                        "name": "argo/claude",
                        "upstream_model": "claude-sonnet-4-5",
                    }
                ]
            }
        },
    }
    document.update(overrides)
    return document


class TestCompilation:
    """Channels become ordinary runtime providers with stable ids."""

    def test_one_provider_info_per_channel(self):
        cfg = GatewayConfig(_argo_document())
        assert set(cfg.providers) == {"argo/claude", "argo/gpt", "argo/gemini"}
        for name in cfg.providers:
            assert cfg.providers[name].config_name == name

    def test_identity_format_and_shim_mapping(self):
        cfg = GatewayConfig(_argo_document())
        assert cfg.provider_types["argo/claude"] == "messages"
        assert cfg.provider_types["argo/gpt"] == "open_responses"
        assert cfg.provider_types["argo/gemini"] == "chat_completions"
        assert cfg.provider_shim_names["argo/claude"] == "anthropic--messages"
        assert cfg.provider_shim_names["argo/gpt"] == "openai--open_responses"
        assert cfg.provider_shim_names["argo/gemini"] == "openai--chat_completions"

    def test_channel_owns_its_base_url(self):
        cfg = GatewayConfig(_argo_document())
        assert cfg.providers["argo/claude"].base_url == "https://argo.example.com"
        assert (
            cfg.providers["argo/gemini"].base_url == "https://argo.example.com/gemini"
        )

    def test_group_models_path_is_a_default_and_channel_overrides_it(self):
        cfg = GatewayConfig(_argo_document())
        assert cfg.provider_models_paths["argo/claude"] == "/v1/models"
        assert cfg.provider_models_paths["argo/gpt"] == "/v1/models"
        assert cfg.provider_models_paths["argo/gemini"] == "/gemini/models"

    def test_model_alias_references_the_compiled_id(self):
        cfg = GatewayConfig(_argo_document())
        route = cfg.models["claude-sonnet"]
        assert [entry.name for entry in route.providers] == ["argo/claude"]
        assert route.providers[0].upstream_model == "claude-sonnet-4-5"

    def test_disabled_channel_takes_no_traffic_but_stays_visible(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["channels"]["gpt"]["enabled"] = False
        cfg = GatewayConfig(document)
        assert "argo/gpt" not in cfg.providers
        assert "argo/gpt" in cfg.raw_providers
        assert cfg.provider_groups["argo"]["channels"]["gpt"]["enabled"] is False

    def test_group_and_flat_providers_coexist(self):
        document = _argo_document()
        document["providers"] = {
            "local": {
                "api_key": "sk-local",
                "base_url": "https://local.example.com",
                "type": "openai--chat_completions",
            }
        }
        cfg = GatewayConfig(document)
        assert "local" in cfg.providers
        assert "argo/claude" in cfg.providers

    def test_grouped_document_is_kept_and_not_flattened(self):
        document = _argo_document()
        cfg = GatewayConfig(document)
        assert cfg.raw_provider_groups == document["provider_groups"]
        # The raw provider mapping is the compiled view; the document itself
        # never gained a compiled channel.
        assert "providers" not in document
        assert "argo/claude" in cfg.raw_providers


class TestCredentialScope:
    """A group is one credential scope: one ring, one sign-in, one account."""

    def test_static_key_channels_share_one_key_ring(self):
        cfg = GatewayConfig(_argo_document())
        ring = cfg.providers["argo/claude"].key_ring
        assert cfg.providers["argo/gpt"].key_ring is ring
        assert cfg.providers["argo/gemini"].key_ring is ring

    def test_static_key_channels_produce_one_account_token(self):
        cfg = GatewayConfig(_argo_document())
        tokens = {cfg.provider_account_tokens[name] for name in cfg.providers}
        assert len(tokens) == 1
        assert next(iter(tokens)).startswith("key:")

    def test_command_credential_mints_once_per_group(self):
        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group.pop("api_key")
        group["token_command"] = ["echo", "min ted"]
        cfg = GatewayConfig(document)

        owner = cfg.providers["argo/claude"]
        assert owner.mints_credential is True
        for name in ("argo/gpt", "argo/gemini"):
            channel = cfg.providers[name]
            assert channel.mints_credential is False
            assert channel.key_ring is owner.key_ring
            assert channel.credential_owner is owner
            assert channel.token_status == owner.token_status
        # The account identity is the command, held once.
        assert len({cfg.provider_account_tokens[name] for name in cfg.providers}) == 1

    @pytest.mark.asyncio
    async def test_reload_serializes_mints_without_debouncing_the_new_ring(
        self, monkeypatch
    ):
        from llm_rosetta_gateway.transport import token_refresh

        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group.pop("api_key")
        group["token_command"] = ["echo", "unused"]
        old = GatewayConfig(document).providers["argo/claude"]
        group["channels"]["claude"]["enabled"] = False
        providers = GatewayConfig(document).providers
        new = providers["argo/gpt"]
        sibling = providers["argo/gemini"].minting_owner()
        assert old.key_ring is not new.key_ring
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def mint(info):
            calls.append(info.config_name)
            if info is old:
                entered.set()
                await release.wait()
            return info.config_name

        monkeypatch.setattr(token_refresh, "mint_credential", mint)
        first = asyncio.create_task(token_refresh.force_refresh(old, debounce=False))
        await entered.wait()
        second = asyncio.create_task(token_refresh.force_refresh(new))
        try:
            await asyncio.sleep(0)  # Let the new owner reach the old owner's lock.
            assert calls == [old.config_name]
        finally:
            release.set()
            await asyncio.gather(first, second)
        assert await token_refresh.force_refresh(sibling)
        assert calls == [old.config_name, new.config_name]
        assert new.key_ring.next() == new.config_name

    def test_startup_seeds_one_credential_per_group(self):
        from llm_rosetta_gateway.maintenance.startup import DeferredStartup

        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group.pop("api_key")
        group["token_command"] = ["echo", "min ted"]
        cfg = GatewayConfig(document)

        deferred = DeferredStartup(cfg, app=None)
        assert set(deferred._provider_states) == {"argo/claude"}

    def test_exchange_signs_in_once_and_keeps_one_record_dir(self, tmp_path: Path):
        document = {
            "provider_groups": {
                "chatgpt": {
                    "label": "ChatGPT",
                    "channels": {
                        "a": {
                            "shim": "chatgpt--open_responses",
                            "base_url": "https://api.openai.com/v1",
                        },
                        "b": {
                            "shim": "chatgpt--open_responses",
                            "base_url": "https://api.openai.com/v1",
                        },
                    },
                }
            },
            "server": {"data_dir": str(tmp_path)},
        }
        cfg = GatewayConfig(document)

        owner = cfg.providers["chatgpt/a"]
        other = cfg.providers["chatgpt/b"]
        assert owner.mints_credential is True
        assert owner.auth_exchange is not None
        assert other.mints_credential is False
        assert other.auth_exchange is None
        assert other.auth_context is None
        assert other.credential_owner is owner
        assert other.key_ring is owner.key_ring
        assert (
            cfg.provider_account_tokens["chatgpt/a"]
            == cfg.provider_account_tokens["chatgpt/b"]
        )
        assert cfg.provider_account_tokens["chatgpt/a"].startswith("grp:")
        assert owner.managed_auth_state_dir == str(tmp_path / "shim-auth" / "chatgpt")
        assert other.managed_auth_state_dir is None

    def test_quota_identity_follows_the_group(self):
        cfg = GatewayConfig(_argo_document())
        identities = {cfg.providers[name].quota_identity for name in cfg.providers}
        assert len(identities) == 1
        assert None not in identities

    def test_same_format_tier_two_spans_channels_of_one_group(self):
        document = _argo_document()
        document["models"]["m"] = {"providers": ["argo/claude", "argo/gpt"]}
        document["server"] = {"prefer_same_format": True}
        cfg = GatewayConfig(document)

        ctx = cfg.selection_context("m", "messages")
        EligibilityStage().run(ctx)
        groups = cfg._same_format.groups_for(ctx)
        assert groups is not None
        token = cfg.provider_account_tokens["argo/claude"]
        assert token == cfg.provider_account_tokens["argo/gpt"]
        assert [entry.name for entry in groups.by_account[token].providers] == [
            "argo/claude"
        ]
        # The anchor picked with no preference would be the responses channel;
        # tier two realigns it onto the account's same-format channel.
        anchor = ProviderEntry("argo/gpt")
        chosen = cfg._same_format.select_tiered(groups, anchor, ctx)
        assert chosen is not None
        assert chosen.name == "argo/claude"

    def test_typed_face_belongs_to_the_group(self):
        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group["embeddings"] = {
            "shim": "openai--embedding",
            "base_url": "https://embed.example.com",
        }
        document["models"]["embed"] = {"provider": "argo", "type": "embeddings"}
        cfg = GatewayConfig(document)

        assert "argo" in cfg.embeddings_providers
        assert cfg.embeddings_providers["argo"]["format"] == "openai"
        route = cfg.resolve_embedding("embed")
        assert route.provider_name == "argo"
        assert route.provider_info.base_url == "https://embed.example.com"
        # The typed face forwards the group's one credential.
        assert (
            cfg.embeddings_provider_infos["argo"].key_ring
            is cfg.providers["argo/claude"].key_ring
        )
        assert (
            cfg.provider_account_tokens["argo"]
            == cfg.provider_account_tokens["argo/claude"]
        )

    def test_empty_typed_face_does_not_create_a_provider(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["embeddings"] = {}
        cfg = GatewayConfig(document)
        assert "argo" not in cfg.providers
        assert cfg.provider_groups["argo"]["typed_faces"] == []

    def test_flat_typed_face_spelling_is_accepted(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["embeddings_shim"] = "openai--embedding"
        document["provider_groups"]["argo"]["embeddings_path"] = "/v1/embeddings"
        document["models"]["embed"] = {"provider": "argo", "type": "embeddings"}
        cfg = GatewayConfig(document)
        assert cfg.embeddings_providers["argo"]["format"] == "openai"
        assert cfg.resolve_embedding("embed").provider_name == "argo"


class TestFlatEquivalence:
    """A document with no groups keeps the runtime behaviour it wrote."""

    def test_flat_config_is_unchanged(self):
        flat = {
            "providers": {
                "chat_a": {
                    "type": "openai--chat_completions",
                    "api_key": "sk-a",
                    "base_url": "https://a.example.com",
                },
                "resp_a": {
                    "type": "openai--open_responses",
                    "api_key": "sk-a",
                    "base_url": "https://a.example.com",
                },
            },
            "models": {
                "m": {"providers": ["chat_a", "resp_a"]},
            },
        }
        cfg = GatewayConfig(flat)

        assert cfg.provider_groups == {}
        assert cfg.raw_provider_groups is None
        assert set(cfg.raw_providers) == set(flat["providers"])
        assert cfg.provider_types == {
            "chat_a": "chat_completions",
            "resp_a": "open_responses",
        }
        assert [entry.name for entry in cfg.models["m"].providers] == [
            "chat_a",
            "resp_a",
        ]
        assert (
            cfg.provider_account_tokens["chat_a"]
            == cfg.provider_account_tokens["resp_a"]
        )
        # The caller's document is not mutated.
        assert set(flat["providers"]) == {"chat_a", "resp_a"}


class TestRoundTrip:
    """The grouped document survives a load/save cycle."""

    def test_load_and_save_keeps_the_grouped_document(self, tmp_path: Path):
        document = _argo_document()
        path = tmp_path / "config.jsonc"
        path.write_text(json.dumps(document), encoding="utf-8")

        cfg = load_gateway_config(str(path))
        assert set(cfg.providers) == {"argo/claude", "argo/gpt", "argo/gemini"}

        raw = JsoncConfigIO().load_raw(str(path))
        assert raw["provider_groups"] == document["provider_groups"]
        # The compiled ids were never written into ``providers``.
        assert "providers" not in raw or "argo/claude" not in raw["providers"]

        # Saving the document back leaves the group exactly as written.
        write_config(str(path), raw)
        again = JsoncConfigIO().load_raw(str(path))
        assert again["provider_groups"] == document["provider_groups"]
        assert "providers" not in again or "argo/claude" not in again["providers"]


class TestAdminPayload:
    """The config payload carries group metadata for the next PR's card."""

    def test_group_metadata_includes_compiled_channel_ids(self):
        from llm_rosetta_gateway.admin.routes.config.payload import (
            _provider_groups_payload,
        )

        cfg = GatewayConfig(_argo_document())
        payload = _provider_groups_payload(cfg)

        group = payload["argo"]
        assert group["label"] == "Argo"
        assert group["logo"] == "argo"
        assert group["credential_owner"] == "argo/claude"
        assert group["credential_source"] == "static_key"
        assert group["channels"]["gemini"]["id"] == "argo/gemini"
        assert group["channels"]["gemini"]["format"] == "chat_completions"
        assert group["channels"]["claude"]["shim"] == "anthropic--messages"
        # No credential value reaches the browser.
        assert "sk-group" not in json.dumps(payload)


class TestValidation:
    """Bad ids and unknown keys are refused at load, naming the offence."""

    def _error(self, document) -> str:
        with pytest.raises(ValueError) as exc:
            GatewayConfig(document)
        return str(exc.value)

    def test_group_id_collides_with_a_flat_provider(self):
        document = _argo_document()
        document["providers"] = {
            "argo": {
                "type": "openai--chat_completions",
                "base_url": "https://flat.example.com",
                "api_key": "sk",
            }
        }
        message = self._error(document)
        assert "argo" in message
        assert "collides" in message

    def test_compiled_id_collides_with_a_flat_provider(self):
        document = _argo_document()
        document["providers"] = {
            "argo/claude": {
                "type": "openai--chat_completions",
                "base_url": "https://flat.example.com",
                "api_key": "sk",
            }
        }
        message = self._error(document)
        assert "argo/claude" in message
        assert "collides" in message

    def test_channel_id_collides_with_a_flat_provider(self):
        document = _argo_document()
        document["providers"] = {
            "claude": {
                "type": "openai--chat_completions",
                "base_url": "https://flat.example.com",
                "api_key": "sk",
            }
        }
        message = self._error(document)
        assert "claude" in message
        assert "collides" in message

    @pytest.mark.parametrize("reserved", sorted(RESERVED_IDS))
    def test_reserved_group_id_is_refused(self, reserved):
        document = _argo_document()
        group = document["provider_groups"].pop("argo")
        document["provider_groups"][reserved] = group
        # A reserved group id is refused even when it is also a section name.
        message = self._error(document)
        assert "reserved" in message

    def test_reserved_channel_id_is_refused(self):
        document = _argo_document()
        channels = document["provider_groups"]["argo"]["channels"]
        channels["models"] = channels.pop("claude")
        message = self._error(document)
        assert "reserved" in message

    def test_unknown_group_key_is_refused(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["colour"] = "red"
        message = self._error(document)
        assert "colour" in message
        assert "unknown key" in message

    def test_unknown_channel_key_is_refused(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["channels"]["gpt"]["colour"] = "red"
        message = self._error(document)
        assert "colour" in message
        assert "unknown key" in message

    def test_channel_cannot_override_the_group_credential(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["channels"]["gpt"]["api_key"] = "sk-2"
        message = self._error(document)
        assert "cannot override the group credential" in message

    def test_group_needs_at_least_one_channel(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["channels"] = {}
        message = self._error(document)
        assert "at least one channel" in message

    def test_channel_needs_a_shim_or_type(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["channels"]["gpt"] = {
            "base_url": "https://argo.example.com"
        }
        message = self._error(document)
        assert "must declare 'shim' or 'type'" in message

    def test_invalid_id_is_refused(self):
        document = _argo_document()
        channels = document["provider_groups"]["argo"]["channels"]
        channels["bad/channel"] = channels.pop("claude")
        message = self._error(document)
        assert "not a valid id" in message

    def test_empty_group_id_is_refused(self):
        document = _argo_document()
        group = document["provider_groups"].pop("argo")
        document["provider_groups"][""] = group
        message = self._error(document)
        assert "non-empty string" in message

    def test_group_section_must_be_an_object(self):
        message = self._error({"provider_groups": [1, 2]})
        assert "must be an object" in message


class TestCredentialOwnerSelection:
    """The owner is a channel that actually mints, not the first one written."""

    def test_a_minting_channel_becomes_the_owner(self, tmp_path: Path):
        document = {
            "provider_groups": {
                "g": {
                    "channels": {
                        "plain": {
                            "shim": "openai--open_responses",
                            "base_url": "https://api.openai.com/v1",
                        },
                        "chatgpt": {
                            "shim": "chatgpt--open_responses",
                            "base_url": "https://api.openai.com/v1",
                        },
                    }
                }
            },
            "server": {"data_dir": str(tmp_path)},
        }

        cfg = GatewayConfig(document)

        owner = cfg.providers["g/chatgpt"]
        plain = cfg.providers["g/plain"]
        assert owner.mints_credential is True
        assert owner.auth_exchange is not None
        assert plain.mints_credential is False
        assert plain.credential_owner is owner
        assert plain.key_ring is owner.key_ring
        assert cfg.provider_groups["g"]["credential_owner"] == "g/chatgpt"

    def test_channels_minting_by_different_mechanisms_are_refused(self):
        # Two shims that each ship an exchange: one group cannot hold both
        # sign-ins.  Built directly because the frozen vendor set carries one
        # exchange shim, not two.
        from types import SimpleNamespace
        from typing import Any, cast

        from llm_rosetta_gateway.config.core import _share_group_credentials
        from llm_rosetta_gateway.config.groups import GroupCompilation

        class _ExchangeA:
            pass

        class _ExchangeB:
            pass

        def _minting(name: str, exchange: Any) -> SimpleNamespace:
            return SimpleNamespace(
                name=name,
                keyless=False,
                mints_credential=True,
                auth_exchange=exchange(),
                token_command=None,
            )

        providers = {
            "g/a": _minting("g/a", _ExchangeA),
            "g/b": _minting("g/b", _ExchangeB),
        }
        compilation = GroupCompilation(
            credential_owners={"g": "g/a"},
            members={"g": ("g/a", "g/b")},
            groups={"g": {}},
        )

        with pytest.raises(ValueError) as caught:
            _share_group_credentials(
                cast(Any, providers),
                compilation,
                {"g/a": "shim-a", "g/b": "shim-b"},
            )

        assert "different mechanisms" in str(caught.value)

    def test_one_vendor_exchange_shared_across_its_leaves_is_one_mechanism(self):
        """A vendor manifest attaches one exchange to every leaf (Argo/AskSage)."""
        from types import SimpleNamespace
        from typing import Any

        from llm_rosetta_gateway.config.core import _credential_mechanism

        class _VendorExchange:
            pass

        class _OtherExchange:
            pass

        def _pinfo(exchange: Any) -> Any:
            return SimpleNamespace(auth_exchange=exchange, token_command=None)

        assert _credential_mechanism(
            _pinfo(_VendorExchange()), "vendor--chat"
        ) == _credential_mechanism(_pinfo(_VendorExchange()), "vendor--messages")
        assert _credential_mechanism(
            _pinfo(_VendorExchange()), "vendor--chat"
        ) != _credential_mechanism(_pinfo(_OtherExchange()), "vendor--chat")

    def test_mixed_keyless_and_credentialed_channels_are_refused(self, tmp_path: Path):
        document = {
            "provider_groups": {
                "g": {
                    "channels": {
                        "credentialed": {
                            "shim": "openai--chat_completions",
                            "base_url": "https://api.openai.com/v1",
                        },
                        # The ACP shim is keyless: the vendor CLI owns the
                        # sign-in, so it cannot share a keyed group credential.
                        "keyless": {"shim": "antigravity--acp"},
                    }
                }
            },
            "server": {"data_dir": str(tmp_path)},
        }

        with pytest.raises(ValueError) as caught:
            GatewayConfig(document)

        assert "keyless" in str(caught.value)


class TestSharedRingEligibility:
    """Every member's 429 state stays in force on the group's one ring."""

    @pytest.fixture(autouse=True)
    def _clean_quota_state(self):
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        QUOTA_STATE.clear()
        yield
        QUOTA_STATE.clear()

    def test_a_channel_429_leaves_the_shared_ring_with_no_usable_key(self):
        from llm_rosetta_gateway.quota.models import credential_fingerprint
        from llm_rosetta_gateway.quota.rate_limit import RateLimitPolicy
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group["api_key"] = "k1,k2"
        group["embeddings"] = {
            "shim": "openai--embedding",
            "base_url": "https://embed.example.com",
        }
        cfg = GatewayConfig(document)

        policy = RateLimitPolicy(after=1)
        for key in ("k1", "k2"):
            QUOTA_STATE.rate_limits.note(
                "argo/claude", credential_fingerprint(key), policy
            )

        ring = cfg.providers["argo/claude"].key_ring
        # The typed face is bound after the channels; a replaced predicate
        # would only ask the "argo" records and still answer True.
        assert cfg.embeddings_provider_infos["argo"].key_ring is ring
        assert ring.any_usable() is False


class TestTypedFaceRenewal:
    """A typed face of a group renews through the channel that signs in."""

    def test_a_group_face_finds_the_owner_two_links_away(self):
        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group.pop("api_key")
        group["token_command"] = ["echo", "min ted"]
        group["embeddings"] = {
            "shim": "openai--embedding",
            "base_url": "https://embed.example.com",
        }
        document["models"]["embed"] = {"provider": "argo", "type": "embeddings"}
        cfg = GatewayConfig(document)

        face = cfg.embeddings_provider_infos["argo"]
        owner = cfg.providers["argo/claude"]
        assert face.mints_credential is False
        assert face.minting_owner() is owner

    def test_a_typed_401_refreshes_the_owner_and_retries(self, monkeypatch):
        import asyncio
        from types import SimpleNamespace
        from typing import Any, cast

        from llm_rosetta_gateway.pipelines import typed as typed_module
        from llm_rosetta_gateway.transport import token_refresh

        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group.pop("api_key")
        group["token_command"] = ["echo", "min ted"]
        group["embeddings"] = {
            "shim": "openai--embedding",
            "base_url": "https://embed.example.com",
        }
        document["models"]["embed"] = {"provider": "argo", "type": "embeddings"}
        cfg = GatewayConfig(document)
        face = cfg.embeddings_provider_infos["argo"]
        owner = cfg.providers["argo/claude"]
        route = cast(Any, SimpleNamespace(provider_info=face, provider_name="argo"))

        refreshed = []

        async def _refresh(pinfo):
            refreshed.append(pinfo)
            return True

        monkeypatch.setattr(token_refresh, "force_refresh", _refresh)
        refused = SimpleNamespace(status_code=401, error_text="unauthorized")

        retry = asyncio.run(
            typed_module._credential_retry(refused, route, already_refreshed=False)
        )

        assert retry is True
        assert refreshed == [owner]


class TestDisabledFace:
    def test_a_disabled_typed_face_creates_no_runtime_provider(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["embeddings"] = {
            "shim": "openai--embedding",
            "enabled": False,
        }
        cfg = GatewayConfig(document)

        assert "argo" not in cfg.providers
        assert cfg.provider_groups["argo"]["typed_faces"] == []

    def test_a_disabled_flat_typed_face_creates_no_runtime_provider(self):
        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group["embeddings_shim"] = "openai--embedding"
        group["embeddings_enabled"] = False
        cfg = GatewayConfig(document)

        assert "argo" not in cfg.providers
        assert cfg.provider_groups["argo"]["typed_faces"] == []


class TestGroupKeyCoverage:
    def test_account_keys_live_on_the_group_and_endpoint_keys_on_a_channel(self):
        document = _argo_document()
        group = document["provider_groups"]["argo"]
        group["quota"] = {"interval": 60}
        group["key_affinity"] = True
        group["channels"]["gpt"]["circuit_breaker"] = {"after": 3}
        group["channels"]["gpt"]["supports_custom_tools"] = True
        group["channels"]["gpt"]["max_tool_description_length"] = 120

        cfg = GatewayConfig(document)

        assert cfg.provider_key_affinity["argo/gpt"] is True
        assert cfg.provider_supports_custom_tools["argo/gpt"] is True
        assert cfg.provider_max_tool_description_length["argo/gpt"] == 120


class TestDraftModelReferences:
    """The editor's validator partitions compiled ids by model type."""

    def _draft(self, tmp_path: Path, document, model):
        from llm_rosetta_gateway.config.edit import ConfigDraft

        document = json.loads(json.dumps(document))
        document["models"] = {"target": model}
        path = tmp_path / "config.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return ConfigDraft.load(str(path))

    def _errors(self, tmp_path: Path, document, model) -> str:
        return "\n".join(self._draft(tmp_path, document, model).validate().errors)

    def _face_document(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["embeddings"] = {
            "shim": "openai--embedding",
            "base_url": "https://embed.example.com",
        }
        return document

    def test_an_llm_model_cannot_name_the_group_face(self, tmp_path: Path):
        errors = self._errors(
            tmp_path, self._face_document(), {"provider": "argo", "type": "llm"}
        )

        assert "not configured for llm" in errors

    def test_a_typed_model_cannot_name_a_channel(self, tmp_path: Path):
        errors = self._errors(
            tmp_path,
            self._face_document(),
            {"provider": "argo/claude", "type": "embeddings"},
        )

        assert "not configured for embeddings" in errors

    def test_a_typed_model_may_name_the_face_of_its_type(self, tmp_path: Path):
        errors = self._errors(
            tmp_path,
            self._face_document(),
            {"provider": "argo", "type": "embeddings"},
        )

        assert "not configured" not in errors

    def test_a_typed_model_cannot_name_a_face_of_another_type(self, tmp_path: Path):
        errors = self._errors(
            tmp_path,
            self._face_document(),
            {"provider": "argo", "type": "rerank"},
        )

        assert "not configured for rerank" in errors


class TestDocumentRuntimeReferences:
    """A model may name a compiled channel, or a group that declares its face."""

    def _document(self, document):
        from llm_rosetta_gateway.config.document import ConfigDocument

        return ConfigDocument(json.loads(json.dumps(document)))

    def _face_document(self):
        document = _argo_document()
        document["provider_groups"]["argo"]["embeddings"] = {
            "format": "openai",
            "base_url": "https://embed.example.com",
        }
        return document

    def test_a_channel_runtime_id_is_a_model_provider(self):
        document = self._document(_argo_document())

        entry = document.runtime_provider_entry("argo/claude")

        assert entry is not None
        assert entry["base_url"] == "https://argo.example.com"
        # The raw section still holds no compiled id: the entry is derived.
        assert document.provider_entry("argo/claude") is None

    def test_a_group_without_a_typed_face_is_not_a_model_provider(self):
        document = self._document(_argo_document())

        assert document.runtime_provider_entry("argo") is None

    def test_a_typed_face_makes_the_group_id_a_model_provider(self):
        document = self._document(self._face_document())

        assert document.runtime_provider_entry("argo") is not None
        # An unknown channel is still unknown.
        assert document.runtime_provider_entry("argo/mini") is None

    def test_group_runtime_ids_include_the_typed_face(self):
        document = self._document(self._face_document())

        assert document.group_runtime_ids("argo") == [
            "argo/claude",
            "argo/gpt",
            "argo/gemini",
            "argo",
        ]

    def test_delete_group_refuses_a_typed_model_naming_the_group_id(self):
        from llm_rosetta_gateway.config.document import ConfigDocumentError

        data = self._face_document()
        data["models"]["embed"] = {"provider": "argo", "type": "embeddings"}
        document = self._document(data)

        with pytest.raises(ConfigDocumentError) as caught:
            document.delete_group("argo")

        assert caught.value.kind == "provider_in_use"
        assert "embed" in str(caught.value)

    def test_delete_group_cascade_removes_a_typed_model(self):
        data = self._face_document()
        data["models"]["embed"] = {"provider": "argo", "type": "embeddings"}
        document = self._document(data)

        removal = document.delete_group("argo", cascade="delete")

        assert set(removal.deleted_models) == {"claude-sonnet", "embed"}
        assert "embed" not in document.models
        assert "argo" not in document.data["provider_groups"]


class TestAdminPreflightGroupCredentials:
    """The group-card preflight refuses what the next load would refuse."""

    def _preflight(self, document):
        from llm_rosetta_gateway.app.admin_catalogue import GatewayCatalogue

        return GatewayCatalogue().provider_groups_preflight_error(document, None)

    def test_a_valid_group_passes(self):
        assert self._preflight(_argo_document()) is None

    def test_a_mixed_keyless_and_credentialed_group_is_refused(self):
        document = {
            "provider_groups": {
                "g": {
                    "channels": {
                        "credentialed": {
                            "shim": "openai--chat_completions",
                            "base_url": "https://api.openai.com/v1",
                        },
                        "keyless": {"shim": "antigravity--acp"},
                    },
                }
            }
        }

        message = self._preflight(document)

        assert message is not None
        assert "keyless" in message
