"""Tests for the provider shim layer."""

from __future__ import annotations

import json

import pytest
from pathlib import Path

from llm_rosetta.contracts.shim import ConnectionConfig, ProviderShim, ToolsConfig
from llm_rosetta.shims.provider_shim import (
    _reset_registry,
    get_shim,
    list_shims,
    register_shim,
    resolve_model_type,
    unregister_shim,
)
from llm_rosetta.contracts.resolver import resolve_format
from _moved_vendors import load_providers_with_moved
from llm_rosetta.shims import builtin as builtins_pkg
from llm_rosetta.shims._loader import _load_single_provider
from llm_rosetta.shims._loader import get_model_list_transform
from llm_rosetta.shims._loader import _parse_request_constraints


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_registry():
    """Isolate each test from the global shim registry.

    Saves the current registry state, clears it for the test, and
    restores the original entries afterward so other test modules
    that depend on built-in shims are not affected by test ordering.
    """
    from llm_rosetta.shims.provider_shim import _SHIM_REGISTRY

    saved = dict(_SHIM_REGISTRY)
    _reset_registry()
    yield
    _reset_registry()
    _SHIM_REGISTRY.update(saved)


# ---------------------------------------------------------------------------
# ProviderShim
# ---------------------------------------------------------------------------


class TestProviderShim:
    def test_creation_minimal(self):
        s = ProviderShim(name="test", format="chat_completions")
        assert s.name == "test"
        assert s.format == "chat_completions"
        assert s.format == "chat_completions"
        assert s.model_type == "llm"
        assert s.connection.base_url is None
        assert s.connection.api_key_env is None
        assert s.logo is None

    def test_creation_full(self):
        s = ProviderShim(
            name="openai",
            format="chat_completions",
            connection=ConnectionConfig(
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
            ),
            logo="https://example.com/openai.svg",
        )
        assert s.connection.base_url == "https://api.openai.com/v1"
        assert s.logo == "https://example.com/openai.svg"

    def test_frozen(self):
        s = ProviderShim(name="test", format="chat_completions")
        with pytest.raises(AttributeError):
            s.name = "other"  # type: ignore


# ---------------------------------------------------------------------------
# Grouped config objects
# ---------------------------------------------------------------------------


class TestGroupedConfig:
    """Test ConnectionConfig / ToolsConfig grouped fields."""

    def test_grouped_construction(self):
        from llm_rosetta.contracts.shim import ConnectionConfig, ToolsConfig

        s = ProviderShim(
            name="test",
            format="chat_completions",
            connection=ConnectionConfig(
                base_url="https://example.com",
                api_key_env="TEST_KEY",
                models_path="/v1/models",
                model_id_field="internal_id",
            ),
            tools=ToolsConfig(
                custom_tools=True,
                max_description_length=512,
                search_mode="native",
                multimodal_result=True,
            ),
        )
        assert s.connection.base_url == "https://example.com"
        assert s.connection.api_key_env == "TEST_KEY"
        assert s.connection.models_path == "/v1/models"
        assert s.connection.model_id_field == "internal_id"
        assert s.tools.custom_tools is True
        assert s.tools.max_description_length == 512
        assert s.tools.search_mode == "native"
        assert s.tools.multimodal_result is True

    @pytest.mark.parametrize(
        ("kwarg", "value", "replacement"),
        [
            ("base", "chat_completions", "format"),
            ("from_transforms", (), "pre_ir_transforms"),
            ("to_transforms", (), "post_ir_transforms"),
            ("default_base_url", "https://a.com", "ConnectionConfig(base_url"),
            ("default_api_key_env", "K", "ConnectionConfig(api_key_env"),
            ("models_path", "/models", "ConnectionConfig(models_path"),
            ("default_path", "/chat", "ConnectionConfig(default_path"),
            ("model_id_field", "id", "ConnectionConfig(model_id_field"),
            ("supports_custom_tools", True, "ToolsConfig(custom_tools"),
            ("max_tool_description_length", 1, "ToolsConfig(max_description_length"),
            ("tool_search_mode", "native", "ToolsConfig(search_mode"),
            ("multimodal_tool_result", True, "ToolsConfig(multimodal_result"),
        ],
    )
    def test_removed_kwargs_name_their_replacement(self, kwarg, value, replacement):
        """A keyword removed in 0.14.0 raises TypeError naming what replaced it."""
        with pytest.raises(TypeError, match="removed in 0.14.0") as exc:
            ProviderShim(name="test", format="chat_completions", **{kwarg: value})
        assert kwarg in str(exc.value)
        assert replacement in str(exc.value)

    def test_removed_kwargs_are_all_listed_in_one_message(self):
        with pytest.raises(TypeError) as exc:
            ProviderShim(
                name="test",
                format="chat_completions",
                from_transforms=(),
                default_base_url="https://a.com",
            )
        message = str(exc.value)
        assert "from_transforms" in message and "default_base_url" in message

    def test_removed_properties_are_gone(self):
        s = ProviderShim(name="test", format="chat_completions")
        for gone in (
            "from_transforms",
            "to_transforms",
            "default_base_url",
            "default_api_key_env",
            "models_path",
            "model_id_field",
            "supports_custom_tools",
            "tool_search_mode",
            "multimodal_tool_result",
        ):
            assert not hasattr(s, gone), gone

    @pytest.mark.parametrize(
        ("removed", "replacement"),
        [
            ("base", "format"),
            ("default_path", "connection.default_path"),
            ("max_tool_description_length", "tools.max_description_length"),
        ],
    )
    def test_removed_read_only_aliases_name_their_replacement(
        self, removed, replacement
    ):
        """The three read-only aliases were removed in 0.14.0 (#919)."""
        s = ProviderShim(
            name="test",
            format="chat_completions",
            connection=ConnectionConfig(default_path="/chat"),
            tools=ToolsConfig(max_description_length=256),
        )
        with pytest.raises(AttributeError) as info:
            getattr(s, removed)
        assert str(info.value) == (
            f"ProviderShim.{removed} was removed in 0.14.0; read {replacement}"
        )
        assert not hasattr(s, removed)
        assert s.format == "chat_completions"
        assert s.connection.default_path == "/chat"
        assert s.tools.max_description_length == 256

    def test_an_unknown_attribute_is_a_plain_attribute_error(self):
        s = ProviderShim(name="test", format="chat_completions")
        with pytest.raises(AttributeError, match="has no attribute 'nope'"):
            getattr(s, "nope")

    def test_defaults_when_no_fields(self):
        s = ProviderShim(name="test", format="chat_completions")
        assert s.connection.base_url is None
        assert s.connection.api_key_env is None
        assert s.connection.session_header is None
        assert s.tools.custom_tools is False
        assert s.tools.max_description_length is None
        assert s.tools.search_mode == "disabled"
        assert s.tools.multimodal_result is None

    def test_builtin_shims_use_grouped(self):

        load_providers_with_moved()

        openai = get_shim("openai--chat_completions")
        assert openai is not None
        assert openai.connection.base_url == "https://api.openai.com/v1"
        assert openai.connection.api_key_env == "OPENAI_API_KEY"
        assert openai.tools.custom_tools is True
        assert openai.tools.max_description_length == 1024

        ds = get_shim("deepseek--chat_completions")
        assert ds is not None
        assert ds.connection.base_url == "https://api.deepseek.com"
        assert ds.tools.custom_tools is False

        # session_header is parsed from the shim's connection block.
        oc = get_shim("opencode--chat_completions")
        assert oc is not None
        assert oc.connection.session_header == "x-opencode-session"
        assert oc.connection.api_key_env == "OPENCODE_API_KEY"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_register_and_get(self):
        s = ProviderShim(name="test-provider", format="chat_completions")
        register_shim(s)
        assert get_shim("test-provider") is s

    def test_get_nonexistent(self):
        assert get_shim("nonexistent") is None

    def test_register_replaces(self):
        s1 = ProviderShim(name="test", format="chat_completions")
        s2 = ProviderShim(name="test", format="messages")
        register_shim(s1)
        register_shim(s2)
        result = get_shim("test")
        assert result is not None
        assert result.format == "messages"

    def test_unregister(self):
        s = ProviderShim(name="test", format="chat_completions")
        register_shim(s)
        removed = unregister_shim("test")
        assert removed is s
        assert get_shim("test") is None

    def test_unregister_nonexistent(self):
        assert unregister_shim("nonexistent") is None

    def test_list_shims(self):
        s1 = ProviderShim(name="a", format="chat_completions")
        s2 = ProviderShim(name="b", format="messages")
        register_shim(s1)
        register_shim(s2)
        shims = list_shims()
        assert len(shims) == 2
        names = {s.name for s in shims}
        assert names == {"a", "b"}

    def test_list_shims_empty(self):
        assert list_shims() == []


# ---------------------------------------------------------------------------
# resolve_format / resolve_model_type
# ---------------------------------------------------------------------------


class TestResolveFormat:
    def test_base_type_passthrough(self):
        assert resolve_format("chat_completions") == "chat_completions"
        assert resolve_format("messages") == "messages"
        assert resolve_format("google_generate") == "google_generate"
        assert resolve_format("open_responses") == "open_responses"

    def test_retired_spellings_are_not_translated(self):
        """A retired name is returned as given, not resolved to its shim."""
        register_shim(
            ProviderShim(name="openai--open_responses", format="open_responses")
        )
        assert resolve_format("openai--open_responses") == "open_responses"
        assert resolve_format("openai-responses") == "openai-responses"
        assert resolve_format("anthropic") == "anthropic"

    def test_shim_name_resolves(self):
        register_shim(
            ProviderShim(name="deepseek--chat_completions", format="chat_completions")
        )
        assert resolve_format("deepseek--chat_completions") == "chat_completions"

    def test_unknown_name_passthrough(self):
        assert resolve_format("unknown") == "unknown"


class TestResolveModelType:
    def test_shim_declares_its_category(self):
        register_shim(
            ProviderShim(
                name="vendor--embedding",
                format="openai",
                model_type="embeddings",
            )
        )
        assert resolve_model_type("vendor--embedding") == "embeddings"

    def test_chat_format_is_llm(self):
        assert resolve_model_type("chat_completions") == "llm"
        assert resolve_model_type("google_generate") == "llm"

    def test_retired_chat_spelling_is_not_a_category(self):
        assert resolve_model_type("google") is None

    def test_category_name_is_itself(self):
        for name in ("llm", "embeddings", "rerank", "decisions"):
            assert resolve_model_type(name) == name

    def test_the_retired_category_spelling_names_its_replacement(self):
        with pytest.raises(ValueError, match="'embeddings'"):
            resolve_model_type("embedding")
        with pytest.raises(ValueError, match="'decisions'"):
            resolve_model_type("decision")

    def test_ambiguous_non_chat_format_is_none(self):
        # `openai` is both a vendor and an embedding format; without a shim or
        # a caller-supplied category there is no answer.
        assert resolve_model_type("openai") is None

    def test_unknown_is_none(self):
        assert resolve_model_type("not-a-provider") is None


class TestRemovedDeprecatedSurface:
    """Issue 919 (P6): the deprecated shim, loader and tool-repair names are gone."""

    def test_resolve_base_is_gone(self):
        import llm_rosetta
        import llm_rosetta.shims
        import llm_rosetta.shims.provider_shim as provider_shim

        for module in (llm_rosetta, llm_rosetta.shims, provider_shim):
            assert not hasattr(module, "resolve_base")

    def test_the_shims_transforms_forwarder_is_gone(self):
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("llm_rosetta.shims.transforms")
        # The replacement the forwarder named keeps working.
        from llm_rosetta.contracts.transform import strip_fields

        assert callable(strip_fields)

    def test_the_unused_type_aliases_are_gone(self):
        import llm_rosetta.shims.provider_shim as provider_shim

        for name in (
            "EffortLevel",
            "DisabledStrategy",
            "ThinkingType",
            "UnsignedReasoningBlocks",
            "EffortMap",
            "EffortField",
        ):
            assert not hasattr(provider_shim, name), name

    def test_fix_orphaned_tool_calls_ir_is_gone(self):
        from llm_rosetta.converters.base import tools as base_tools
        from llm_rosetta.ir import tools as ir_tools
        from llm_rosetta.ir.tools import orphan_fix

        for module in (base_tools, ir_tools, orphan_fix):
            assert not hasattr(module, "fix_orphaned_tool_calls_ir")
            assert callable(module.normalize_tool_pairing)

    def test_the_google_interactions_function_aliases_are_gone(self):
        from llm_rosetta.converters.llm.google_interactions.tool_ops import (
            GoogleInteractionsToolOps,
        )

        assert not hasattr(GoogleInteractionsToolOps, "ir_function_call_to_p")
        assert not hasattr(GoogleInteractionsToolOps, "ir_function_result_to_p")
        assert callable(GoogleInteractionsToolOps.ir_tool_call_to_p)
        assert callable(GoogleInteractionsToolOps.ir_tool_result_to_p)


# ---------------------------------------------------------------------------
# Built-in shims (loaded from providers/ directory)
# ---------------------------------------------------------------------------


class TestBuiltinShims:
    @pytest.fixture(autouse=True)
    def _load_builtins(self):
        """Load provider shims from the YAML directory."""

        load_providers_with_moved()

    def test_official_providers_registered(self):
        for name in (
            "openai--chat_completions",
            "openai--open_responses",
            "anthropic--messages",
            "google--google_generate",
            "typesafe--systemone",
            "openai--openai_decisions",
        ):
            shim = get_shim(name)
            assert shim is not None, f"Built-in shim '{name}' not registered"

    def test_third_party_providers_registered(self):
        for name in (
            "deepseek--chat_completions",
            "deepseek--open_responses",
            "volcengine--chat_completions",
            "volcengine--open_responses",
            "openrouter--chat_completions",
            "openrouter--messages",
            "minimax--chat_completions",
            "minimax--messages",
        ):
            shim = get_shim(name)
            assert shim is not None, f"Built-in shim '{name}' not registered"

    def test_legacy_shim_names_no_longer_resolve(self):
        """Old shim names are not aliases (#919); the canonical ones resolve."""
        pairs = (
            ("openai", "openai--chat_completions"),
            ("anthropic", "anthropic--messages"),
        )
        for legacy, canonical in pairs:
            assert get_shim(legacy) is None
            assert get_shim(canonical) is not None

    def test_openai_base_type(self):
        shim = get_shim("openai--chat_completions")
        assert shim is not None
        assert shim.format == "chat_completions"

    def test_deepseek_base_type(self):
        shim = get_shim("deepseek--chat_completions")
        assert shim is not None
        assert shim.format == "chat_completions"

    def test_deepseek_declares_reasoning_replay(self):
        """The thinking-mode requirement is a capability, not a transform.

        It used to ride on ``backfill_reasoning_content()`` in this shim's
        ``post_ir_transforms`` (#948).  That covered one vendor only, so the
        same model served through another endpoint failed (#1143).  The
        declaration now lives on the model capability and is enforced by the
        pipeline pass.
        """
        shim = get_shim("deepseek--chat_completions")
        assert shim is not None
        assert shim.reasoning is not None
        assert shim.reasoning.replay_missing == "fill_empty"
        assert not any(
            "backfill_reasoning_content" in repr(t) for t in shim.post_ir_transforms
        )

    def test_opencode_declares_replay_for_the_deepseek_family(self):
        """A vendor shim declares the requirement for a model family.

        OpenCode fronts DeepSeek alongside Claude, GPT and Gemini.  Only the
        DeepSeek thinking models need the replay field, and they are the ones
        that produced the production 400s (#1143).  The override is keyed by
        the ``deepseek-*`` family so a new snapshot is covered without editing
        the shim; the provider-level cap must stay equal to the Chat
        Completions base default so the other models' effort ladder is
        unchanged.
        """
        from llm_rosetta.contracts.resolver import match_model_reasoning

        shim = get_shim("opencode--chat_completions")
        assert shim is not None
        assert shim.reasoning is not None
        assert shim.reasoning.replay_missing == "as_is"
        assert shim.reasoning.effort_field == "reasoning_effort"
        assert shim.reasoning.effort_range == ("minimal", "high")

        assert shim.model_reasoning is not None
        assert "deepseek*" in shim.model_reasoning
        for model in (
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash-free",
            "deepseek-v9",
            "deepseek/deepseek-v3",
        ):
            override = match_model_reasoning(shim, model)
            assert override is not None, model
            assert override.replay_missing == "fill_empty", model
            # The override inherits the provider-level fields it does not set.
            assert override.effort_range == ("minimal", "high"), model
        for model in ("claude-sonnet-4", "gpt-5.6", "gemini-3.5-flash"):
            assert match_model_reasoning(shim, model) is None, model

    def test_deepseek_responses_base_type(self):
        shim = get_shim("deepseek--open_responses")
        assert shim is not None
        assert shim.format == "open_responses"

    def test_anthropic_base_type(self):
        shim = get_shim("anthropic--messages")
        assert shim is not None
        assert shim.format == "messages"

    def test_signature_requiring_messages_shims_preserve_unsigned_blocks(self):
        """Anthropic rejects a thinking block without a signature (#954).

        Probed live 2026-10-13: anthropic, openrouter and the opencode Messages
        lane all answer 400 for a history carrying an unsigned thinking block,
        so all three withhold it.  MiniMax's lane accepts one, which is why it
        keeps the default and the block stays on the wire.
        """
        for name in (
            "anthropic--messages",
            "openrouter--messages",
            "opencode--messages",
        ):
            shim = get_shim(name)
            assert shim is not None, name
            assert shim.reasoning is not None, name
            assert shim.reasoning.unsigned_blocks == "preserve", name

        minimax = get_shim("minimax--messages")
        assert minimax is not None
        assert minimax.reasoning is not None
        assert minimax.reasoning.unsigned_blocks == "as_is"

    def test_messages_shims_keep_the_base_reasoning_cap_fields(self):
        """A partial ``reasoning:`` section resets the fields it omits (#954).

        A provider with no section falls back to the Messages base cap, but once
        a section exists the omitted fields come from the loader's hard-coded
        defaults instead — ``effort_field`` becomes the flat
        ``reasoning_effort``, which is not an Anthropic Messages field, and the
        effort value stops being clamped.  These lanes only mean to add the
        unsigned policy, so they spell the base fields out; this pins them to
        the cap they would otherwise have inherited.
        """
        from llm_rosetta.converters.base.helpers.reasoning import _DEFAULT_ANTHROPIC

        # The lane that gained a section where there was none: every field must
        # land back on the base cap.
        for name, unsigned in {
            "opencode--messages": "preserve",
        }.items():
            shim = get_shim(name)
            assert shim is not None, name
            cap = shim.reasoning
            assert cap is not None, name
            assert cap.thinking_modes == _DEFAULT_ANTHROPIC.thinking_modes, name
            assert cap.effort_field == _DEFAULT_ANTHROPIC.effort_field, name
            assert cap.effort_range == _DEFAULT_ANTHROPIC.effort_range, name
            assert cap.visibility_modes is None, name
            assert cap.unsigned_blocks == unsigned, name

        # MiniMax's Messages lane has no effort control at all — its
        # compatibility layer documents no effort parameter and `none` is what
        # keeps the field off the wire (#757, #961).  Its own thinking modes are
        # deliberate.
        minimax = get_shim("minimax--messages")
        assert minimax is not None
        cap = minimax.reasoning
        assert cap is not None
        assert cap.thinking_modes == {
            "auto": "adaptive",
            "enabled": "adaptive",
            "disabled": "disabled",
        }
        assert cap.effort_field == "none"
        assert cap.effort_range is None
        assert cap.unsigned_blocks == "as_is"

    def test_partial_reasoning_sections_do_not_lose_the_effort_field(self):
        """An omitted ``effort_field`` must fall back to the base cap (#954).

        A ``reasoning:`` section that leaves ``effort_field`` out gets the
        loader's hard-coded default rather than the base cap for that format,
        which silently produced a flat ``reasoning_effort`` on Anthropic
        Messages lanes — a field those endpoints ignore instead of rejecting, so
        nothing failed loudly.  Naming the lanes we know about would miss the
        next one, so this walks every shim YAML that carries a section.

        The walk deliberately stops at ``effort_field``, the field whose loss is
        silent.  ``effort_range`` is per lane instead: some shims document their
        omission in place ("effort_range not set = full IR ladder"), while
        others declare their own range, so a blanket assertion over that field
        would encode an opinion rather than a rule.
        """
        from llm_rosetta._vendor.yaml import load as yaml_load
        from llm_rosetta.converters.base.helpers.reasoning import (
            DEFAULT_REASONING_CAPS,
        )

        root = (
            Path(__file__).resolve().parents[1]
            / "packages"
            / "llm-rosetta"
            / "src"
            / "llm_rosetta"
            / "shims"
            / "providers"
        )
        from _moved_vendors import MOVED_VENDORS_DIR

        checked = 0
        # Chat leaves sit one model-type level deeper than the non-chat ones.
        # The frozen moved vendors (#1660) are walked too: they carry most of
        # the sections this rule is about.
        paths = [
            path
            for base in (root, MOVED_VENDORS_DIR)
            for pattern in ("*/*/provider.yaml", "*/*/*/provider.yaml")
            for path in sorted(base.glob(pattern))
        ]
        for path in paths:
            data = yaml_load(path.read_text())
            section = data.get("reasoning")
            if not section or "effort_field" in section:
                continue
            base_cap = DEFAULT_REASONING_CAPS.get(data.get("format", data.get("base")))
            if base_cap is None:
                continue  # a base type with no default cap to inherit
            shim = get_shim(data["name"])
            assert shim is not None, path
            assert shim.reasoning is not None, path
            assert shim.reasoning.effort_field == base_cap.effort_field, path
            checked += 1
        assert checked >= 1, "walk found no inheriting section — glob or layout changed"

    def test_effort_ranges_match_the_documented_ladders(self):
        """Each lane declares the ladder its own server accepts (#961).

        MiniMax's Chat lane answers 400 for an unlisted value while accepting
        the documented low…max set.
        """

        def cap(name):
            shim = get_shim(name)
            assert shim is not None, name
            assert shim.reasoning is not None, name
            return shim.reasoning

        minimax_chat = cap("minimax--chat_completions")
        assert minimax_chat.effort_field == "reasoning_effort"
        assert minimax_chat.effort_range == ("low", "max")

    def test_google_base_type(self):
        shim = get_shim("google--google_generate")
        assert shim is not None
        assert shim.format == "google_generate"

    def test_max_tool_description_length_loaded_from_yaml(self):
        """The YAML threshold must reach the shim object.

        Regression: the field existed on ProviderShim and was consumed by
        the route resolver, but the YAML loader never read the key, so the
        declared value was silently dropped and relocation never fired.
        """
        for name in ("openai--chat_completions",):
            shim = get_shim(name)
            assert shim is not None
            assert shim.tools.max_description_length == 1024, (
                f"{name} should load max_tool_description_length from YAML"
            )

    def test_max_tool_description_length_absent_stays_none(self):
        shim = get_shim("anthropic--messages")
        assert shim is not None
        assert shim.tools.max_description_length is None


# ---------------------------------------------------------------------------
# Responses profile traits (#899)
# ---------------------------------------------------------------------------


class TestResponsesProfileTraits:
    """OpenAI-profile traits must match what the upstream actually does.

    ``open_responses`` is the vendor-neutral base; the OpenAI profile is
    opt-in through ``response_id_prefix``, ``store_default`` and
    ``preserve_fields``.  #909's collapse added the OpenAI block to every
    Responses shim wholesale, so these tests pin the values that were verified
    against the live endpoint (see #899).
    """

    @pytest.fixture(autouse=True)
    def _load_builtins(self):

        load_providers_with_moved()

    def test_openai_declares_the_full_profile(self):
        """The reference profile: ``resp_`` ids and server-side storage."""
        shim = get_shim("openai--open_responses")
        assert shim is not None
        assert shim.response_id_prefix == "resp_"
        assert shim.store_default is True
        assert set(shim.preserve_fields) >= {"billing", "tool_usage"}

    def test_deepseek_declares_no_profile_traits(self):
        """DeepSeek ignores ``store: true`` and returns a bare UUID id."""
        shim = get_shim("deepseek--open_responses")
        assert shim is not None
        assert shim.response_id_prefix == ""
        assert shim.store_default is None
        assert shim.preserve_fields == ()

    def test_opencode_declares_no_profile_traits(self):
        """OpenCode's Responses surface differs per routed model."""
        shim = get_shim("opencode--open_responses")
        assert shim is not None
        assert shim.response_id_prefix == ""
        assert shim.store_default is None
        assert shim.preserve_fields == ()

    def test_volcengine_keeps_store_and_gains_prefix(self):
        """ARK is the one non-OpenAI shim where ``store_default: true`` holds.

        Removing ``store_default`` from every shim would be wrong here: ARK
        defaults to server-side storage and honors ``store: false`` when sent.
        """
        shim = get_shim("volcengine--open_responses")
        assert shim is not None
        assert shim.response_id_prefix == "resp_"
        assert shim.store_default is True
        assert shim.preserve_fields == ()

    def test_openrouter_declares_no_profile_traits(self):
        """OpenRouter rejects ``store: true`` outright with HTTP 400."""
        shim = get_shim("openrouter--open_responses")
        assert shim is not None
        assert shim.response_id_prefix == ""
        assert shim.store_default is None
        assert shim.preserve_fields == ()


class TestResponsesProfileTraitsBehavior:
    """The shim traits must reach the converter's output, not just the registry.

    ``shim -> pipeline ``ctx.options`` -> converter defaults`` is the indirect
    layer #909 introduced, so a trait can be read correctly from the YAML and
    still fail to change anything.  These tests go through the pipeline.
    """

    @pytest.fixture(autouse=True)
    def _load_builtins(self):

        load_providers_with_moved()

    _REQUEST = {"model": "gpt-4o-mini", "input": "hi"}
    _UPSTREAM = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    def _convert_response(self, source: str) -> dict:
        from llm_rosetta.pipeline import ConversionPipeline

        pipeline = ConversionPipeline(source, "chat_completions")
        pipeline.convert_request(dict(self._REQUEST))
        return pipeline.convert_response(dict(self._UPSTREAM))

    def test_deepseek_response_omits_store(self):
        """DeepSeek is stateless, so no response may claim server-side storage."""
        result = self._convert_response("deepseek--open_responses")
        assert result["object"] == "response"
        assert "store" not in result

    def test_bare_open_responses_omits_store(self):
        result = self._convert_response("open_responses")
        assert "store" not in result

    def test_openai_profile_still_forces_store(self):
        """The removal must not have taken the OpenAI profile with it."""
        result = self._convert_response("openai--open_responses")
        assert result["store"] is True

    def test_volcengine_response_forces_store(self):
        """ARK defaults to server-side storage, so it keeps the default too."""
        result = self._convert_response("volcengine--open_responses")
        assert result["store"] is True

    def test_deepseek_converter_options_are_spec_level(self):
        """A DeepSeek context contributes no OpenAI profile to the converter."""
        from llm_rosetta.ir.context import ConversionContext
        from llm_rosetta.converters.llm.open_responses import OpenResponsesConverter

        shim = get_shim("deepseek--open_responses")
        assert shim is not None

        ctx = ConversionContext()
        ctx.options["preserve_fields"] = shim.preserve_fields
        ctx.options["store_default"] = shim.store_default

        converter = OpenResponsesConverter()
        assert (
            converter._get_preserve_fields(ctx)
            == OpenResponsesConverter._PRESERVE_FIELDS
        )
        assert "store" not in converter._get_required_defaults(ctx)


# ---------------------------------------------------------------------------
# Integration: shim → converter
# ---------------------------------------------------------------------------


class TestShimConverterIntegration:
    @pytest.fixture(autouse=True)
    def _load_builtins(self):

        load_providers_with_moved()

    def test_deepseek_resolves_to_openai_chat_converter(self):
        from llm_rosetta import get_converter_for_provider
        from llm_rosetta.converters import ChatCompletionsConverter

        converter = get_converter_for_provider("deepseek--chat_completions")
        assert isinstance(converter, ChatCompletionsConverter)

    def test_deepseek_responses_resolves_to_responses_converter(self):
        from llm_rosetta import get_converter_for_provider
        from llm_rosetta.converters import OpenResponsesConverter

        converter = get_converter_for_provider("deepseek--open_responses")
        assert isinstance(converter, OpenResponsesConverter)

    def test_openai_responses_resolves_to_responses_converter(self):
        from llm_rosetta import get_converter_for_provider
        from llm_rosetta.converters import OpenResponsesConverter

        converter = get_converter_for_provider("openai--open_responses")
        assert isinstance(converter, OpenResponsesConverter)

    def test_volcengine_resolves_to_openai_chat_converter(self):
        from llm_rosetta import get_converter_for_provider
        from llm_rosetta.converters import ChatCompletionsConverter

        converter = get_converter_for_provider("volcengine--chat_completions")
        assert isinstance(converter, ChatCompletionsConverter)

    def test_base_types_still_work(self):
        from llm_rosetta import get_converter_for_provider
        from llm_rosetta.converters import (
            MessagesConverter,
            GoogleGenerateConverter,
            ChatCompletionsConverter,
        )

        assert isinstance(
            get_converter_for_provider("chat_completions"), ChatCompletionsConverter
        )
        assert isinstance(get_converter_for_provider("messages"), MessagesConverter)
        assert isinstance(
            get_converter_for_provider("google_generate"), GoogleGenerateConverter
        )

    def test_unknown_provider_raises(self):
        from llm_rosetta import get_converter_for_provider

        with pytest.raises(ValueError, match="Unsupported provider"):
            get_converter_for_provider("totally_unknown")


# ---------------------------------------------------------------------------
# Grouped provider directories (e.g. openai/chat_completions/)
# ---------------------------------------------------------------------------


class TestGroupedProviders:
    @pytest.fixture(autouse=True)
    def _load_builtins(self):
        """Load provider shims from the YAML directory."""

        load_providers_with_moved()

    def test_grouped_providers_registered(self):
        """Shims under a group folder register with their YAML name."""
        for name in ("openai--chat_completions", "openai--open_responses"):
            shim = get_shim(name)
            assert shim is not None, f"Grouped shim '{name}' not registered"

    def test_grouped_provider_base_types(self):
        """Grouped shims resolve to the correct base converter."""
        chat = get_shim("openai--chat_completions")
        responses = get_shim("openai--open_responses")
        assert chat is not None and chat.format == "chat_completions"
        assert responses is not None and responses.format == "open_responses"

    def test_grouped_provider_transforms_loaded(self):
        """Grouped shims have their transforms.py imported."""
        ds = get_shim("deepseek--chat_completions")
        assert ds is not None
        assert len(ds.post_ir_transforms) > 0

    def test_grouped_provider_reasoning_configs_loaded(self):
        """Grouped shims load reasoning capability configs."""
        chat = get_shim("openai--chat_completions")
        responses = get_shim("openai--open_responses")
        assert chat is not None and chat.reasoning is not None
        assert responses is not None and responses.reasoning is not None
        assert chat.reasoning.effort_field == "reasoning_effort"
        assert chat.reasoning.effort_range == ("minimal", "max")
        assert responses.reasoning.effort_field == "reasoning.effort"
        assert responses.reasoning.effort_range == ("minimal", "max")

    def test_moved_and_builtin_shims_coexist(self):
        """The frozen moved-vendor shims and the built-in ones coexist."""
        flat_names = (
            "moonshot--chat_completions",
            "qwen--chat_completions",
            "xai--chat_completions",
            "zhipu--chat_completions",
        )
        grouped_names = (
            "openai--chat_completions",
            "openai--open_responses",
            "deepseek--chat_completions",
            "deepseek--open_responses",
            "openrouter--chat_completions",
        )
        for name in (*flat_names, *grouped_names):
            assert get_shim(name) is not None, f"Shim '{name}' not found"


# ---------------------------------------------------------------------------
# multimodal_tool_result capability plumbing
# ---------------------------------------------------------------------------


class TestMultimodalToolResultCapability:
    def test_shim_default_is_none(self):
        s = ProviderShim(name="test", format="chat_completions")
        assert s.tools.multimodal_result is None

    def test_shim_explicit_true(self):
        s = ProviderShim(
            name="test",
            format="chat_completions",
            tools=ToolsConfig(multimodal_result=True),
        )
        assert s.tools.multimodal_result is True

    def test_shim_explicit_false(self):
        s = ProviderShim(
            name="test",
            format="messages",
            tools=ToolsConfig(multimodal_result=False),
        )
        assert s.tools.multimodal_result is False

    def test_convert_wires_shim_override_into_context(self):
        """convert() sets ctx.options['multimodal_tool_result'] from target shim."""
        from unittest.mock import patch
        from typing import Any

        from llm_rosetta import convert
        from llm_rosetta.ir.context import ConversionContext

        register_shim(
            ProviderShim(
                name="mm-target",
                format="chat_completions",
                tools=ToolsConfig(multimodal_result=True),
            )
        )
        register_shim(ProviderShim(name="mm-source", format="messages"))

        captured_ctx: list[Any] = []

        from llm_rosetta.converters.llm.chat_completions.converter import (
            ChatCompletionsConverter,
        )

        orig_req_to = ChatCompletionsConverter.request_to_provider

        def capture_ctx(
            self: Any, ir_request: Any, *, context: Any = None, **kwargs: Any
        ) -> Any:
            captured_ctx.append(context)
            return orig_req_to(self, ir_request, context=context, **kwargs)

        with patch.object(ChatCompletionsConverter, "request_to_provider", capture_ctx):
            body = {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]}
                ],
                "model": "test",
                "max_tokens": 100,
            }
            convert(body, "mm-target", source_provider="mm-source")

        assert len(captured_ctx) == 1
        ctx: ConversionContext = captured_ctx[0]
        assert ctx.options.get("multimodal_tool_result") is True

    def test_convert_no_override_when_shim_is_none(self):
        """convert() does not set multimodal_tool_result when shim field is None."""
        from unittest.mock import patch
        from typing import Any

        from llm_rosetta import convert

        register_shim(ProviderShim(name="plain-target", format="chat_completions"))
        register_shim(ProviderShim(name="plain-source", format="messages"))

        captured_ctx: list[Any] = []

        from llm_rosetta.converters.llm.chat_completions.converter import (
            ChatCompletionsConverter,
        )

        orig_req_to = ChatCompletionsConverter.request_to_provider

        def capture_ctx(
            self: Any, ir_request: Any, *, context: Any = None, **kwargs: Any
        ) -> Any:
            captured_ctx.append(context)
            return orig_req_to(self, ir_request, context=context, **kwargs)

        with patch.object(ChatCompletionsConverter, "request_to_provider", capture_ctx):
            body = {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]}
                ],
                "model": "test",
                "max_tokens": 100,
            }
            convert(body, "plain-target", source_provider="plain-source")

        assert len(captured_ctx) == 1
        assert "multimodal_tool_result" not in captured_ctx[0].options

    def test_pipeline_wires_shim_override_into_context(self):
        """ConversionPipeline sets ctx.options from target shim."""
        from llm_rosetta.pipeline import ConversionPipeline

        register_shim(
            ProviderShim(
                name="pipe-target",
                format="chat_completions",
                tools=ToolsConfig(multimodal_result=True),
            )
        )

        pipeline = ConversionPipeline(
            source_provider="messages",
            target_provider="chat_completions",
            shim="pipe-target",
        )
        body = {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "model": "test",
            "max_tokens": 100,
        }
        pipeline.convert_request(body)
        assert pipeline.context.options.get("multimodal_tool_result") is True

    def test_pipeline_e2e_multimodal_tool_result_preserved(self):
        """End-to-end: shim + pipeline + multimodal tool result content preserved."""

        from llm_rosetta.pipeline import ConversionPipeline

        register_shim(
            ProviderShim(
                name="mm-chat",
                format="chat_completions",
                tools=ToolsConfig(multimodal_result=True),
            )
        )

        pipeline = ConversionPipeline(
            source_provider="messages",
            target_provider="chat_completions",
            shim="mm-chat",
        )
        body = {
            "model": "test",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "take screenshot"}],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_ss",
                            "name": "screenshot",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_ss",
                            "content": [
                                {"type": "text", "text": "captured"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "iVBOR",
                                    },
                                },
                            ],
                        }
                    ],
                },
            ],
        }
        result = pipeline.convert_request(body)

        tool_msgs = [m for m in result["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        content = tool_msgs[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 2
        types = [c["type"] for c in content]
        assert "text" in types
        assert "image_url" in types

        # No synthetic user message injected
        user_msgs = [m for m in result["messages"] if m.get("role") == "user"]
        assert len(user_msgs) == 1


# ---------------------------------------------------------------------------
# Guard: every ProviderShim dataclass field must be covered by the YAML loader
# ---------------------------------------------------------------------------


class TestShimLoaderFieldCoverage:
    """Ensure _load_single_provider passes every ProviderShim field.

    The YAML loader constructs ProviderShim with explicit kwargs.  If a
    new field is added to the dataclass but not to the loader, the YAML
    value is silently dropped and the field falls back to its default.
    This test catches that class of bug at CI time.
    """

    # Fields populated by _load_transforms(), not from YAML keys.
    _TRANSFORM_FIELDS = {"pre_ir_transforms", "post_ir_transforms", "ir_transforms"}

    # Fields derived from cfg["reasoning"] via _parse_reasoning_cap().
    _PARSED_FIELDS = {"reasoning", "model_reasoning"}

    # Fields constructed as grouped config objects (ConnectionConfig,
    # ToolsConfig) — passed as kwargs but built from YAML sub-blocks.
    _GROUPED_FIELDS = {"connection", "tools"}

    # If you add a derived/computed field to ProviderShim, add it here
    # to suppress the guard (it won't have a cfg.get() in the loader).
    _SPECIAL_FIELDS = _TRANSFORM_FIELDS | _PARSED_FIELDS | _GROUPED_FIELDS

    def test_all_dataclass_fields_present_in_loader(self):
        import ast
        import dataclasses
        import inspect

        dc_fields = {f.name for f in dataclasses.fields(ProviderShim)}

        source = inspect.getsource(_load_single_provider)
        # dedent so ast.parse doesn't choke on indented function body
        import textwrap

        source = textwrap.dedent(source)
        tree = ast.parse(source)

        loader_kwargs: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_provider_shim_call = (
                isinstance(func, ast.Name) and func.id == "ProviderShim"
            ) or (isinstance(func, ast.Attribute) and func.attr == "ProviderShim")
            if not is_provider_shim_call:
                continue
            for kw in node.keywords:
                if kw.arg is not None:
                    loader_kwargs.add(kw.arg)

        assert loader_kwargs, (
            "_load_single_provider no longer contains a ProviderShim(...) call — "
            "update this test if the loader was restructured"
        )

        expected = dc_fields - self._SPECIAL_FIELDS
        missing = expected - loader_kwargs
        assert not missing, (
            f"ProviderShim field(s) {missing} not loaded in "
            f"_load_single_provider(). Add cfg.get(...) for each, "
            f"or add to _SPECIAL_FIELDS if handled elsewhere."
        )

    def test_special_fields_still_exist_in_dataclass(self):
        """Prevent _SPECIAL_FIELDS from drifting — every entry must
        still be a real ProviderShim field."""
        import dataclasses

        dc_fields = {f.name for f in dataclasses.fields(ProviderShim)}
        stale = self._SPECIAL_FIELDS - dc_fields
        assert not stale, (
            f"_SPECIAL_FIELDS lists {stale} which no longer exist "
            f"in ProviderShim — remove them."
        )


class TestFreeSourceShim:
    """The Kilo shim declares keyless + free_source, a group title, and a logo."""

    @pytest.fixture(autouse=True)
    def _load_builtins(self):

        load_providers_with_moved()

    def test_connection_config_keyless_flag(self):
        from llm_rosetta.contracts.shim import ConnectionConfig

        assert ConnectionConfig().keyless is False
        assert ConnectionConfig(keyless=True).keyless is True

    def test_kilo_shim_is_the_paid_lane(self):
        """The keyless free pool is a separate, externally published shim.

        Keeping them apart is what lets this leaf demand a credential: a
        provider on it without a key is refused rather than sent upstream
        unauthenticated.
        """
        shim = get_shim("kilo--chat_completions")

        assert shim is not None
        assert shim.format == "chat_completions"
        assert shim.free_source is False
        assert shim.connection.keyless is False
        assert shim.connection.api_key_env == "KILO_API_KEY"
        assert shim.connection.models_path == "/models"
        # The brand is the group title; the shim's own row label is unset, so
        # the picker shows it as the bare base format under "Kilo".
        assert shim.group_label == "Kilo"
        assert shim.group is None
        assert shim.display_name is None
        assert shim.logo is not None
        # No model-list filter: a paid account sees the whole catalogue.

        assert get_model_list_transform("kilo--chat_completions") is None

    def test_default_shim_is_not_free_source(self):
        shim = get_shim("openrouter--chat_completions")

        assert shim is not None
        assert shim.free_source is False
        assert shim.connection.keyless is False
        assert shim.display_name is None


class TestToolGroupsShimDeclarations:
    """Which shipping shims carry a client's tool container, and which fold it in."""

    #: Upstreams measured to accept ``{"type": "namespace", ...}``.  The split
    #: is a per-upstream fact, not a property of the base format: the Responses
    #: family is the only one with the construct, yet the neutral base declares
    #: none and a proxy may still flatten it.
    PASS_THROUGH = (
        "openai--open_responses",
        "openrouter--open_responses",
        "deepseek--open_responses",
        "volcengine--open_responses",
        "chatgpt--open_responses",
    )

    #: Targets that get the flat list.  ``open_responses`` is the vendor-neutral
    #: base, which has no grouping concept at all; ``opencode--open_responses``
    #: could not be measured (403 without a Go subscription, 402 without a Zen
    #: balance), so it keeps the flat list until someone probes it; everything
    #: outside the Responses family has no slot for a container.
    FLATTEN = (
        "open_responses",
        "opencode--open_responses",
        # MiniMax's Responses endpoint documents function tools only
        # (https://platform.minimax.io/docs/api-reference/responses-create.md);
        # no key was available to probe a namespace container, so it flattens.
        "minimax--open_responses",
        "chat_completions",
        "messages",
        "google_generate",
    )

    @pytest.fixture(autouse=True)
    def _load_builtins(self):

        load_providers_with_moved()

    @pytest.mark.parametrize("shim_name", PASS_THROUGH)
    def test_a_carrying_shim_declares_tool_groups(self, shim_name: str):
        shim = get_shim(shim_name)
        assert shim is not None
        assert shim.tools.tool_groups is True

    def test_an_unmeasured_shim_leaves_tool_groups_off(self):
        """The default is off, and ``opencode`` is where that shows.

        No shim is turned on by inference: a provider carries a container only
        after someone measured it doing so, which is why the flag defaults to
        ``False`` and this one stays there.
        """
        shim = get_shim("opencode--open_responses")
        assert shim is not None
        assert shim.tools.tool_groups is False

    @pytest.mark.parametrize("shim_name", PASS_THROUGH)
    def test_shipping_shims_preserve_containers_in_conversion(self, shim_name: str):
        from llm_rosetta.pipeline import ConversionPipeline

        pipe = ConversionPipeline("open_responses", shim_name)
        req = {
            "model": "test-model",
            "tool_choice": "auto",
            "tools": [
                {"type": "function", "name": "plain", "parameters": {}},
                {
                    "type": "namespace",
                    "name": "tasks",
                    "description": "Task management tools.",
                    "tools": [
                        {"type": "function", "name": "wait", "parameters": {}},
                        {"type": "function", "name": "edit", "parameters": {}},
                    ],
                },
            ],
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                }
            ],
        }
        body = pipe.convert_request(req)
        tools = body["tools"]
        assert len(tools) == 2
        assert tools[0]["name"] == "plain"
        assert tools[1]["type"] == "namespace"
        assert tools[1]["name"] == "tasks"
        assert tools[1]["description"] == "Task management tools."
        assert [c["name"] for c in tools[1]["tools"]] == ["wait", "edit"]

    @pytest.mark.parametrize("shim_name", PASS_THROUGH)
    def test_a_namespace_tool_choice_is_reported_not_silently_dropped(
        self, shim_name: str
    ):
        """Serving containers makes a container-addressed tool_choice visible.

        The IR ``ToolChoice`` has no group slot, so a forced container child
        cannot be carried.  The read leg falls back to ``auto`` and reports it
        rather than dropping the force without a word.
        """
        from llm_rosetta.pipeline import ConversionPipeline

        pipe = ConversionPipeline("open_responses", shim_name)
        body = pipe.convert_request(
            {
                "model": "test-model",
                "tool_choice": {
                    "type": "namespace",
                    "name": "tasks",
                    "tools": [{"type": "function", "name": "wait"}],
                },
                "tools": [
                    {
                        "type": "namespace",
                        "name": "tasks",
                        "description": "Task management tools.",
                        "tools": [
                            {"type": "function", "name": "wait", "parameters": {}}
                        ],
                    }
                ],
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hi"}],
                    }
                ],
            }
        )
        assert body["tool_choice"] == "auto"
        assert any("namespace tool_choice" in w for w in pipe.warnings)

    @pytest.mark.parametrize(
        "tool_choice",
        [
            "auto",
            "required",
            {"type": "function", "name": "wait"},
            {"type": "unknown_form", "name": "wait"},
        ],
    )
    def test_an_ordinary_tool_choice_reports_nothing(self, tool_choice: object):
        """Silence on the ordinary path is what makes the report worth reading.

        A warning on every request is the noise that teaches an operator to
        skip the line, so the shapes that carry no container must stay quiet.
        The last case is a dict the mapping does not know: it reaches the same
        fallback as the container form and still must not warn.
        """
        from llm_rosetta.pipeline import ConversionPipeline

        pipe = ConversionPipeline("open_responses", "deepseek--open_responses")
        body = pipe.convert_request(
            {
                "model": "test-model",
                "tool_choice": tool_choice,
                "tools": [
                    {"type": "function", "name": "wait", "parameters": {}},
                ],
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hi"}],
                    }
                ],
            }
        )
        assert body["tool_choice"] is not None
        assert pipe.warnings == []

    # The matrix itself: one request, every target that could plausibly carry a
    # container.  A top-level ``wait`` beside a ``wait`` inside ``tasks`` is the
    # shape that tells the two answers apart — a flat list has to qualify the
    # child to ``tasks_wait`` to keep the two calls separable, while a target
    # that carries the container leaves the child under the client's own name
    # and puts the group back on the wire.
    MATRIX_REQUEST = {
        "model": "test-model",
        "tool_choice": "auto",
        "tools": [
            {"type": "function", "name": "wait", "parameters": {}},
            {
                "type": "namespace",
                "name": "tasks",
                "description": "Task management tools.",
                "tools": [{"type": "function", "name": "wait", "parameters": {}}],
            },
        ],
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}],
            }
        ],
    }

    @classmethod
    def _tools(cls, target: str) -> list:
        from llm_rosetta.pipeline import ConversionPipeline

        pipe = ConversionPipeline("open_responses", target)
        return pipe.convert_request(dict(cls.MATRIX_REQUEST))["tools"]

    @pytest.mark.parametrize("target", PASS_THROUGH)
    def test_a_group_carrying_target_keeps_the_container(self, target: str):
        tools = self._tools(target)
        containers = [t for t in tools if t.get("type") == "namespace"]
        assert len(containers) == 1, tools
        assert containers[0]["name"] == "tasks"
        assert containers[0]["description"] == "Task management tools."
        assert [c["name"] for c in containers[0]["tools"]] == ["wait"], (
            "the container's members are the client's own names; the group "
            "travels on the wire, so the child does not need qualifying"
        )
        assert [t["name"] for t in tools if t.get("type") != "namespace"] == ["wait"]

    @pytest.mark.parametrize("target", FLATTEN)
    def test_a_token_only_target_folds_the_group_into_the_child(self, target: str):
        tools = self._tools(target)
        assert "namespace" not in json.dumps(tools), tools
        assert "tasks_wait" in json.dumps(tools), (
            "the child has to be told apart from the top-level 'wait' by name "
            "alone, which is the whole cost this change removes"
        )

    def test_every_shipping_responses_shim_is_on_one_side_of_the_matrix(self):
        """A new built-in Responses shim has to be classified, not defaulted.

        Both lists are reviewed by hand against a live probe, so the point of
        this check is that adding a provider forces that review instead of
        leaving the new lane flattening because nobody thought about it.
        External shims are out of scope: they are installed into the
        environment and this repository cannot probe them.
        """
        from _moved_vendors import MOVED_VENDORS_DIR, load_moved_vendors

        # The vendors that moved to contrib (#1660) were classified while they
        # were built in; their frozen copies keep that review honest.
        load_moved_vendors()
        roots = (Path(builtins_pkg.__file__).parent, MOVED_VENDORS_DIR)
        shipping = {
            s.name
            for s in list_shims()
            if s.format == "open_responses"
            and s.manifest is not None
            and any(root in Path(s.manifest.path).parents for root in roots)
        }
        classified = set(self.PASS_THROUGH) | set(self.FLATTEN)
        assert shipping <= classified, shipping - classified
        assert not (set(self.PASS_THROUGH) & set(self.FLATTEN))
        assert set(self.PASS_THROUGH) <= shipping


class TestRequestConstraintDeclarations:
    """The ``request:`` section: defaults and ranges, keyed by IR path."""

    @staticmethod
    def _parse(cfg):
        return _parse_request_constraints(cfg, Path("vendor/llm/format/provider.yaml"))

    def test_an_absent_section_declares_nothing(self):
        declared = self._parse({})
        assert not declared

    def test_defaults_and_ranges_are_read(self):
        declared = self._parse(
            {
                "request": {
                    "defaults": {"generation.max_tokens": 4096},
                    "ranges": {
                        "generation.temperature": {
                            "min": 0.0,
                            "max": 1.0,
                            "on_out_of_range": "clamp",
                        }
                    },
                }
            }
        )
        assert declared.defaults == {"generation.max_tokens": 4096}
        temperature = declared.ranges["generation.temperature"]
        assert (temperature.min, temperature.max) == (0.0, 1.0)

    def test_an_unknown_section_key_is_refused(self):
        with pytest.raises(ValueError, match="unknown key"):
            self._parse({"request": {"required": ["generation.max_tokens"]}})

    def test_an_unknown_ir_path_is_refused_at_load_time(self):
        """A declaration that matches nothing must not load silently."""
        with pytest.raises(ValueError, match="not a field of the IR generation"):
            self._parse({"request": {"defaults": {"generation.max_token": 4096}}})

    def test_a_path_outside_the_generation_block_is_refused(self):
        with pytest.raises(ValueError, match="expected 'generation.<field>'"):
            self._parse({"request": {"defaults": {"stream.enabled": True}}})

    def test_a_default_of_the_wrong_type_is_refused(self):
        """A value the IR field cannot hold fails at load time, like a bad path."""
        with pytest.raises(ValueError, match="generation.max_tokens expects int"):
            self._parse({"request": {"defaults": {"generation.max_tokens": "big"}}})

    def test_a_bool_is_not_an_int(self):
        with pytest.raises(ValueError, match="expects int"):
            self._parse({"request": {"defaults": {"generation.max_tokens": True}}})

    def test_a_list_of_the_wrong_element_type_is_refused(self):
        with pytest.raises(ValueError, match="list of str"):
            self._parse(
                {"request": {"defaults": {"generation.stop_sequences": [1, 2]}}}
            )

    def test_a_value_outside_a_literal_is_refused(self):
        with pytest.raises(ValueError, match="'auto' or 'disabled'"):
            self._parse({"request": {"defaults": {"generation.truncation": "fast"}}})

    def test_an_int_is_accepted_for_a_float_field(self):
        declared = self._parse({"request": {"defaults": {"generation.temperature": 1}}})
        assert declared.defaults["generation.temperature"] == 1

    def test_a_missing_policy_is_refused(self):
        """A range must say what happens outside it; clamping is not implied."""
        with pytest.raises(ValueError, match="must declare on_out_of_range"):
            self._parse(
                {"request": {"ranges": {"generation.temperature": {"max": 1.0}}}}
            )

    def test_a_non_numeric_bound_is_refused(self):
        with pytest.raises(ValueError, match="must be a number"):
            self._parse(
                {
                    "request": {
                        "ranges": {
                            "generation.temperature": {
                                "max": "hot",
                                "on_out_of_range": "clamp",
                            }
                        }
                    }
                }
            )

    def test_an_unknown_policy_is_refused(self):
        with pytest.raises(
            ValueError,
            match="vendor/llm/format/provider.yaml: "
            "request.ranges.generation.temperature.on_out_of_range",
        ):
            self._parse(
                {
                    "request": {
                        "ranges": {
                            "generation.temperature": {
                                "max": 1.0,
                                "on_out_of_range": "clip",
                            }
                        }
                    }
                }
            )

    def test_a_min_above_max_is_refused(self):
        with pytest.raises(ValueError, match="greater than max"):
            self._parse(
                {
                    "request": {
                        "ranges": {
                            "generation.temperature": {
                                "min": 2.0,
                                "max": 1.0,
                                "on_out_of_range": "clamp",
                            }
                        }
                    }
                }
            )

    def test_only_measured_lanes_declare_constraints_today(self):
        """Only lanes with live evidence carry a value-range declaration.

        Z.ai is Zhipu's international deployment of the same GLM API, so it
        carries the same temperature range. MiniMax's Open Responses lane
        accepts output budgets below the dialect's floor (live probe:
        max_output_tokens=10 answers HTTP 200), so it overrides that floor.
        An unmeasured declaration is worse than none.
        """

        declared = {
            shim.name: shim.request
            for shim in load_providers_with_moved()
            if shim.request
        }
        assert set(declared) == {
            "zhipu--chat_completions",
            "zai--chat_completions",
            "minimax--open_responses",
        }, sorted(declared)


class TestZhipuRequestRanges:
    """zhipu's value ranges are declared, not left to the upstream (#1461).

    The same chat_completions converter serves every Chat Completions shim, so
    the last case matters as much as the first two: a declaration on one shim
    must not reach another lane.
    """

    @staticmethod
    def _convert(target: str, **generation: object):
        from llm_rosetta.pipeline.chat import ConversionPipeline

        # This module's autouse fixture empties the registry, so a shim name
        # only resolves once the built-ins are loaded back.
        load_providers_with_moved()

        pipe = ConversionPipeline("chat_completions", target)
        body = pipe.convert_request(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                **generation,
            }
        )
        return body, pipe

    def test_temperature_above_one_is_clamped_and_reported(self):
        body, pipe = self._convert("zhipu--chat_completions", temperature=1.8)
        assert body["temperature"] == 1.0
        assert [w.subject for w in pipe.warnings if "outside the range" in str(w)] == [
            "generation.temperature"
        ]

    def test_top_p_below_the_minimum_is_clamped_and_reported(self):
        body, pipe = self._convert("zhipu--chat_completions", top_p=0.001)
        assert body["top_p"] == 0.01
        assert [w.subject for w in pipe.warnings if "outside the range" in str(w)] == [
            "generation.top_p"
        ]

    def test_top_p_above_one_is_clamped_and_reported(self):
        body, pipe = self._convert("zhipu--chat_completions", top_p=1.5)
        assert body["top_p"] == 1.0
        assert [w.subject for w in pipe.warnings if "outside the range" in str(w)] == [
            "generation.top_p"
        ]

    def test_values_inside_the_ranges_are_untouched(self):
        body, pipe = self._convert(
            "zhipu--chat_completions", temperature=0.7, top_p=0.9
        )
        assert (body["temperature"], body["top_p"]) == (0.7, 0.9)
        assert not [w for w in pipe.warnings if "outside the range" in str(w)]

    def test_another_chat_lane_keeps_an_out_of_range_value(self):
        body, pipe = self._convert("deepseek--chat_completions", temperature=1.8)
        assert body["temperature"] == 1.8
        assert not [w for w in pipe.warnings if "outside the range" in str(w)]
