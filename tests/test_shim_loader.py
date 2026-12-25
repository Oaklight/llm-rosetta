"""Tests for the declarative YAML provider shim loader."""

from __future__ import annotations

import json
import logging
import os
import textwrap
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.shims import _loader as providers_mod
from llm_rosetta.shims.provider_shim import (
    _reset_registry,
    get_shim,
    list_shims,
)
from llm_rosetta.shims._loader import (
    _TYPE_DIRS,
    _load_transforms,
    load_providers,
    load_providers_from_dir,
)

from _moved_vendors import load_providers_with_moved
import llm_rosetta.shims._loader as mod

#: The registry recorded before the model-type layout landed.  It is the old
#: tree's answer, kept as the expectation the new tree has to reproduce.
SNAPSHOT_PATH = Path(__file__).with_name("shim_registry_snapshot.json")


@pytest.fixture(autouse=True)
def _clean_registry():
    """Give each test in this file a registry of its own.

    The tests here register synthetic shims and assert on the whole registry,
    so they need to start from nothing and leave nothing behind.  What they must
    not leave behind is an *empty* registry — see the fixture below.
    """
    _reset_registry()
    yield
    _reset_registry()


@pytest.fixture(scope="module", autouse=True)
def _restore_builtins_when_done():
    """Put the shipped shims back once this file is finished.

    Every other test file resolves shims through ``get_shim``, so a file
    collected after this one would otherwise see ``None`` for every name and
    fail for a reason that has nothing to do with what it tests — collection
    order is not a property a test should depend on.  Module scope so the
    rebuild happens once, after the last test here rather than after each.
    """
    yield
    load_providers()


class TestLoadTransforms:
    """Unit tests for _load_transforms helper."""

    def test_no_transforms_file(self, tmp_path: Path):
        """Returns empty tuples when transforms.py does not exist."""
        from_t, to_t, ir_t, resp_t, mod = _load_transforms(tmp_path)
        assert from_t == ()
        assert to_t == ()
        assert mod is None

    def test_transforms_with_to_only(self, tmp_path: Path):
        """Loads post_ir_transforms from transforms.py."""
        tf = tmp_path / "transforms.py"
        tf.write_text(
            textwrap.dedent("""\
            from llm_rosetta.contracts.transform import strip_fields
            post_ir_transforms = (strip_fields("foo"),)
        """)
        )
        from_t, to_t, ir_t, resp_t, mod = _load_transforms(tmp_path)
        assert from_t == ()
        assert len(to_t) == 1
        assert mod is not None
        # Verify the transform works
        body = {"foo": 1, "bar": 2}
        result = to_t[0](body)
        assert "foo" not in result
        assert result["bar"] == 2

    def test_transforms_with_both(self, tmp_path: Path):
        """Loads both pre_ir_transforms and post_ir_transforms."""
        tf = tmp_path / "transforms.py"
        tf.write_text(
            textwrap.dedent("""\
            from llm_rosetta.contracts.transform import strip_fields, rename_field
            post_ir_transforms = (strip_fields("x"),)
            pre_ir_transforms = (rename_field("a", "b"),)
        """)
        )
        from_t, to_t, ir_t, resp_t, mod = _load_transforms(tmp_path)
        assert len(from_t) == 1
        assert len(to_t) == 1
        assert mod is not None

    def test_a_callable_export_is_refused_at_load(self, tmp_path: Path):
        """A function where a tuple belongs must fail here, not at request time.

        The pipeline iterates these exports, so ``def
        response_body_transforms():`` loads cleanly and then raises on the
        first response.  The shape the scaffolder once wrote was exactly that,
        which is why the loader now checks it.
        """
        tf = tmp_path / "transforms.py"
        tf.write_text(
            textwrap.dedent("""\
            def response_body_transforms():
                return ()
        """)
        )
        with pytest.raises(TypeError, match="must be a tuple of transforms"):
            _load_transforms(tmp_path)


class TestLoadProviders:
    """Integration tests for load_providers directory scanner."""

    def _make_provider_dir(
        self,
        parent: Path,
        name: str,
        yaml_content: str,
        transforms_content: str | None = None,
    ) -> Path:
        """Create a provider directory with provider.yaml and optional transforms.py."""
        d = parent / name
        d.mkdir()
        (d / "provider.yaml").write_text(yaml_content)
        if transforms_content:
            (d / "transforms.py").write_text(transforms_content)
        return d

    def test_loads_from_builtin_directory(self):
        """Verify the real providers/ directory loads all built-in shims.

        Since #1660 core ships only the model makers' own API-key lanes and
        one real vendor per non-chat format; every other vendor installs from
        the contrib shim source under the same name.
        """
        from llm_rosetta.retired_names import moved_vendor

        shims = load_providers()
        names = {s.name for s in shims}
        expected = {
            # Grouped vendor shims use the canonical ``<provider>--<base>`` form.
            "anthropic--messages",
            # Embedding and rerank shims.
            "cohere--chat_completions",
            "cohere--embedding",
            "cohere--rerank",
            "google--embedding",
            "jina--embedding",
            "jina--rerank",
            "minimax--embedding",
            "openai--embedding",
            "voyage--embedding",
            "voyage--rerank",
            "deepseek--chat_completions",
            "deepseek--open_responses",
            "google--google_generate",
            "google--google_interactions",
            # MiniMax stays: it is the minimax embeddings format's vendor.
            "minimax--chat_completions",
            "minimax--messages",
            "minimax--open_responses",
            "openai--chat_completions",
            "openai--openai_decisions",
            "openai--open_responses",
            "typesafe--systemone",
        }
        assert names == expected, (
            f"Unexpected shim diff: {names.symmetric_difference(expected)}"
        )
        assert not [name for name in names if moved_vendor(name) is not None]

    def test_all_registered_after_load(self):
        """After load_providers, all shims are queryable via get_shim."""
        load_providers()
        for name in (
            "openai--chat_completions",
            "anthropic--messages",
            "google--google_generate",
            "deepseek--chat_completions",
            "deepseek--open_responses",
            "minimax--chat_completions",
            "minimax--messages",
            "google--google_interactions",
            "typesafe--systemone",
            "openai--openai_decisions",
        ):
            shim = get_shim(name)
            assert shim is not None
            assert shim.name == name

        # Legacy spellings are not aliases of the same shim (#919).
        for legacy, canonical in (
            ("openai", "openai--chat_completions"),
            ("anthropic", "anthropic--messages"),
        ):
            assert get_shim(legacy) is None
            assert get_shim(canonical) is not None

    def test_volcengine_has_transforms(self):
        """Volcengine shim should have strip_fields transforms loaded."""
        load_providers_with_moved()
        v = get_shim("volcengine--chat_completions")
        assert v is not None
        assert len(v.post_ir_transforms) == 1
        assert len(v.pre_ir_transforms) == 0
        # Verify it strips the right fields
        body = {"logprobs": True, "top_logprobs": 5, "messages": []}
        result = v.post_ir_transforms[0](body)
        assert "logprobs" not in result
        assert "messages" in result

    def test_deepseek_has_transforms(self):
        """DeepSeek chat shim strips n, logit_bias, seed and declares replay."""
        load_providers()
        s = get_shim("deepseek--chat_completions")
        assert s is not None
        assert len(s.post_ir_transforms) == 1
        assert len(s.pre_ir_transforms) == 0
        body = {"n": 2, "logit_bias": {}, "seed": 42, "messages": []}
        result = s.post_ir_transforms[0](body)
        assert "n" not in result
        assert "logit_bias" not in result
        assert "seed" not in result
        assert "messages" in result
        # The reasoning-replay requirement is a capability, not a transform.
        assert s.reasoning is not None
        assert s.reasoning.replay_missing == "fill_empty"

    def test_xai_has_transforms(self):
        """xAI shim should strip logit_bias."""
        load_providers_with_moved()
        s = get_shim("xai--chat_completions")
        assert s is not None
        assert len(s.post_ir_transforms) == 1
        assert len(s.pre_ir_transforms) == 0
        body = {"logit_bias": {"50256": -100}, "messages": []}
        result = s.post_ir_transforms[0](body)
        assert "logit_bias" not in result
        assert "messages" in result

    def test_moonshot_has_transforms(self):
        """Moonshot shim should strip logprobs, top_logprobs, logit_bias, seed."""
        load_providers_with_moved()
        s = get_shim("moonshot--chat_completions")
        assert s is not None
        assert len(s.post_ir_transforms) == 1
        assert len(s.pre_ir_transforms) == 0
        body = {
            "logprobs": True,
            "top_logprobs": 5,
            "logit_bias": {},
            "seed": 123,
            "messages": [],
        }
        result = s.post_ir_transforms[0](body)
        assert "logprobs" not in result
        assert "top_logprobs" not in result
        assert "logit_bias" not in result
        assert "seed" not in result
        assert "messages" in result

    def test_qwen_has_transforms(self):
        """Qwen shim should strip frequency_penalty, logit_bias."""
        load_providers_with_moved()
        s = get_shim("qwen--chat_completions")
        assert s is not None
        assert len(s.post_ir_transforms) == 1
        assert len(s.pre_ir_transforms) == 0
        body = {"frequency_penalty": 0.5, "logit_bias": {}, "messages": []}
        result = s.post_ir_transforms[0](body)
        assert "frequency_penalty" not in result
        assert "logit_bias" not in result
        assert "messages" in result

    def test_minimax_has_transforms(self):
        """MiniMax shim should strip fields + inject reasoning_split."""
        load_providers_with_moved()
        s = get_shim("minimax--chat_completions")
        assert s is not None
        # strip_fields + inject_reasoning_split + three sampling-field policies
        assert len(s.post_ir_transforms) == 5
        assert len(s.pre_ir_transforms) == 1  # parse_think_tags
        body = {
            "logprobs": True,
            "top_logprobs": 5,
            "seed": 42,
            "stop": ["\n"],
            "messages": [],
        }
        result = s.post_ir_transforms[0](body)
        assert "logprobs" not in result
        assert "top_logprobs" not in result
        assert "seed" not in result
        assert "stop" not in result
        assert "messages" in result

    def test_zhipu_has_transforms(self):
        """Zhipu shim should strip n, penalties, logprobs, logit_bias, seed."""
        load_providers_with_moved()
        s = get_shim("zhipu--chat_completions")
        assert s is not None
        assert len(s.post_ir_transforms) == 1
        assert len(s.pre_ir_transforms) == 0
        body = {
            "n": 2,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "logprobs": True,
            "top_logprobs": 5,
            "logit_bias": {},
            "seed": 42,
            "messages": [],
        }
        result = s.post_ir_transforms[0](body)
        assert "n" not in result
        assert "presence_penalty" not in result
        assert "frequency_penalty" not in result
        assert "logprobs" not in result
        assert "top_logprobs" not in result
        assert "logit_bias" not in result
        assert "seed" not in result
        assert "messages" in result

    def test_base_types_correct(self):
        """Each shim should have the expected base converter type."""
        load_providers_with_moved()
        expected = {
            "openai--chat_completions": "chat_completions",
            "openai--open_responses": "open_responses",
            "chatgpt--open_responses": "open_responses",
            "antigravity--acp": "acp",
            "openrouter--chat_completions": "chat_completions",
            "openrouter--messages": "messages",
            "openrouter--open_responses": "open_responses",
            "opencode--chat_completions": "chat_completions",
            "opencode--messages": "messages",
            "opencode--open_responses": "open_responses",
            "kilo--chat_completions": "chat_completions",
            "cohere--chat_completions": "chat_completions",
            "groq--chat_completions": "chat_completions",
            "modelscope--chat_completions": "chat_completions",
            "nvidia--chat_completions": "chat_completions",
            "siliconflow--chat_completions": "chat_completions",
            "zai--chat_completions": "chat_completions",
            "zai--messages": "messages",
            "anthropic--messages": "messages",
            "google--google_generate": "google_generate",
            "google--google_interactions": "google_interactions",
            "deepseek--chat_completions": "chat_completions",
            "deepseek--open_responses": "open_responses",
            "minimax--chat_completions": "chat_completions",
            "minimax--messages": "messages",
            "moonshot--chat_completions": "chat_completions",
            "qwen--chat_completions": "chat_completions",
            "volcengine--chat_completions": "chat_completions",
            "volcengine--open_responses": "open_responses",
            "xai--chat_completions": "chat_completions",
            "zhipu--chat_completions": "chat_completions",
            "typesafe--systemone": "systemone",
            "openai--openai_decisions": "openai_decisions",
        }
        for name, base in expected.items():
            shim = get_shim(name)
            assert shim is not None, f"Shim {name!r} not found"
            assert shim.format == base, (
                f"{name}: expected base={base!r}, got {shim.format!r}"
            )

    # Shims that intentionally have no public logo
    _LOGO_EXEMPT = {
        "typesafe--systemone",
        "openai--openai_decisions",
    }

    def test_all_shims_have_logos(self):
        """Every built-in shim (except exempted ones) should have a logo URL."""
        shims = load_providers()
        for shim in shims:
            if shim.name in self._LOGO_EXEMPT:
                continue
            assert shim.logo is not None, f"Shim {shim.name!r} missing logo"
            assert shim.logo.startswith("https://"), (
                f"Shim {shim.name!r} logo should be an HTTPS URL"
            )

    def test_skips_non_directory(self, tmp_path: Path, monkeypatch):
        """Files in the providers directory are ignored."""
        (tmp_path / "not_a_dir.txt").write_text("hello")
        self._make_provider_dir(
            tmp_path,
            "valid",
            "name: valid\nformat: chat_completions\nmodel_type: llm\n",
        )

        monkeypatch.setattr(mod, "_PROVIDERS_DIR", tmp_path)
        shims = load_providers()
        assert len(shims) == 1
        assert shims[0].name == "valid"

    def test_skips_dir_without_yaml(self, tmp_path: Path, monkeypatch):
        """Directories without provider.yaml are skipped."""
        (tmp_path / "empty_dir").mkdir()
        self._make_provider_dir(
            tmp_path,
            "valid",
            "name: valid\nformat: chat_completions\nmodel_type: llm\n",
        )

        monkeypatch.setattr(mod, "_PROVIDERS_DIR", tmp_path)
        shims = load_providers()
        assert len(shims) == 1

    def test_skips_yaml_without_required_fields(self, tmp_path: Path, monkeypatch):
        """YAML without 'name' or 'format' is skipped with warning."""
        self._make_provider_dir(tmp_path, "bad", "description: no name or format\n")
        self._make_provider_dir(
            tmp_path, "good", "name: good\nformat: chat_completions\nmodel_type: llm\n"
        )

        monkeypatch.setattr(mod, "_PROVIDERS_DIR", tmp_path)
        shims = load_providers()
        assert len(shims) == 1
        assert shims[0].name == "good"

    def test_multimodal_result_from_yaml(self, tmp_path: Path):
        """tools.multimodal_result is parsed from provider YAML."""
        d = tmp_path / "multimodal_provider"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: multimodal_provider\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  multimodal_result: true\n"
        )
        shims = load_providers_from_dir(tmp_path)
        assert len(shims) == 1
        assert shims[0].tools.multimodal_result is True

    @pytest.mark.parametrize(
        ("line", "replacement"),
        [
            ("default_base_url: https://a.example\n", "connection.base_url"),
            ("default_api_key_env: KEY\n", "connection.api_key_env"),
            ("base_url: https://a.example\n", "connection.base_url"),
            ("keyless: true\n", "connection.keyless"),
            ("supports_custom_tools: true\n", "tools.custom_tools"),
            ("max_tool_description_length: 64\n", "tools.max_description_length"),
            ("tool_search_mode: native\n", "tools.search_mode"),
            ("multimodal_tool_result: true\n", "tools.multimodal_result"),
            ("tool_groups: true\n", "tools.tool_groups"),
            ("intrinsic_tools: [web_search]\n", "tools.intrinsic_tools"),
        ],
    )
    def test_a_flat_key_is_refused_with_its_nested_replacement(
        self, tmp_path: Path, line: str, replacement: str
    ):
        """The flat spellings were removed in 0.14.0.

        The loader reads only the keys it knows, so without this refusal a flat
        ``default_base_url:`` would load as a shim with no upstream.
        """
        d = tmp_path / "flat"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: flat\nmodel_type: llm\nformat: chat_completions\n" + line
        )
        with pytest.raises(ValueError, match="removed in 0.14.0") as exc:
            load_providers_from_dir(tmp_path, on_error="raise")
        assert line.split(":")[0] in str(exc.value)
        assert replacement in str(exc.value)

    def test_a_flat_key_is_skipped_not_fatal_for_a_warn_source(self, tmp_path: Path):
        """An external source that still ships a flat key loses that shim only."""
        bad = tmp_path / "bad"
        bad.mkdir()
        (bad / "provider.yaml").write_text(
            "name: bad\nmodel_type: llm\nformat: chat_completions\n"
            "default_base_url: https://a.example\n"
        )
        good = tmp_path / "good"
        good.mkdir()
        (good / "provider.yaml").write_text(
            "name: good\nmodel_type: llm\nformat: chat_completions\n"
        )
        shims = load_providers_from_dir(tmp_path, on_error="warn")
        assert [s.name for s in shims] == ["good"]

    @pytest.mark.parametrize(
        ("export", "replacement"),
        [
            ("from_transforms", "pre_ir_transforms"),
            ("to_transforms", "post_ir_transforms"),
        ],
    )
    def test_a_removed_transforms_export_is_refused(
        self, tmp_path: Path, export: str, replacement: str
    ):
        d = tmp_path / "old_exports"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: old_exports\nmodel_type: llm\nformat: chat_completions\n"
        )
        (d / "transforms.py").write_text(f"{export} = ()\n")
        with pytest.raises(TypeError, match="removed in 0.14.0") as exc:
            load_providers_from_dir(tmp_path, on_error="raise")
        assert export in str(exc.value)
        assert f"rename it to {replacement}" in str(exc.value)

    def test_the_current_transforms_exports_load(self, tmp_path: Path):
        d = tmp_path / "new_exports"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: new_exports\nmodel_type: llm\nformat: chat_completions\n"
        )
        (d / "transforms.py").write_text(
            "pre_ir_transforms = ()\npost_ir_transforms = ()\n"
        )
        assert [s.name for s in load_providers_from_dir(tmp_path)] == ["new_exports"]

    def test_tool_groups_is_off_when_the_block_does_not_say_it(self, tmp_path: Path):
        """The default is off with and without a ``tools:`` mapping."""
        bare = tmp_path / "bare_off"
        bare.mkdir()
        (bare / "provider.yaml").write_text(
            "name: bare_off\nmodel_type: llm\nformat: open_responses\n"
        )
        grouped = tmp_path / "grouped_off"
        grouped.mkdir()
        (grouped / "provider.yaml").write_text(
            "name: grouped_off\nmodel_type: llm\nformat: open_responses\n"
            "tools:\n  custom_tools: true\n"
        )
        opted = tmp_path / "opted_in"
        opted.mkdir()
        (opted / "provider.yaml").write_text(
            "name: opted_in\nmodel_type: llm\nformat: open_responses\n"
            "tools:\n  tool_groups: true\n"
        )
        shims = {s.name: s for s in load_providers_from_dir(tmp_path)}
        assert shims["bare_off"].tools.tool_groups is False
        assert shims["grouped_off"].tools.tool_groups is False
        assert shims["opted_in"].tools.tool_groups is True

    def test_tool_call_parser_from_yaml(self, tmp_path: Path):
        """The response-side text parser is opt-in per shim."""
        hermes = tmp_path / "hermes"
        hermes.mkdir()
        (hermes / "provider.yaml").write_text(
            "name: hermes\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: hermes\n"
        )
        plain = tmp_path / "plain"
        plain.mkdir()
        (plain / "provider.yaml").write_text(
            "name: plain\nformat: chat_completions\nmodel_type: llm\n"
        )
        mistral = tmp_path / "mistral"
        mistral.mkdir()
        (mistral / "provider.yaml").write_text(
            "name: mistral\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: mistral\n"
        )
        llama3 = tmp_path / "llama3"
        llama3.mkdir()
        (llama3 / "provider.yaml").write_text(
            "name: llama3\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: llama3_json\n"
        )
        qwen3 = tmp_path / "qwen3"
        qwen3.mkdir()
        (qwen3 / "provider.yaml").write_text(
            "name: qwen3\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: qwen3_xml\n"
        )
        kimi = tmp_path / "kimi"
        kimi.mkdir()
        (kimi / "provider.yaml").write_text(
            "name: kimi\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: kimi_k2\n"
        )
        xml_invoke = tmp_path / "xml_invoke"
        xml_invoke.mkdir()
        (xml_invoke / "provider.yaml").write_text(
            "name: xml_invoke\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: xml_invoke\n"
        )
        json_fence = tmp_path / "json_fence"
        json_fence.mkdir()
        (json_fence / "provider.yaml").write_text(
            "name: json_fence\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: json_fence\n"
        )
        shims = {s.name: s for s in load_providers_from_dir(tmp_path)}
        assert shims["hermes"].tools.tool_call_parser == "hermes"
        assert shims["mistral"].tools.tool_call_parser == "mistral"
        assert shims["llama3"].tools.tool_call_parser == "llama3_json"
        assert shims["qwen3"].tools.tool_call_parser == "qwen3_xml"
        assert shims["kimi"].tools.tool_call_parser == "kimi_k2"
        assert shims["xml_invoke"].tools.tool_call_parser == "xml_invoke"
        assert shims["json_fence"].tools.tool_call_parser == "json_fence"
        assert shims["plain"].tools.tool_call_parser is None

    @pytest.mark.parametrize("value", ["hermes-extra", "", 3, "json_fence_extra"])
    def test_an_unknown_tool_call_parser_is_refused(
        self, tmp_path: Path, value: object
    ):
        d = tmp_path / "bad_parser"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: bad_parser\nformat: chat_completions\nmodel_type: llm\n"
            f"tools:\n  tool_call_parser: {value!r}\n"
        )
        with pytest.raises(ValueError, match="tool_call_parser"):
            load_providers_from_dir(tmp_path, on_error="raise")

    def test_multimodal_result_false_from_yaml(self, tmp_path: Path):
        """tools.multimodal_result: false is parsed as False, not None."""
        d = tmp_path / "nomm"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: nomm\nformat: messages\nmodel_type: llm\n"
            "tools:\n  multimodal_result: false\n"
        )
        shims = load_providers_from_dir(tmp_path)
        assert len(shims) == 1
        assert shims[0].tools.multimodal_result is False

    def test_multimodal_result_absent_from_yaml(self, tmp_path: Path):
        """Missing tools.multimodal_result defaults to None."""
        d = tmp_path / "plain"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: plain\nformat: chat_completions\nmodel_type: llm\n"
        )
        shims = load_providers_from_dir(tmp_path)
        assert len(shims) == 1
        assert shims[0].tools.multimodal_result is None

    def test_hint_msg_string_is_stored_under_english(self, tmp_path: Path):
        """A bare string is the single-language form of hint_msg."""
        d = tmp_path / "hinted"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: hinted\nmodel_type: llm\nformat: chat_completions\n"
            "hint_msg: Set the base URL to the other lane.\n"
        )
        shims = load_providers_from_dir(tmp_path)
        assert shims[0].hint_msg == {"en": "Set the base URL to the other lane."}

    def test_hint_msg_mapping_keeps_one_entry_per_language(self, tmp_path: Path):
        """A mapping carries a translation per language."""
        d = tmp_path / "bilingual"
        d.mkdir()
        (d / "provider.yaml").write_text(
            textwrap.dedent(
                """\
                name: bilingual
                model_type: llm
                format: chat_completions
                hint_msg:
                  en: "Use the Zen base URL."
                  zh: "改用 Zen 的 base URL。"
                  fr: "   "
                """
            )
        )
        shims = load_providers_from_dir(tmp_path)
        assert shims[0].hint_msg == {
            "en": "Use the Zen base URL.",
            "zh": "改用 Zen 的 base URL。",
        }

    def test_hint_msg_absent_or_blank_is_none(self, tmp_path: Path):
        """No declaration, a blank string and a blank mapping all leave none."""
        for name, body in (
            ("none", ""),
            ("blank", "hint_msg: '   '\n"),
            ("blank_map", "hint_msg:\n  en: '  '\n  zh: ''\n"),
        ):
            d = tmp_path / name
            d.mkdir()
            (d / "provider.yaml").write_text(
                f"name: {name}\nmodel_type: llm\nformat: chat_completions\n{body}"
            )
        shims = load_providers_from_dir(tmp_path)
        assert {s.name: s.hint_msg for s in shims} == {
            "none": None,
            "blank": None,
            "blank_map": None,
        }

    def test_hint_msg_non_string_language_key_is_dropped(self, tmp_path: Path, caplog):
        """A key YAML read as an integer is not a language code."""
        d = tmp_path / "rekeyed"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: rekeyed\nmodel_type: llm\nformat: chat_completions\n"
            "hint_msg:\n  1: 'one'\n  en: 'English note'\n"
        )
        with caplog.at_level("WARNING", logger="llm_rosetta.shims.providers"):
            shims = load_providers_from_dir(tmp_path)
        assert shims[0].hint_msg == {"en": "English note"}
        assert any("not a language code" in r.message for r in caplog.records)

    def test_every_shipped_hint_declares_both_languages(self):
        """A built-in hint that ships must reach a reader in either language."""
        load_providers_with_moved()
        hints = {s.name: s.hint_msg for s in list_shims() if s.hint_msg}
        assert hints, "no built-in shim declares hint_msg"
        for name, hint in hints.items():
            assert {"en", "zh"} <= set(hint), name


class TestLoadProvidersFromDir:
    """Tests for the public load_providers_from_dir API."""

    def test_loads_from_arbitrary_path(self, tmp_path: Path):
        """load_providers_from_dir loads from any directory."""
        d = tmp_path / "mything"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: mything\nformat: chat_completions\nmodel_type: llm\n"
        )
        shims = load_providers_from_dir(tmp_path)
        assert any(s.name == "mything" for s in shims)

    def test_plugin_transforms_loaded(self, tmp_path: Path):
        """Plugin transforms are loaded from arbitrary directories."""
        d = tmp_path / "myplugin"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: myplugin\nformat: chat_completions\nmodel_type: llm\n"
        )
        (d / "transforms.py").write_text(
            "from llm_rosetta.contracts.transform import strip_fields\n"
            'post_ir_transforms = (strip_fields("foo"),)\n'
        )
        shims = load_providers_from_dir(tmp_path)
        s = [s for s in shims if s.name == "myplugin"][0]
        assert len(s.post_ir_transforms) == 1
        # Verify the transform works
        body = {"foo": 1, "bar": 2}
        result = s.post_ir_transforms[0](body)
        assert "foo" not in result
        assert result["bar"] == 2

    def test_plugin_transforms_relative_import(self, tmp_path: Path):
        """A plugin transforms.py can import a sibling helper via `from .x`."""
        d = tmp_path / "relimp"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: relimp\nformat: chat_completions\nmodel_type: llm\n"
        )
        (d / "helpers.py").write_text("def mark():\n    return 'sentinel'\n")
        (d / "transforms.py").write_text(
            "from .helpers import mark\n"
            "from llm_rosetta.contracts.transform import strip_fields\n"
            "post_ir_transforms = (strip_fields(mark()),)\n"
        )
        shims = load_providers_from_dir(tmp_path)
        s = [s for s in shims if s.name == "relimp"][0]
        assert len(s.post_ir_transforms) == 1
        assert s.post_ir_transforms[0]({"sentinel": 1, "keep": 2}) == {"keep": 2}

    def test_plugin_grouped_relative_import(self, tmp_path: Path):
        """Grouped plugin layout also supports sibling imports."""
        leaf = tmp_path / "grp" / "leaf"
        leaf.mkdir(parents=True)
        (leaf / "provider.yaml").write_text(
            "name: grp--leaf\nformat: chat_completions\nmodel_type: llm\n"
        )
        (leaf / "helper.py").write_text("NAME = 'gone'\n")
        (leaf / "transforms.py").write_text(
            "from .helper import NAME\n"
            "from llm_rosetta.contracts.transform import strip_fields\n"
            "post_ir_transforms = (strip_fields(NAME),)\n"
        )
        shims = load_providers_from_dir(tmp_path)
        s = [s for s in shims if s.name == "grp--leaf"][0]
        assert s.post_ir_transforms[0]({"gone": 1, "keep": 2}) == {"keep": 2}

    def test_distinct_roots_do_not_collide(self, tmp_path: Path):
        """Two roots with the same group/leaf names get independent modules."""
        import sys

        for root, marker in ((tmp_path / "a", "a"), (tmp_path / "b", "b")):
            leaf = root / "grp" / "leaf"
            leaf.mkdir(parents=True)
            (leaf / "provider.yaml").write_text(
                "name: grp--leaf\nformat: chat_completions\nmodel_type: llm\n"
            )
            (leaf / "tag.py").write_text(f"MARK = {marker!r}\n")
            (leaf / "transforms.py").write_text(
                "from .tag import MARK\nLOADED = MARK\n"
            )
            load_providers_from_dir(root)

        leaves = [
            m
            for name, m in sys.modules.items()
            if name.startswith("_llm_rosetta_plugin_shims")
            and name.endswith("grp.leaf.transforms")
        ]
        # Two distinct module objects, each resolving its own root's MARK — not
        # one shared module reached under two namespace prefixes.
        assert len(leaves) == 2
        assert len({id(m) for m in leaves}) == 2
        assert {m.LOADED for m in leaves} == {"a", "b"}

    def test_failed_plugin_transform_rolls_back(self, tmp_path: Path):
        """A transforms.py that raises leaves nothing half-registered —
        including a sibling module it imported before raising."""
        import sys

        d = tmp_path / "bad"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: bad\nformat: chat_completions\nmodel_type: llm\n"
        )
        (d / "leaky.py").write_text("VALUE = 1\n")
        (d / "transforms.py").write_text(
            "from . import leaky\nraise RuntimeError('boom')\n"
        )
        before = {m for m in sys.modules if m.startswith("_llm_rosetta_plugin_shims")}

        with pytest.raises(RuntimeError, match="boom"):
            load_providers_from_dir(tmp_path)

        after = {m for m in sys.modules if m.startswith("_llm_rosetta_plugin_shims")}
        assert after == before

    def test_failed_load_does_not_poison_later_loads(self, tmp_path: Path):
        """A failed plugin load must not make the next load raise KeyError —
        and must not evict an already-loaded shim's modules."""
        import sys

        good = tmp_path / "aaa_good"
        good.mkdir()
        (good / "provider.yaml").write_text(
            "name: aaa_good\nformat: chat_completions\nmodel_type: llm\n"
        )
        (good / "transforms.py").write_text("post_ir_transforms = ()\n")
        load_providers_from_dir(tmp_path)  # namespace + aaa_good.transforms now exist

        bad = tmp_path / "zzz_bad"
        bad.mkdir()
        (bad / "provider.yaml").write_text(
            "name: zzz_bad\nformat: chat_completions\nmodel_type: llm\n"
        )
        (bad / "transforms.py").write_text("raise RuntimeError('boom')\n")
        with pytest.raises(RuntimeError, match="boom"):
            load_providers_from_dir(tmp_path)

        # The earlier good shim's modules survive the failed load.
        assert any(n.endswith("aaa_good.transforms") for n in sys.modules)

        # The shim's own error again, not a KeyError from stale bookkeeping.
        with pytest.raises(RuntimeError, match="boom"):
            load_providers_from_dir(tmp_path)

        (bad / "transforms.py").write_text("post_ir_transforms = ()\n")
        shims = load_providers_from_dir(tmp_path)
        assert {s.name for s in shims} == {"aaa_good", "zzz_bad"}

    def test_plugin_namespaces_cleared_on_reset(self, tmp_path: Path):
        """_reset_registry drops the synthetic plugin packages from sys.modules."""
        import sys

        d = tmp_path / "resettest"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: resettest\nformat: chat_completions\nmodel_type: llm\n"
        )
        (d / "helpers.py").write_text("VALUE = 1\n")
        (d / "transforms.py").write_text("from .helpers import VALUE\n")
        load_providers_from_dir(tmp_path)
        assert any(m.startswith("_llm_rosetta_plugin_shims") for m in sys.modules)

        _reset_registry()
        assert not any(m.startswith("_llm_rosetta_plugin_shims") for m in sys.modules)
        load_providers()  # restore built-ins for the remaining tests


class TestDeclaredGrouping:
    """How a shim declares its place in the admin picker (epic #927).

    The picker builds its top level from ``group``, titles it with
    ``group_label`` and labels each shim's own row with ``display_name``.  Each
    falls back to the historical ``vendor--base`` name split, so a shim that
    declares none of them renders exactly as it did before those fields
    existed.

    Grouping is exercised with synthetic shims: the provider that used to
    declare it (ALCF) now ships as a standalone package.
    """

    @staticmethod
    def _write(root: Path, name: str, extra: str = "") -> None:
        d = root / name.split("--")[0]
        d.mkdir()
        (d / "provider.yaml").write_text(
            f"name: {name}\nmodel_type: llm\nformat: chat_completions\n{extra}"
        )

    def test_one_declared_group_spans_several_name_prefixes(self, tmp_path: Path):
        """The cluster is the shim's label; the vendor is the group."""
        root = tmp_path / "providers"
        root.mkdir()
        for cluster in ("metis", "minerva", "sophia"):
            self._write(
                root,
                f"acme_{cluster}--chat_completions",
                f"group: acme\ndisplay_name: {cluster}\n",
            )

        shims = load_providers_from_dir(root)
        assert {s.group for s in shims} == {"acme"}
        assert {s.display_name for s in shims} == {"metis", "minerva", "sophia"}
        # No declared title: the group renders as its key, "acme".
        assert all(s.group_label is None for s in shims)
        # Every cluster speaks the same format, so the picker reads
        # "metis · chat_completions" inside the one group.
        assert {s.format for s in shims} == {"chat_completions"}

    def test_a_title_can_be_declared_without_a_group_key(self, tmp_path: Path):
        root = tmp_path / "providers"
        root.mkdir()
        self._write(root, "acme--chat_completions", "group_label: Acme\n")

        (shim,) = load_providers_from_dir(root)
        assert shim.group is None
        assert shim.group_label == "Acme"
        assert shim.display_name is None

    def test_no_builtin_declares_a_group(self):
        shims = load_providers()
        assert {s.name for s in shims if s.group} == set()

    def test_a_vendor_may_title_its_group(self):
        """A title can be declared without a group key, and it is what renders.

        Kilo titles its group because its key is lower-case; the ChatGPT
        profile titles its own because the fallback would be the mangled key
        (``Chatgpt``); TypeSafe titles its own because the vendor writes
        the name with a capital ``S`` the key split cannot produce.  None of
        them declares ``group`` — the name split already puts each shim where
        it belongs.

        Deliberately not a whitelist: the set of titled shims is not pinned,
        so a new vendor adding one does not have to edit this test.  What is
        pinned is that a title never comes with a ``group`` key it does not
        need, and that these two render exactly as intended.
        """
        shims = load_providers_with_moved()
        titled = {s.name: s for s in shims if s.group_label}

        assert "chatgpt--open_responses" in titled
        assert all(s.group is None for s in titled.values())
        assert titled["kilo--chat_completions"].group_label == "Kilo"
        assert titled["typesafe--systemone"].group_label == "TypeSafe"
        assert titled["typesafe--systemone"].display_name is None
        assert titled["chatgpt--open_responses"].group_label == "ChatGPT"
        # The shim keeps no label of its own, so its row reads as the base.
        assert titled["kilo--chat_completions"].display_name is None
        assert titled["kilo--chat_completions"].group is None

    def test_undeclared_shims_leave_both_fields_none(self):
        """A shim that declares neither renders from its name alone."""
        titled = {
            "kilo--chat_completions",
            "chatgpt--open_responses",
            "typesafe--systemone",
            # Z.ai is Zhipu's international platform; the vendor title is a
            # product name, not the mangled directory key.
            "zai--chat_completions",
            "zai--messages",
            "zai--embedding",
            "zai--rerank",
            # Antigravity's vendor title names the product, not the directory.
            "antigravity--acp",
        }
        shims = load_providers()
        assert all(
            s.group is None and s.group_label is None
            for s in shims
            if s.name not in titled
        )


class TestNeeds:
    """``needs:`` names the programs a shim needs; absent means all of them (#1829)."""

    BASE = "name: x\nmodel_type: llm\nformat: chat_completions\n"

    def _load(self, tmp_path: Path, extra: str = ""):
        leaf = tmp_path / "leaf"
        leaf.mkdir()
        (leaf / "provider.yaml").write_text(self.BASE + extra)
        return load_providers_from_dir(tmp_path, on_error="raise")

    def test_absent_means_every_program(self, tmp_path: Path):
        assert self._load(tmp_path)[0].needs is None

    def test_a_list_is_kept_in_order(self, tmp_path: Path):
        shim = self._load(tmp_path, "needs: [node, claude]\n")[0]
        assert shim.needs == ("node", "claude")

    def test_an_empty_list_means_none(self, tmp_path: Path):
        assert self._load(tmp_path, "needs: []\n")[0].needs == ()

    @pytest.mark.parametrize(
        "extra", ["needs: node\n", "needs: [node, node]\n", "needs: ['']\n"]
    )
    def test_a_malformed_list_is_refused(self, tmp_path: Path, extra: str):
        with pytest.raises(ValueError):
            self._load(tmp_path, extra)


class TestShimPair:
    """A shim declares ``(model_type, format)``; the pair is validated."""

    def _load(self, tmp_path: Path, content: str):
        leaf = tmp_path / "leaf"
        leaf.mkdir()
        (leaf / "provider.yaml").write_text(content)
        return load_providers_from_dir(tmp_path, on_error="raise")

    def test_format_is_stored(self, tmp_path: Path):
        shims = self._load(
            tmp_path, "name: x\nmodel_type: llm\nformat: chat_completions\n"
        )
        assert shims[0].format == "chat_completions"
        assert shims[0].model_type == "llm"

    @pytest.mark.parametrize(
        ("spelling", "replacement"),
        [
            ("openai_chat", "chat_completions"),
            ("anthropic", "messages"),
            ("google", "google_generate"),
        ],
    )
    def test_a_retired_format_spelling_is_rejected(
        self, tmp_path: Path, spelling: str, replacement: str
    ):
        """A retired spelling no longer loads; the error names its replacement."""
        with pytest.raises(ValueError, match=repr(replacement)):
            self._load(tmp_path, f"name: x\nmodel_type: llm\nformat: {spelling}\n")

    def test_format_requires_model_type(self, tmp_path: Path):
        """A new-style shim cannot omit the category.

        Without this, ``format:`` would silently default to ``llm`` and an
        embedding shim that forgot ``model_type`` would load as a chat shim.
        """
        with pytest.raises(ValueError, match="model_type is required"):
            self._load(tmp_path, "name: x\nformat: chat_completions\n")

    @pytest.mark.parametrize(
        "content",
        [
            "name: x\nbase: openai_chat\n",
            "name: x\nbase: decision\n",
            "name: x\nbase: decision\nformat: systemone\n",
            "name: x\nmodel_type: decisions\nbase: decisions\nformat: systemone\n",
            "name: x\nmodel_type: llm\nformat: chat_completions\nbase: openai_chat\n",
        ],
    )
    def test_base_is_refused_with_format_and_model_type(
        self, tmp_path: Path, content: str
    ):
        """``base:`` was removed in 0.14.0, whatever sits beside it."""
        with pytest.raises(ValueError, match="'base:' was removed in 0.14.0") as exc:
            self._load(tmp_path, content)
        assert "format:" in str(exc.value) and "model_type:" in str(exc.value)

    def test_non_llm_pair(self, tmp_path: Path):
        shims = self._load(
            tmp_path, "name: x\nmodel_type: embeddings\nformat: openai\n"
        )
        assert shims[0].model_type == "embeddings"
        assert shims[0].format == "openai"

    def test_the_retired_type_spelling_is_rejected(self, tmp_path: Path):
        """``embedding`` is an error that names ``embeddings`` and the migrate command."""
        with pytest.raises(ValueError, match="'embeddings'") as info:
            self._load(tmp_path, "name: x\nmodel_type: embedding\nformat: openai\n")
        assert "llm-rosetta gateway migrate" in str(info.value)

    def test_mismatched_pair_is_refused(self, tmp_path: Path):
        with pytest.raises(ValueError, match="not a embeddings format"):
            self._load(
                tmp_path,
                "name: x\nmodel_type: embeddings\nformat: chat_completions\n",
            )

    def test_unknown_model_type_is_refused(self, tmp_path: Path):
        with pytest.raises(ValueError, match="unknown model_type"):
            self._load(
                tmp_path,
                "name: x\nmodel_type: speech\nformat: chat_completions\n",
            )

    def test_every_builtin_shim_declares_a_valid_pair(self):
        """The totality check behind "every shim speaks the pair".

        A per-file test cannot catch the shim that was left out of the sweep;
        iterating the registry can.  The registry's import-time check already
        pins the converter maps to the vocabulary, so membership in
        ``FORMATS_BY_TYPE[model_type]`` is what a load has to satisfy.
        """
        from llm_rosetta.model_vocabulary import FORMATS_BY_TYPE
        from llm_rosetta.shims import list_shims

        load_providers()
        shims = list_shims()
        assert shims, "the built-in shims did not register"
        for shim in shims:
            assert shim.format, shim.name
            assert shim.model_type in FORMATS_BY_TYPE, shim.name
            assert shim.format in FORMATS_BY_TYPE[shim.model_type], shim.name


class TestConnectionTokenCommand:
    """A shim can declare how it turns a stored credential into the upstream one.

    The exchange is a vendor fact (AskSage mints an access token from the
    account key, ALCF refreshes a Globus bearer token), so a shim that ships it
    is usable without the operator wiring ``token_command`` by hand.
    """

    def _load(self, tmp_path: Path, connection: str, extra: dict | None = None):
        d = tmp_path / "vendor"
        d.mkdir(exist_ok=True)
        for filename, content in (extra or {}).items():
            (d / filename).write_text(content)
        (d / "provider.yaml").write_text(
            f"name: vendor\nformat: chat_completions\nmodel_type: llm\nconnection:\n{connection}"
        )
        shims = load_providers_from_dir(tmp_path)
        assert len(shims) == 1
        return shims[0]

    def test_a_shipped_script_resolves_against_the_shim_directory(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n"
            "  token_command: [python3, token.py]\n",
            extra={"token.py": "print('tok')\n"},
        )

        assert shim.connection.token_command == (
            "python3",
            str((tmp_path / "vendor" / "token.py").resolve()),
        )

    def test_a_bare_name_that_is_not_shipped_stays_a_path_lookup(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n"
            "  token_command: [token-helper, --flag]\n",
        )

        assert shim.connection.token_command == ("token-helper", "--flag")

    def test_an_absolute_first_argument_is_left_alone(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n"
            "  token_command: [/opt/bin/token, --flag]\n",
        )

        assert shim.connection.token_command == ("/opt/bin/token", "--flag")

    @pytest.mark.parametrize("declaration", ["not-a-list", "[]", "[1, 2]", "['']"])
    def test_a_malformed_declaration_is_ignored(self, tmp_path, declaration):
        """The shim's other facts stay usable; a broken command is not fatal."""
        shim = self._load(
            tmp_path,
            f"  base_url: https://vendor.example/v1\n  token_command: {declaration}\n",
        )

        assert shim.connection.token_command is None

    def test_the_refresh_interval_is_parsed(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n"
            "  token_command: [token-helper]\n"
            "  token_refresh_interval: 7200\n",
        )

        assert shim.connection.token_refresh_interval == 7200

    def test_a_shim_without_a_command_declares_nothing(self, tmp_path):
        shim = self._load(tmp_path, "  base_url: https://vendor.example/v1\n")

        assert shim.connection.token_command is None
        assert shim.connection.token_refresh_interval is None


class TestConnectionSessionMeta:
    """A shim names the ``_meta`` its agent needs on every session call."""

    def _load(self, tmp_path: Path, connection: str):
        d = tmp_path / "vendor"
        d.mkdir()
        (d / "provider.yaml").write_text(
            f"name: vendor\nformat: acp\nmodel_type: llm\nconnection:\n{connection}"
        )
        shims = load_providers_from_dir(tmp_path)
        assert len(shims) == 1
        return shims[0]

    def test_a_declared_mapping_is_read(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n"
            "  acp_session_meta:\n"
            "    disableBuiltInTools: true\n",
        )

        assert shim.connection.acp_session_meta == {"disableBuiltInTools": True}

    def test_a_shim_without_one_declares_nothing(self, tmp_path):
        shim = self._load(tmp_path, "  base_url: https://vendor.example/v1\n")

        assert shim.connection.acp_session_meta is None

    def test_a_non_mapping_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="acp_session_meta must be a mapping"):
            self._load(
                tmp_path,
                "  base_url: https://vendor.example/v1\n"
                "  acp_session_meta: disableBuiltInTools\n",
            )

    def test_the_names_to_remove_are_read(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n"
            "  acp_env_unset: [ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL]\n",
        )

        assert shim.connection.acp_env_unset == (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
        )

    def test_a_shim_without_removals_declares_an_empty_tuple(self, tmp_path):
        shim = self._load(tmp_path, "  base_url: https://vendor.example/v1\n")

        assert shim.connection.acp_env_unset == ()

    @pytest.mark.parametrize("declaration", ["ANTHROPIC_API_KEY", "[]", "['']"])
    def test_a_malformed_removal_list_is_refused(self, tmp_path, declaration):
        with pytest.raises(ValueError, match="acp_env_unset"):
            self._load(
                tmp_path,
                f"  base_url: https://vendor.example/v1\n"
                f"  acp_env_unset: {declaration}\n",
            )


class TestClaudeCliConnection:
    """The ``claude_cli`` transport's connection block."""

    def _load(self, tmp_path, connection):
        d = tmp_path / "vendor"
        d.mkdir()
        (d / "provider.yaml").write_text(
            f"name: vendor\nformat: messages\nmodel_type: llm\nconnection:\n{connection}"
        )
        shims = load_providers_from_dir(tmp_path)
        assert len(shims) == 1
        return shims[0]

    def test_transport_options_are_read_whole(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n"
            "  transport: claude_cli\n"
            "  transport_options:\n"
            '    argv: ["claude"]\n'
            "    env:\n"
            '      CLAUDE_CODE_ENTRYPOINT: "llm-rosetta"\n'
            "    retries: 3\n",
        )

        assert shim.connection.transport == "claude_cli"
        assert shim.connection.transport_options == {
            "argv": ["claude"],
            "env": {"CLAUDE_CODE_ENTRYPOINT": "llm-rosetta"},
            "retries": 3,
        }

    def test_an_extension_transport_name_is_not_checked_by_the_loader(self, tmp_path):
        shim = self._load(
            tmp_path,
            "  base_url: https://vendor.example/v1\n  transport: some_future_lane\n",
        )

        assert shim.connection.transport == "some_future_lane"

    def test_a_shim_without_options_declares_none(self, tmp_path):
        shim = self._load(tmp_path, "  base_url: https://vendor.example/v1\n")

        assert shim.connection.transport_options is None

    @pytest.mark.parametrize("declaration", ["claude", "[argv]", "7"])
    def test_non_object_options_are_refused(self, tmp_path, declaration):
        with pytest.raises(ValueError, match="transport_options must be a mapping"):
            self._load(
                tmp_path,
                "  base_url: https://vendor.example/v1\n"
                f"  transport_options: {declaration}\n",
            )


class TestAuthExchange:
    """A shim can ship its credential exchange as code, not as an argv.

    An OAuth profile does not fit in ``connection.token_command``: it has an
    interactive first run, a rotating refresh token and a stored record.  The
    module form is the same declaration, so a shim ships one or the other.
    """

    def _write(self, tmp_path: Path, yaml_body: str, auth: str | None = None):
        d = tmp_path / "vendor"
        d.mkdir(exist_ok=True)
        if auth is not None:
            (d / "auth.py").write_text(textwrap.dedent(auth))
        (d / "provider.yaml").write_text(yaml_body)

    def test_a_shipped_exchange_is_attached(self, tmp_path):
        self._write(
            tmp_path,
            "name: vendor\nformat: chat_completions\nmodel_type: llm\n"
            "connection:\n  base_url: https://vendor.example/v1\n"
            "  token_refresh_interval: 1800\n",
            """
            from llm_rosetta.contracts.auth import BaseAuthExchange

            class Exchange(BaseAuthExchange):
                kind = "oauth"

                async def credential(self, ctx):
                    return "access-token"

            EXCHANGE = Exchange()
            """,
        )

        shims = load_providers_from_dir(tmp_path)

        assert len(shims) == 1
        assert shims[0].auth is not None
        assert shims[0].auth.kind == "oauth"
        assert shims[0].connection.token_refresh_interval == 1800

    def test_a_shim_without_a_module_attaches_nothing(self, tmp_path):
        self._write(
            tmp_path,
            "name: vendor\nformat: chat_completions\nmodel_type: llm\n"
            "connection:\n  base_url: https://vendor.example/v1\n",
        )

        assert load_providers_from_dir(tmp_path)[0].auth is None

    def test_a_module_without_an_exchange_attaches_nothing(self, tmp_path):
        self._write(
            tmp_path,
            "name: vendor\nformat: chat_completions\nmodel_type: llm\n"
            "connection:\n  base_url: https://vendor.example/v1\n",
            "HELPERS = ()\n",
        )

        assert load_providers_from_dir(tmp_path)[0].auth is None

    def test_an_exchange_without_credential_is_rejected(self, tmp_path):
        self._write(
            tmp_path,
            "name: vendor\nformat: chat_completions\nmodel_type: llm\n"
            "connection:\n  base_url: https://vendor.example/v1\n",
            "EXCHANGE = object()\n",
        )

        with pytest.raises(ValueError, match="must implement credential"):
            load_providers_from_dir(tmp_path)

    def test_both_forms_at_once_is_rejected(self, tmp_path):
        """One slot, one declaration: the loader refuses to pick a winner."""
        self._write(
            tmp_path,
            "name: vendor\nformat: chat_completions\nmodel_type: llm\n"
            "connection:\n  base_url: https://vendor.example/v1\n"
            "  token_command: [token-helper]\n",
            """
            class Exchange:
                kind = "oauth"

                async def credential(self, ctx):
                    return "access-token"

            EXCHANGE = Exchange()
            """,
        )

        with pytest.raises(
            ValueError, match="both auth.py and connection.token_command"
        ):
            load_providers_from_dir(tmp_path)

    def test_a_broken_module_is_not_fatal_for_a_tolerant_scan(self, tmp_path):
        """An external source degrades to a warning, like a broken transforms.py."""
        self._write(
            tmp_path,
            "name: vendor\nformat: chat_completions\nmodel_type: llm\n"
            "connection:\n  base_url: https://vendor.example/v1\n",
            "raise RuntimeError('boom')\n",
        )

        assert load_providers_from_dir(tmp_path, on_error="warn") == []


def _exchange_source(kind: str = "oauth") -> str:
    """A minimal ``auth.py`` body the loader accepts."""
    return (
        "from llm_rosetta.contracts.auth import BaseAuthExchange\n"
        "\n"
        "class Exchange(BaseAuthExchange):\n"
        f'    kind = "{kind}"\n'
        "\n"
        "    async def credential(self, ctx):\n"
        '        return "access-token"\n'
        "\n"
        "EXCHANGE = Exchange()\n"
    )


class TestModelLimits:
    """A shim states the token limits of its vendor's models.

    The listing a vendor serves often carries no context window (OpenAI's
    answers an id and little else), so a shim declares the figure itself and a
    host may advertise it.  The table is a fact about the vendor's models, so a
    vendor manifest states it once and a leaf merges over it.
    """

    def _vendor(
        self, tmp_path: Path, manifest: str | None, leaves: dict[str, str]
    ) -> Path:
        vendor = tmp_path / "acme"
        for name, body in leaves.items():
            leaf = vendor / name
            leaf.mkdir(parents=True, exist_ok=True)
            (leaf / "provider.yaml").write_text(textwrap.dedent(body))
        if manifest is not None:
            (vendor / "provider.yaml").write_text(textwrap.dedent(manifest))
        return vendor

    @staticmethod
    def _leaf(name: str, extra: str = "") -> str:
        return (
            "name: acme_"
            + name
            + "\nmodel_type: llm\nformat: chat_completions\n"
            + textwrap.dedent(extra)
        )

    def test_a_leaf_declares_the_limits_of_its_models(self, tmp_path):
        self._vendor(
            tmp_path,
            None,
            {
                "a": self._leaf(
                    "a",
                    "model_limits:\n"
                    "  model-one:\n    context_window: 200000\n"
                    "    max_output_tokens: 64000\n",
                )
            },
        )

        (shim,) = load_providers_from_dir(tmp_path)

        assert shim.model_limits is not None
        limits = shim.model_limits["model-one"]
        assert limits.context_window == 200000
        assert limits.max_output_tokens == 64000

    def test_a_model_may_declare_one_limit(self, tmp_path):
        self._vendor(
            tmp_path,
            None,
            {"a": self._leaf("a", "model_limits:\n  m:\n    max_output_tokens: 8\n")},
        )

        (shim,) = load_providers_from_dir(tmp_path)

        assert shim.model_limits is not None
        assert shim.model_limits["m"].context_window is None
        assert shim.model_limits["m"].max_output_tokens == 8

    def test_a_string_of_digits_is_accepted(self, tmp_path):
        self._vendor(
            tmp_path,
            None,
            {
                "a": self._leaf(
                    "a", 'model_limits:\n  m:\n    context_window: "128000"\n'
                )
            },
        )

        (shim,) = load_providers_from_dir(tmp_path)

        assert shim.model_limits is not None
        assert shim.model_limits["m"].context_window == 128000

    def test_no_block_declares_nothing(self, tmp_path):
        self._vendor(tmp_path, None, {"a": self._leaf("a")})

        (shim,) = load_providers_from_dir(tmp_path)

        assert shim.model_limits is None

    def test_the_vendor_manifest_supplies_every_leaf(self, tmp_path):
        self._vendor(
            tmp_path,
            "model_limits:\n  shared-model:\n    context_window: 1000\n",
            {"a": self._leaf("a"), "b": self._leaf("b")},
        )

        shims = load_providers_from_dir(tmp_path)

        windows = []
        for shim in shims:
            assert shim.model_limits is not None
            windows.append(shim.model_limits["shared-model"].context_window)
        assert windows == [1000, 1000]

    def test_a_leaf_merges_over_the_vendor_field_by_field(self, tmp_path):
        self._vendor(
            tmp_path,
            "model_limits:\n"
            "  shared-model:\n"
            "    context_window: 1000\n"
            "    max_output_tokens: 100\n",
            {
                "a": self._leaf("a"),
                "b": self._leaf(
                    "b", "model_limits:\n  shared-model:\n    context_window: 2000\n"
                ),
            },
        )

        shims = {s.name: s for s in load_providers_from_dir(tmp_path)}

        a_limits = shims["acme_a"].model_limits
        b_limits = shims["acme_b"].model_limits
        assert a_limits is not None and b_limits is not None
        assert a_limits["shared-model"].context_window == 1000
        merged = b_limits["shared-model"]
        assert merged.context_window == 2000
        assert merged.max_output_tokens == 100

    def test_a_leaf_adds_a_model_the_vendor_does_not_have(self, tmp_path):
        self._vendor(
            tmp_path,
            "model_limits:\n  vendor-model:\n    context_window: 10\n",
            {
                "a": self._leaf(
                    "a", "model_limits:\n  lane-model:\n    context_window: 20\n"
                )
            },
        )

        (shim,) = load_providers_from_dir(tmp_path)

        assert shim.model_limits is not None
        assert set(shim.model_limits.keys()) == {"vendor-model", "lane-model"}

    @pytest.mark.parametrize("bad", [0, -1, True, 1.5, "many"])
    def test_an_invalid_value_is_refused_with_its_path(self, tmp_path, bad):
        self._vendor(
            tmp_path,
            None,
            {"a": self._leaf("a", f"model_limits:\n  m:\n    context_window: {bad}\n")},
        )

        with pytest.raises(ValueError, match=r"model_limits\.m\.context_window"):
            load_providers_from_dir(tmp_path)

    def test_an_unknown_key_inside_a_model_is_refused(self, tmp_path):
        self._vendor(
            tmp_path,
            None,
            {"a": self._leaf("a", "model_limits:\n  m:\n    context: 5\n")},
        )

        with pytest.raises(ValueError, match="model_limits.m may declare"):
            load_providers_from_dir(tmp_path)

    def test_a_non_mapping_block_is_refused(self, tmp_path):
        self._vendor(tmp_path, None, {"a": self._leaf("a", "model_limits: 5\n")})

        with pytest.raises(ValueError, match="model_limits must be a mapping"):
            load_providers_from_dir(tmp_path)


class TestVendorManifest:
    """A vendor declares its shared connection defaults once, beside its leaves.

    Authentication is a provider fact, not a per-dialect one: ALCF mints one
    Globus token for three clusters, AskSage one access token for four
    dialects.  The manifest is optional and may declare any subset; a leaf
    overrides any field it names, so a vendor whose lanes differ (a different
    ``base_url`` per cluster) keeps the difference where it belongs.
    """

    def _vendor(
        self,
        tmp_path: Path,
        manifest: str | None,
        leaves: dict[str, str],
    ) -> Path:
        vendor = tmp_path / "acme"
        for name, body in leaves.items():
            leaf = vendor / name
            leaf.mkdir(parents=True, exist_ok=True)
            (leaf / "provider.yaml").write_text(textwrap.dedent(body))
        if manifest is not None:
            (vendor / "provider.yaml").write_text(textwrap.dedent(manifest))
        return vendor

    @staticmethod
    def _leaf(name: str, extra: str = "") -> str:
        return f"name: acme_{name}\nmodel_type: llm\nformat: chat_completions\n" + (
            f"connection:\n{extra}" if extra else ""
        )

    def test_the_manifest_supplies_every_leaf(self, tmp_path):
        self._vendor(
            tmp_path,
            "connection:\n  api_key_env: ACME_KEY\n",
            {"a": self._leaf("a"), "b": self._leaf("b")},
        )

        shims = load_providers_from_dir(tmp_path)

        assert [s.connection.api_key_env for s in shims] == ["ACME_KEY", "ACME_KEY"]
        assert all(s.manifest is not None for s in shims)

    def test_a_leaf_overrides_the_manifest(self, tmp_path):
        """The ALCF/AskSage shape: shared credential, per-lane transport."""
        self._vendor(
            tmp_path,
            "connection:\n"
            "  base_url: https://shared.example\n"
            "  auth_header: x-api-key\n"
            "  headers:\n"
            '    X-Shared: "1"\n',
            {
                "a": self._leaf("a"),
                "b": self._leaf(
                    "b",
                    "  base_url: https://b.example\n"
                    "  auth_header: x-access-tokens\n"
                    "  headers:\n"
                    '    X-Lane: "2"\n',
                ),
            },
        )

        shims = {s.name: s for s in load_providers_from_dir(tmp_path)}

        assert shims["acme_a"].connection.base_url == "https://shared.example"
        assert shims["acme_a"].connection.auth_header == "x-api-key"
        assert shims["acme_b"].connection.base_url == "https://b.example"
        assert shims["acme_b"].connection.auth_header == "x-access-tokens"
        assert shims["acme_a"].connection.headers == {"X-Shared": "1"}
        assert shims["acme_b"].connection.headers == {"X-Shared": "1", "X-Lane": "2"}

    def test_transport_options_merge_per_key_and_replace_nested_values(self, tmp_path):
        self._vendor(
            tmp_path,
            "connection:\n"
            "  transport: claude_cli\n"
            "  transport_options:\n"
            '    argv: ["claude"]\n'
            "    env:\n"
            '      A: "1"\n'
            '      B: "2"\n',
            {
                "a": self._leaf("a"),
                "b": self._leaf(
                    "b",
                    '  transport_options:\n    args: ["--x"]\n    env:\n      A: "9"\n',
                ),
            },
        )

        shims = {s.name: s for s in load_providers_from_dir(tmp_path)}

        assert shims["acme_a"].connection.transport_options == {
            "argv": ["claude"],
            "env": {"A": "1", "B": "2"},
        }
        assert shims["acme_b"].connection.transport_options == {
            "argv": ["claude"],
            "args": ["--x"],
            "env": {"A": "9"},
        }

    def test_the_manifest_declares_the_allowance_once(self, tmp_path):
        """An allowance is an account fact: one control plane, every lane."""
        self._vendor(
            tmp_path,
            "quota:\n  probe: acme\n  url: https://control.acme.example\n",
            {"a": self._leaf("a"), "b": self._leaf("b")},
        )

        shims = load_providers_from_dir(tmp_path)

        assert [s.quota and s.quota.probe for s in shims] == ["acme", "acme"]
        assert [s.quota and s.quota.url for s in shims] == [
            "https://control.acme.example",
            "https://control.acme.example",
        ]

    def test_a_leaf_overrides_one_field_of_the_allowance(self, tmp_path):
        """The merge is per field, like the connection block."""
        self._vendor(
            tmp_path,
            "quota:\n  probe: acme\n  url: https://control.acme.example\n"
            "  interval: 0\n",
            {
                "a": self._leaf("a"),
                "b": self._leaf("b") + "quota:\n  interval: 600\n",
            },
        )

        shims = load_providers_from_dir(tmp_path)

        assert [s.quota and s.quota.interval for s in shims] == [0, 600]
        assert all(
            s.quota is not None and s.quota.url == "https://control.acme.example"
            for s in shims
        )

    def test_an_allowance_that_is_not_a_mapping_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="quota must be a mapping"):
            self._vendor(
                tmp_path,
                "quota: every five hours\n",
                {"a": self._leaf("a")},
            )

            load_providers_from_dir(tmp_path)

    def test_a_leaf_quota_that_is_not_a_mapping_is_refused(self, tmp_path):
        """A typo must not read as "inherit the vendor's declaration"."""
        with pytest.raises(ValueError, match="quota must be a mapping"):
            self._vendor(
                tmp_path,
                "quota:\n  probe: acme\n",
                {"a": self._leaf("a") + "quota: [1, 2]\n"},
            )

            load_providers_from_dir(tmp_path)

    def test_a_local_usage_command_is_declared_under_the_allowance(self, tmp_path):
        """An agent lane's vendor CLI is the only source of its allowance."""
        self._vendor(
            tmp_path,
            "quota:\n"
            "  probe: acme\n"
            "  local:\n"
            '    argv: ["{acp_argv0}", "-p", "/usage"]\n'
            "    env:\n"
            '      ACME_HOME: "{acp_home}"\n'
            "    timeout: 45\n",
            {"a": self._leaf("a")},
        )

        shim = load_providers_from_dir(tmp_path)[0]

        assert shim.quota is not None
        assert shim.quota.local_argv == ("{acp_argv0}", "-p", "/usage")
        assert shim.quota.local_env == {"ACME_HOME": "{acp_home}"}
        assert shim.quota.local_timeout == 45.0

    def test_an_allowance_without_a_local_command_has_no_argv(self, tmp_path):
        self._vendor(
            tmp_path,
            "quota:\n  probe: acme\n  url: https://control.acme.example\n",
            {"a": self._leaf("a")},
        )

        shim = load_providers_from_dir(tmp_path)[0]

        assert shim.quota is not None
        assert shim.quota.local_argv == ()
        assert shim.quota.local_env == {}
        assert shim.quota.local_timeout == 30.0

    @pytest.mark.parametrize(
        ("local", "message"),
        [
            ("local: [agy, -p]\n", "quota.local must be a mapping"),
            ("local:\n  argv: []\n", "quota.local.argv must be a non-empty list"),
            ("local:\n  argv: [agy, 3]\n", "quota.local.argv must be a non-empty list"),
            (
                "local:\n  argv: [agy]\n  env: [ACME_HOME]\n",
                "quota.local.env must map environment names to strings",
            ),
            (
                "local:\n  argv: [agy]\n  env:\n    ACME_HOME: 7\n",
                "quota.local.env must map environment names to strings",
            ),
            (
                "local:\n  argv: [agy]\n  timeout: 0\n",
                "quota.local.timeout must be a positive number",
            ),
        ],
    )
    def test_a_malformed_local_command_is_refused(self, tmp_path, local, message):
        self._vendor(
            tmp_path,
            "quota:\n  probe: acme\n" + textwrap.indent(local, "  "),
            {"a": self._leaf("a")},
        )

        with pytest.raises(ValueError, match=message):
            load_providers_from_dir(tmp_path)

    def test_a_local_command_without_a_probe_is_refused(self, tmp_path):
        """A command with no decoder would be declared and never read."""
        self._vendor(
            tmp_path,
            "quota:\n  local:\n    argv: [agy]\n",
            {"a": self._leaf("a")},
        )

        with pytest.raises(ValueError, match="quota.local needs quota.probe"):
            load_providers_from_dir(tmp_path)

    def test_a_vendor_without_a_manifest_still_loads(self, tmp_path):
        """The manifest is optional: an existing third-party shim keeps working."""
        self._vendor(
            tmp_path,
            None,
            {"a": self._leaf("a", "  api_key_env: ACME_KEY\n")},
        )

        shim = load_providers_from_dir(tmp_path)[0]

        assert shim.connection.api_key_env == "ACME_KEY"
        assert shim.manifest is None

    def test_a_partial_manifest_leaves_the_rest_to_the_leaf(self, tmp_path):
        self._vendor(
            tmp_path,
            "connection:\n  api_key_env: ACME_KEY\n",
            {"a": self._leaf("a", "  base_url: https://a.example\n")},
        )

        shim = load_providers_from_dir(tmp_path)[0]

        assert shim.connection.api_key_env == "ACME_KEY"
        assert shim.connection.base_url == "https://a.example"

    def test_the_manifest_command_resolves_at_the_vendor_root(self, tmp_path):
        vendor = self._vendor(
            tmp_path,
            "connection:\n  token_command: [python3, token.py]\n",
            {"a": self._leaf("a")},
        )
        (vendor / "token.py").write_text("print('tok')\n")

        shim = load_providers_from_dir(tmp_path)[0]

        assert shim.connection.token_command == (
            "python3",
            str((vendor / "token.py").resolve()),
        )

    def test_a_leaf_command_resolves_against_the_leaf(self, tmp_path):
        """An override is the leaf's own file, not the vendor's."""
        vendor = self._vendor(
            tmp_path,
            "connection:\n  token_command: [python3, token.py]\n",
            {
                "a": self._leaf("a"),
                "b": self._leaf("b", "  token_command: [python3, token.py]\n"),
            },
        )
        (vendor / "token.py").write_text("print('shared')\n")
        (vendor / "b" / "token.py").write_text("print('own')\n")

        shims = {s.name: s for s in load_providers_from_dir(tmp_path)}

        assert shims["acme_a"].connection.token_command == (
            "python3",
            str((vendor / "token.py").resolve()),
        )
        assert shims["acme_b"].connection.token_command == (
            "python3",
            str((vendor / "b" / "token.py").resolve()),
        )

    def test_the_vendor_exchange_reaches_every_leaf(self, tmp_path):
        vendor = self._vendor(
            tmp_path,
            "connection:\n  api_key_env: ACME_KEY\n",
            {"a": self._leaf("a"), "b": self._leaf("b")},
        )
        (vendor / "auth.py").write_text(_exchange_source())

        shims = load_providers_from_dir(tmp_path)

        assert [getattr(s.auth, "kind", None) for s in shims] == ["oauth", "oauth"]

    def test_a_leaf_exchange_beside_the_vendor_one_is_rejected(self, tmp_path):
        """One exchange per vendor: two would leave the loader picking a winner."""
        vendor = self._vendor(tmp_path, "", {"a": self._leaf("a")})
        (vendor / "auth.py").write_text(_exchange_source())
        (vendor / "a" / "auth.py").write_text(_exchange_source("device"))

        with pytest.raises(ValueError, match="declares one exchange"):
            load_providers_from_dir(tmp_path)

    def test_a_vendor_exchange_beside_a_manifest_command_is_rejected(self, tmp_path):
        vendor = self._vendor(
            tmp_path,
            "connection:\n  token_command: [token-helper]\n",
            {"a": self._leaf("a")},
        )
        (vendor / "auth.py").write_text(_exchange_source())

        with pytest.raises(
            ValueError, match="both auth.py and connection.token_command"
        ):
            load_providers_from_dir(tmp_path)

    def test_a_manifest_may_not_carry_shim_facts(self, tmp_path):
        """A manifest is vendor defaults; a shim's own facts are a mistake."""
        self._vendor(
            tmp_path,
            "tools:\n  custom_tools: true\n",
            {"a": self._leaf("a")},
        )

        with pytest.raises(ValueError, match="vendor manifest may declare"):
            load_providers_from_dir(tmp_path)

    def test_the_manifest_supplies_the_vendor_identity(self, tmp_path):
        """Mark and grouping describe the vendor, so they are declared once."""
        self._vendor(
            tmp_path,
            "logo: https://example.com/acme.svg\ngroup: acme\ngroup_label: ACME\n",
            {"a": self._leaf("a"), "b": self._leaf("b")},
        )

        shims = load_providers_from_dir(tmp_path)

        assert [s.logo for s in shims] == ["https://example.com/acme.svg"] * 2
        assert [s.group for s in shims] == ["acme", "acme"]
        assert [s.group_label for s in shims] == ["ACME", "ACME"]

    def test_a_leaf_overrides_the_vendor_identity(self, tmp_path):
        """A lane may still state its own mark, and keeps it."""
        self._vendor(
            tmp_path,
            "logo: https://example.com/acme.svg\ngroup: acme\n",
            {"a": self._leaf("a"), "b": self._leaf("b", extra="")},
        )
        (tmp_path / "acme" / "b" / "provider.yaml").write_text(
            "name: acme_b\nmodel_type: llm\nformat: chat_completions\n"
            "logo: https://example.com/acme-b.svg\n"
        )

        by_name = {s.name: s for s in load_providers_from_dir(tmp_path)}

        assert by_name["acme_a"].logo == "https://example.com/acme.svg"
        assert by_name["acme_b"].logo == "https://example.com/acme-b.svg"
        assert by_name["acme_b"].group == "acme"

    @pytest.mark.parametrize("key", ["logo", "group", "group_label"])
    def test_a_vendor_field_must_be_a_string(self, tmp_path, key):
        self._vendor(
            tmp_path,
            f"{key}: [1, 2]\n",
            {"a": self._leaf("a")},
        )

        with pytest.raises(ValueError, match=f"{key} must be a string"):
            load_providers_from_dir(tmp_path)

    def test_a_manifest_connection_key_must_be_known(self, tmp_path):
        """A typo would drop the value for every lane at once, silently."""
        self._vendor(
            tmp_path,
            "connection:\n  api_key_envs: ACME_KEY\n",
            {"a": self._leaf("a")},
        )

        with pytest.raises(ValueError, match="unknown connection key"):
            load_providers_from_dir(tmp_path)

    def test_a_manifest_is_not_a_shim(self):
        """``openai/provider.yaml`` must not register as a provider ``openai``."""
        load_providers()

        assert "openai" not in {s.name for s in list_shims()}
        assert get_shim("openai--chat_completions") is not None

    def test_a_broken_manifest_skips_only_its_vendor(self, tmp_path):
        self._vendor(
            tmp_path,
            "tools:\n  custom_tools: true\n",
            {"a": self._leaf("a")},
        )
        good = tmp_path / "other"
        (good / "leaf").mkdir(parents=True)
        (good / "leaf" / "provider.yaml").write_text(
            "name: other--chat_completions\nmodel_type: llm\nformat: chat_completions\n"
        )

        shims = load_providers_from_dir(tmp_path, on_error="warn")

        assert [s.name for s in shims] == ["other--chat_completions"]


class TestDeclaredFields:
    """A shim states its credential inputs in YAML, not in the gateway.

    The panel renders one input per entry beside the key, so a vendor that
    needs more than the key gets a usable form without a gateway or panel
    change.  The declaration is data, so the loader validates it strictly: a
    typo is a load-time error rather than an input that silently never appears.
    """

    @staticmethod
    def _vendor(tmp_path: Path, manifest: str, leaf_extra: str = "") -> Path:
        vendor = tmp_path / "acme"
        leaf = vendor / "llm"
        leaf.mkdir(parents=True)
        (leaf / "provider.yaml").write_text(
            "name: acme--chat_completions\n"
            "model_type: llm\n"
            "format: chat_completions\n" + textwrap.dedent(leaf_extra)
        )
        (vendor / "provider.yaml").write_text(textwrap.dedent(manifest))
        return vendor

    def test_a_vendor_declares_the_input_every_lane_inherits(self, tmp_path):
        """AskSage's shape: one account email, four dialects."""
        self._vendor(
            tmp_path,
            "fields:\n"
            "  - key: email\n"
            "    label: Account email\n"
            "    placeholder: you@example.gov\n"
            "    help: The address the key belongs to.\n"
            "    required: true\n",
        )

        shim = load_providers_from_dir(tmp_path)[0]

        assert shim.fields == (
            {
                "key": "email",
                "label": "Account email",
                "placeholder": "you@example.gov",
                "help": "The address the key belongs to.",
                "required": True,
            },
        )

    def test_a_leaf_adds_a_field_and_overrides_the_vendors_wording(self, tmp_path):
        self._vendor(
            tmp_path,
            "fields:\n  - key: email\n    label: Account\n",
            "fields:\n"
            "  - key: account\n"
            "    label: Account id\n"
            "  - key: email\n"
            "    label: Email address\n",
        )

        shim = load_providers_from_dir(tmp_path)[0]

        # The vendor's order first, the leaf's extra row after it, one row per
        # key.
        assert [(f["key"], f["label"]) for f in shim.fields] == [
            ("email", "Email address"),
            ("account", "Account id"),
        ]

    def test_a_shim_without_a_declaration_carries_none(self, tmp_path):
        self._vendor(tmp_path, "connection:\n  api_key_env: ACME_KEY\n")

        assert load_providers_from_dir(tmp_path)[0].fields == ()

    @pytest.mark.parametrize(
        ("block", "message"),
        [
            ("fields: acme\n", "fields must be a list of mappings"),
            ("fields:\n  - acme\n", "every fields entry must be a mapping"),
            ("fields:\n  - label: Account\n", "declares no key"),
            ("fields:\n  - key: email\n", "declares no label"),
            (
                "fields:\n  - key: email\n    label: A\n  - key: email\n    label: B\n",
                "declared twice",
            ),
            (
                "fields:\n  - key: email\n    label: A\n    help: [1]\n",
                "non-string help",
            ),
            (
                "fields:\n  - key: email\n    label: A\n    required: 1\n",
                "non-boolean required",
            ),
            (
                # ``secret`` was advertised once and would do nothing: the
                # value goes into the entry, so it is never a treasure.  A
                # declaration that names it must not load and then render
                # nothing.
                "fields:\n  - key: email\n    label: A\n    secret: true\n",
                "which this schema does not define",
            ),
            (
                "fields:\n  - key: bad key\n    label: A\n",
                "is not a plain identifier",
            ),
            (
                "fields:\n  - key: email\n    label: A\n    help: " + "x" * 201 + "\n",
                "help longer than 200",
            ),
        ],
    )
    def test_a_broken_declaration_is_a_load_error(self, tmp_path, block, message):
        self._vendor(tmp_path, block)

        with pytest.raises(ValueError, match=message):
            load_providers_from_dir(tmp_path)

    def test_more_inputs_than_the_panel_renders_is_a_load_error(self, tmp_path):
        """A block the loader accepts and the panel truncates is a silent loss."""
        block = "fields:\n" + "".join(
            f"  - key: f{n}\n    label: Field {n}\n" for n in range(9)
        )
        self._vendor(tmp_path, block)

        with pytest.raises(ValueError, match="at most 8"):
            load_providers_from_dir(tmp_path)

    def test_a_leaf_that_reworks_one_attribute_keeps_the_vendors_rest(self, tmp_path):
        """Merging entries wholesale drops a help text the vendor wrote once."""
        self._vendor(
            tmp_path,
            "fields:\n"
            "  - key: email\n"
            "    label: Account\n"
            "    help: The address the key belongs to.\n"
            "    required: true\n",
            "fields:\n  - key: email\n    label: Email address\n",
        )

        shim = load_providers_from_dir(tmp_path)[0]

        assert shim.fields == (
            {
                "key": "email",
                "label": "Email address",
                "help": "The address the key belongs to.",
                "required": True,
            },
        )


class TestBuiltinModelLimits:
    """The vendors that publish no limits declare them in their manifest."""

    @pytest.fixture(autouse=True)
    def _loaded(self):
        load_providers()
        yield
        _reset_registry()
        load_providers()

    def test_openai_declares_a_window_and_a_cap(self):
        shim = get_shim("openai--chat_completions")
        assert shim is not None and shim.model_limits is not None
        limits = shim.model_limits["gpt-5"]
        assert limits.context_window == 400000
        assert limits.max_output_tokens == 128000

    def test_the_openai_table_reaches_the_responses_lane_too(self):
        shim = get_shim("openai--open_responses")
        assert shim is not None and shim.model_limits is not None
        assert shim.model_limits["gpt-4o"].context_window == 128000

    def test_minimax_declares_its_models(self):
        shim = get_shim("minimax--chat_completions")
        assert shim is not None and shim.model_limits is not None
        assert shim.model_limits["minimax-m3"].context_window == 1_000_000

    def test_every_declared_value_is_a_positive_integer(self):
        for name in ("openai--chat_completions", "minimax--chat_completions"):
            shim = get_shim(name)
            assert shim is not None and shim.model_limits is not None
            for limits in shim.model_limits.values():
                for value in (limits.context_window, limits.max_output_tokens):
                    assert value is None or (isinstance(value, int) and value > 0)


class TestBuiltinVendorManifests:
    """The shipped tree keeps one credential declaration per vendor."""

    @staticmethod
    def _vendors() -> list[Path]:
        from llm_rosetta.shims import builtin as providers_mod

        root = providers_mod._PROVIDERS_DIR
        return [
            d
            for d in sorted(root.iterdir())
            if d.is_dir() and not d.name.startswith(("_", "."))
        ]

    def test_every_builtin_vendor_declares_a_manifest(self):
        missing = [
            d.name for d in self._vendors() if not (d / "provider.yaml").exists()
        ]
        assert missing == []

    def test_no_builtin_leaf_declares_a_credential(self):
        """The copies must not come back: the manifest is the only home."""
        from llm_rosetta._vendor.yaml import load as yaml_load

        credential_keys = {
            "api_key_env",
            "default_api_key_env",
            "keyless",
            "token_command",
            "token_command_env",
            "token_refresh_interval",
        }
        offenders: list[str] = []
        for vendor in self._vendors():
            manifest = vendor / "provider.yaml"
            for leaf in sorted(vendor.rglob("provider.yaml")):
                if leaf == manifest:
                    continue
                cfg = yaml_load(leaf.read_text(encoding="utf-8")) or {}
                declared = credential_keys & set(cfg)
                declared |= credential_keys & set(cfg.get("connection") or {})
                if declared:
                    offenders.append(f"{leaf}: {', '.join(sorted(declared))}")
                if (leaf.parent / "auth.py").exists():
                    offenders.append(f"{leaf.parent}: auth.py")
        assert offenders == []


def _snapshot_rows() -> list[dict]:
    """The registry facts a directory move must not change.

    Built-ins only.  ``load_providers()`` also registers every installed
    extension, so the registry it returns depends on which extensions happen
    to be installed — and this test is about the tree, not the machine.  An
    extension shim is identified by the extension that registered it;
    regenerating the snapshot on a machine with an extension installed must not
    add its rows.
    """
    from llm_rosetta.shims import list_shims
    from llm_rosetta.shims._loader import plugin_source

    load_providers()
    return [
        {
            "name": s.name,
            "model_type": s.model_type,
            "format": s.format,
            "base_url": s.connection.base_url,
            "api_key_env": s.connection.api_key_env,
            "default_path": s.connection.default_path,
            "group": s.group,
            "group_label": s.group_label,
            "display_name": s.display_name,
            "free_source": s.free_source,
        }
        for s in sorted(list_shims(), key=lambda s: s.name)
        if plugin_source(s.name) is None
    ]


class TestBuiltinRegistrySnapshot:
    """Where a built-in shim sits must not change what the registry says.

    The snapshot was recorded from the tree before the model-type layout
    landed, so the expectation is the *old* tree's registry and this tree has
    to reproduce it.  Regenerate it deliberately, never to make a red test
    green:

        SHIM_SNAPSHOT_REGEN=1 pytest \
            tests/test_shim_loader.py::TestBuiltinRegistrySnapshot
    """

    def test_the_registry_matches_the_committed_snapshot(self):
        actual = _snapshot_rows()
        if os.environ.get("SHIM_SNAPSHOT_REGEN"):
            SNAPSHOT_PATH.write_text(
                json.dumps(actual, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            pytest.skip("snapshot regenerated")
        expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        assert actual == expected

    def test_an_installed_plugin_is_not_recorded(self, monkeypatch):
        """The snapshot records the tree, so a plugin row must never land in it.

        Regenerating on a machine with a shim package installed is how the
        three ``opendesign--*`` rows got in, and every clean run then saw a
        registry one plugin short of the snapshot.  Filtering by the
        distribution that registered the shim is what keeps the two runs
        equal; this proves the filter is applied, not merely written.
        """
        real = providers_mod.plugin_source
        monkeypatch.setattr(
            providers_mod,
            "plugin_source",
            lambda n: "fake-shim 1.0" if n == "openai--chat_completions" else real(n),
        )
        names = [row["name"] for row in _snapshot_rows()]
        assert names, "the tree still has shims"
        assert "openai--chat_completions" not in names


class TestModelTypeDirectories:
    """A vendor groups its shims by model type, and the path is checked.

    The type directory is named after the endpoint the type serves
    (``embeddings``, ``rerank``, ``decisions``), not after the registry key,
    so the loader derives its mapping from the one model-type tuple.  Chat
    keeps the format level because a vendor serves several chat dialects; a
    non-chat vendor normally serves one, so the type directory is the leaf.
    """

    @staticmethod
    def _write(root: Path, rel: str, name: str, model_type: str, fmt: str) -> Path:
        d = root / rel
        d.mkdir(parents=True)
        (d / "provider.yaml").write_text(
            f"name: {name}\nmodel_type: {model_type}\nformat: {fmt}\n",
            encoding="utf-8",
        )
        return d

    def test_the_type_dirs_are_the_canonical_model_types(self):
        """The loader's directory map is derived, never a second vocabulary."""
        from llm_rosetta.model_types import MODEL_TYPES

        assert _TYPE_DIRS == {model_type: model_type for model_type in MODEL_TYPES}

    def test_the_type_directory_can_hold_the_leaf(self, tmp_path: Path):
        self._write(
            tmp_path, "cohere/embeddings", "cohere--embedding", "embeddings", "cohere"
        )
        (shim,) = load_providers_from_dir(tmp_path)
        assert shim.model_type == "embeddings"
        assert shim.format == "cohere"

    def test_the_type_directory_can_group_format_leaves(self, tmp_path: Path):
        self._write(
            tmp_path,
            "openai/llm/chat_completions",
            "openai--chat_completions",
            "llm",
            "chat_completions",
        )
        self._write(
            tmp_path,
            "openai/llm/open_responses",
            "openai--open_responses",
            "llm",
            "open_responses",
        )
        shims = load_providers_from_dir(tmp_path)
        assert {s.name for s in shims} == {
            "openai--chat_completions",
            "openai--open_responses",
        }

    def test_a_mismatch_names_the_directory_and_the_declaration(self, tmp_path: Path):
        self._write(
            tmp_path, "vendor/embeddings", "vendor--x", "llm", "chat_completions"
        )
        with pytest.raises(ValueError, match=r"'embeddings'.*model_type='llm'"):
            load_providers_from_dir(tmp_path)

    def test_a_legacy_format_directory_still_loads(self, tmp_path: Path):
        """``embedding/`` is a format directory, not the ``embeddings`` level."""
        self._write(
            tmp_path, "vendor/embedding", "vendor--embedding", "embeddings", "openai"
        )
        (shim,) = load_providers_from_dir(tmp_path)
        assert shim.name == "vendor--embedding"

    def test_a_legacy_group_still_loads(self, tmp_path: Path):
        self._write(
            tmp_path,
            "vendor/chat_completions",
            "vendor--chat_completions",
            "llm",
            "chat_completions",
        )
        (shim,) = load_providers_from_dir(tmp_path)
        assert shim.format == "chat_completions"

    def test_every_builtin_sits_under_its_model_type(self):
        import llm_rosetta.shims.builtin as providers_mod
        from llm_rosetta._vendor.yaml import load as yaml_load

        root = Path(providers_mod.__file__).parent
        paths = sorted(root.glob("*/*/provider.yaml")) + sorted(
            root.glob("*/*/*/provider.yaml")
        )
        assert paths
        for path in paths:
            rel = path.relative_to(root).parts
            assert rel[1] in _TYPE_DIRS, path
            cfg = yaml_load(path.read_text(encoding="utf-8"))
            assert _TYPE_DIRS[rel[1]] == cfg["model_type"], path


class TestTypeParams:
    """A shim may declare its own type's request defaults.

    The keys are IR field names, so the target converter writes them; only
    fields measured against the live endpoint belong in the whitelist.
    """

    @staticmethod
    def _load(tmp_path: Path, body: str):
        leaf = tmp_path / "leaf"
        leaf.mkdir()
        (leaf / "provider.yaml").write_text(textwrap.dedent(body), encoding="utf-8")
        return load_providers_from_dir(tmp_path)

    def test_defaults_are_parsed(self, tmp_path: Path):
        (shim,) = self._load(
            tmp_path,
            """\
            name: x
            model_type: embeddings
            format: openai
            embeddings:
              task_type: retrieval_document
              dimensions: 64
              truncation: true
            """,
        )
        assert shim.params == {
            "task_type": "retrieval_document",
            "dimensions": 64,
            "truncation": True,
        }

    def test_the_retired_section_spelling_is_rejected(self, tmp_path: Path):
        """An ``embedding:`` block is an error naming ``embeddings:``."""
        with pytest.raises(
            ValueError, match="'embedding:' was renamed to 'embeddings:'"
        ):
            self._load(
                tmp_path,
                """\
                name: x
                model_type: embeddings
                format: openai
                embedding:
                  task_type: retrieval_document
                """,
            )

    def test_an_unknown_parameter_is_refused(self, tmp_path: Path):
        with pytest.raises(
            ValueError, match=r"unknown embeddings parameter.*normalize"
        ):
            self._load(
                tmp_path,
                """\
                name: x
                model_type: embeddings
                format: openai
                embeddings:
                  normalize: true
                """,
            )

    def test_a_section_for_another_type_is_refused(self, tmp_path: Path):
        with pytest.raises(
            ValueError, match=r"rerank section but the shim is embeddings"
        ):
            self._load(
                tmp_path,
                """\
                name: x
                model_type: embeddings
                format: openai
                rerank:
                  top_n: 1
                """,
            )

    def test_a_value_of_the_wrong_type_is_refused(self, tmp_path: Path):
        with pytest.raises(
            ValueError, match=r"embeddings.dimensions must be an integer"
        ):
            self._load(
                tmp_path,
                """\
                name: x
                model_type: embeddings
                format: openai
                embeddings:
                  dimensions: "64"
                """,
            )

    def test_a_decision_shim_declares_nothing(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"allowed: none"):
            self._load(
                tmp_path,
                """\
                name: x
                model_type: decisions
                format: systemone
                decisions:
                  top_n: 1
                """,
            )

    def test_the_cohere_shim_declares_the_input_type_cohere_requires(self):
        load_providers()
        shim = get_shim("cohere--embedding")
        assert shim is not None
        assert shim.params == {"task_type": "retrieval_document"}


class TestLaneDirectories:
    """A vendor may hold several named instances, each with type directories.

    ALCF is the real case: one account, one credential, three clusters.  The
    lane sits between the vendor and its type directories, and inherits the
    vendor manifest because the credential and the identity belong to the
    vendor rather than to one cluster.
    """

    def _manifest(self, root: Path, vendor: str = "acme") -> Path:
        """Write a vendor manifest at the root of *vendor*."""
        vendor_dir = root / vendor
        vendor_dir.mkdir()
        (vendor_dir / "provider.yaml").write_text(
            textwrap.dedent(
                """\
                logo: https://example.invalid/acme.svg
                group: acme
                group_label: Acme
                connection:
                  api_key_env: ACME_API_KEY
                """
            )
        )
        return vendor_dir

    def _leaf(self, directory: Path, name: str, *, fmt: str = "chat_completions"):
        """Write a leaf declaring *name* in *directory*."""
        directory.mkdir(parents=True)
        (directory / "provider.yaml").write_text(
            textwrap.dedent(
                f"""\
                name: {name}
                model_type: llm
                format: {fmt}
                connection:
                  base_url: https://{name.split("--")[0]}.example/v1
                """
            )
        )

    def test_a_lane_leaf_loads_and_inherits_the_vendor_manifest(self, tmp_path: Path):
        vendor = self._manifest(tmp_path)
        self._leaf(vendor / "metis" / "llm", "acme_metis--chat_completions")

        shims = load_providers_from_dir(tmp_path)

        assert [s.name for s in shims] == ["acme_metis--chat_completions"]
        shim = shims[0]
        assert shim.connection.base_url == "https://acme_metis.example/v1"
        assert shim.connection.api_key_env == "ACME_API_KEY"
        assert shim.group == "acme"
        assert shim.logo == "https://example.invalid/acme.svg"

    def test_a_lane_holds_several_clusters(self, tmp_path: Path):
        vendor = self._manifest(tmp_path)
        for cluster in ("metis", "minerva"):
            self._leaf(vendor / cluster / "llm", f"acme_{cluster}--chat_completions")

        shims = load_providers_from_dir(tmp_path)

        assert sorted(s.name for s in shims) == [
            "acme_metis--chat_completions",
            "acme_minerva--chat_completions",
        ]
        assert {s.group for s in shims} == {"acme"}

    def test_a_directory_with_nothing_to_load_is_still_skipped(self, tmp_path: Path):
        vendor = self._manifest(tmp_path)
        (vendor / "docs").mkdir()
        (vendor / "docs" / "notes.txt").write_text("not a shim")
        self._leaf(vendor / "llm", "acme--chat_completions")

        shims = load_providers_from_dir(tmp_path)

        assert [s.name for s in shims] == ["acme--chat_completions"]

    def test_a_lane_deeper_than_the_cap_is_not_loaded(self, tmp_path: Path, caplog):
        """The count drops silently otherwise — a valid tree that loads nothing."""
        vendor = self._manifest(tmp_path)
        deep = vendor / "a" / "b" / "c" / "d" / "llm"
        self._leaf(deep, "acme_deep--chat_completions")

        with caplog.at_level(logging.WARNING, logger="llm_rosetta.shims.providers"):
            assert load_providers_from_dir(tmp_path) == []

        assert any("at most 3 lane levels" in r.message for r in caplog.records)

    def test_a_lane_at_the_cap_still_loads(self, tmp_path: Path, caplog):
        """The warning is for what is past the cap, not for what reaches it."""
        vendor = self._manifest(tmp_path)
        self._leaf(vendor / "a" / "b" / "c" / "llm", "acme_deep--chat_completions")

        with caplog.at_level(logging.WARNING, logger="llm_rosetta.shims.providers"):
            shims = load_providers_from_dir(tmp_path)

        assert [s.name for s in shims] == ["acme_deep--chat_completions"]
        assert not any("lane levels" in r.message for r in caplog.records)

    def test_only_paths_selects_one_lane(self, tmp_path: Path):
        vendor = self._manifest(tmp_path)
        for cluster in ("metis", "minerva"):
            self._leaf(vendor / cluster / "llm", f"acme_{cluster}--chat_completions")

        shims = load_providers_from_dir(
            tmp_path, only_paths={"acme/metis/llm/provider.yaml"}
        )

        assert [s.name for s in shims] == ["acme_metis--chat_completions"]


class TestToolsMcp:
    """``tools.mcp``: whether a provider takes an MCP server declaration (#1862)."""

    def _load(self, tmp_path: Path, name: str, tools: str) -> Any:
        d = tmp_path / name
        d.mkdir()
        (d / "provider.yaml").write_text(
            f"name: {name}\nmodel_type: llm\nformat: open_responses\n{tools}"
        )
        return {s.name: s for s in load_providers_from_dir(tmp_path)}[name]

    def test_it_defaults_to_none_with_and_without_a_tools_block(self, tmp_path: Path):
        assert self._load(tmp_path, "bare", "").tools.mcp == "none"
        assert (
            self._load(tmp_path, "other", "tools:\n  custom_tools: true\n").tools.mcp
            == "none"
        )

    @pytest.mark.parametrize("value", ["none", "native", "approval"])
    def test_a_declared_value_is_read(self, tmp_path: Path, value: str):
        shim = self._load(tmp_path, "declared", f"tools:\n  mcp: {value}\n")
        assert shim.tools.mcp == value

    def test_an_unknown_value_is_refused_not_read_as_none(self, tmp_path: Path):
        with pytest.raises(ValueError, match="tools.mcp must be one of"):
            self._load(tmp_path, "typo", "tools:\n  mcp: aproval\n")

    def test_only_the_openai_responses_shim_declares_it_today(self):
        """Undeclared means none: nothing else has been measured.

        Anthropic joined with the connector (``native``: it has no approval
        concept; measured 2026-12-01, #1862).  The Interactions lane joined
        after a live end-to-end; ``approval`` is still not declared there, so a
        server that needs approval stays on the gateway.  The name stays as it
        was.
        """
        from llm_rosetta.shims import builtin

        shims = {
            s.name: s
            for s in load_providers_from_dir(Path(builtin.__file__).parent)
            if s.model_type == "llm"
        }
        declared = {n: s.tools.mcp for n, s in shims.items() if s.tools.mcp != "none"}
        assert declared == {
            "openai--open_responses": "approval",
            "anthropic--messages": "native",
            "google--google_interactions": "native",
        }
