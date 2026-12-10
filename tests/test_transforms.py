"""Tests for the shim transform layer."""

from __future__ import annotations

import pytest

from llm_rosetta.contracts.shim import ProviderShim
from llm_rosetta.shims.provider_shim import _reset_registry, get_shim, register_shim
from llm_rosetta.contracts.transform import (
    apply_transforms,
    default_message_field,
    rename_field,
    replace_message_field,
    force_fields,
    set_defaults,
    strip_fields,
    strip_fields_for_model,
)
from _moved_vendors import load_providers_with_moved


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_registry():
    """Reset the shim registry before and after each test."""
    _reset_registry()
    yield
    _reset_registry()


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


class TestStripFields:
    def test_removes_existing_fields(self):
        t = strip_fields("a", "b")
        result = t({"a": 1, "b": 2, "c": 3})
        assert result == {"c": 3}

    def test_noop_for_missing_fields(self):
        t = strip_fields("x", "y")
        body = {"a": 1}
        result = t(body)
        assert result == {"a": 1}

    def test_idempotent(self):
        t = strip_fields("a")
        body = {"a": 1, "b": 2}
        result1 = t(body)
        result2 = t(result1)
        assert result1 == result2 == {"b": 2}

    def test_empty_keys(self):
        t = strip_fields()
        body = {"a": 1}
        assert t(body) == {"a": 1}


class TestRenameField:
    def test_renames_existing_field(self):
        t = rename_field("old", "new")
        result = t({"old": 42, "other": 1})
        assert result == {"new": 42, "other": 1}

    def test_noop_for_missing_field(self):
        t = rename_field("old", "new")
        body = {"other": 1}
        result = t(body)
        assert result == {"other": 1}

    def test_idempotent(self):
        t = rename_field("a", "b")
        body = {"a": 1}
        result1 = t(body)
        result2 = t(result1)
        assert result1 == result2 == {"b": 1}


class TestSetDefaults:
    def test_sets_missing_fields(self):
        t = set_defaults(x=10, y=20)
        result = t({"z": 30})
        assert result == {"z": 30, "x": 10, "y": 20}

    def test_does_not_overwrite_existing(self):
        t = set_defaults(x=10)
        body = {"x": 99}
        result = t(body)
        assert result == {"x": 99}

    def test_idempotent(self):
        t = set_defaults(x=10)
        body = {}
        result1 = t(body)
        result2 = t(result1)
        assert result1 == result2 == {"x": 10}

    def test_empty_defaults(self):
        t = set_defaults()
        body = {"a": 1}
        assert t(body) == {"a": 1}


class TestForceFields:
    """The counterpart of ``set_defaults``: a value that must not survive."""

    def test_it_overwrites_an_existing_value(self):
        t = force_fields(store=False)

        assert t({"store": True}) == {"store": False}

    def test_it_sets_an_absent_field(self):
        t = force_fields(store=False)

        assert t({"model": "m"}) == {"model": "m", "store": False}

    def test_it_leaves_everything_else_alone(self):
        t = force_fields(store=False)
        body = {"model": "m", "input": [1, 2], "temperature": 0.5}

        assert t(dict(body)) == {**body, "store": False}

    def test_it_carries_a_name_for_the_applied_transform_list(self):
        assert repr(force_fields(store=False)) == "force_fields(store=False)"


# ---------------------------------------------------------------------------
# Inspectability (repr)
# ---------------------------------------------------------------------------


class TestInspectability:
    def test_strip_fields_repr(self):
        t = strip_fields("a", "b")
        assert repr(t) == "strip_fields('a', 'b')"

    def test_rename_field_repr(self):
        t = rename_field("old", "new")
        assert repr(t) == "rename_field('old', 'new')"

    def test_set_defaults_repr(self):
        t = set_defaults(x=10, y="hello")
        assert repr(t) == "set_defaults(x=10, y='hello')"


# ---------------------------------------------------------------------------
# apply_transforms
# ---------------------------------------------------------------------------


class TestApplyTransforms:
    def test_empty_transforms(self):
        body = {"a": 1}
        assert apply_transforms((), body) == {"a": 1}

    def test_single_transform(self):
        result = apply_transforms((strip_fields("a"),), {"a": 1, "b": 2})
        assert result == {"b": 2}

    def test_ordered_composition(self):
        transforms = (
            rename_field("x", "y"),
            strip_fields("y"),
        )
        result = apply_transforms(transforms, {"x": 1, "z": 2})
        # rename x→y first, then strip y
        assert result == {"z": 2}

    def test_reverse_order_different_result(self):
        transforms = (
            strip_fields("x"),
            rename_field("x", "y"),
        )
        result = apply_transforms(transforms, {"x": 1, "z": 2})
        # strip x first (removes it), then rename x→y (noop)
        assert result == {"z": 2}

    def test_custom_callable(self):
        def double_value(body: dict) -> dict:
            if "n" in body:
                body["n"] *= 2
            return body

        result = apply_transforms((double_value,), {"n": 5})
        assert result == {"n": 10}


# ---------------------------------------------------------------------------
# ProviderShim with transforms
# ---------------------------------------------------------------------------


class TestShimWithTransforms:
    def test_provider_shim_stores_transforms(self):
        t1 = strip_fields("a")
        t2 = rename_field("b", "c")
        s = ProviderShim(
            name="test",
            format="chat_completions",
            pre_ir_transforms=(t1,),
            post_ir_transforms=(t2,),
        )
        assert s.pre_ir_transforms == (t1,)
        assert s.post_ir_transforms == (t2,)

    def test_provider_shim_default_empty(self):
        s = ProviderShim(name="test", format="chat_completions")
        assert s.pre_ir_transforms == ()
        assert s.post_ir_transforms == ()


# ---------------------------------------------------------------------------
# Built-in shim transforms
# ---------------------------------------------------------------------------


class TestBuiltinTransforms:
    @pytest.fixture(autouse=True)
    def _load_builtins(self):

        load_providers_with_moved()

    def test_volcengine_has_post_ir_transforms(self):
        shim = get_shim("volcengine--chat_completions")
        assert shim is not None
        assert len(shim.post_ir_transforms) > 0

    def test_volcengine_strips_logprobs(self):
        shim = get_shim("volcengine--chat_completions")
        assert shim is not None
        body = {"model": "test", "logprobs": True, "top_logprobs": 5, "messages": []}
        result = apply_transforms(shim.post_ir_transforms, body)
        assert "logprobs" not in result
        assert "top_logprobs" not in result
        assert result["model"] == "test"

    def test_deepseek_strips_unsupported(self):
        shim = get_shim("deepseek--chat_completions")
        assert shim is not None
        body = {
            "model": "deepseek-chat",
            "n": 2,
            "logit_bias": {"50256": -100},
            "seed": 42,
            "temperature": 0.7,
            "messages": [],
        }
        result = apply_transforms(shim.post_ir_transforms, body)
        assert "n" not in result
        assert "logit_bias" not in result
        assert "seed" not in result
        assert result["model"] == "deepseek-chat"
        assert result["temperature"] == 0.7

    def test_xai_strips_logit_bias(self):
        shim = get_shim("xai--chat_completions")
        assert shim is not None
        body = {
            "model": "grok-3",
            "logit_bias": {"50256": -100},
            "temperature": 1.0,
            "messages": [],
        }
        result = apply_transforms(shim.post_ir_transforms, body)
        assert "logit_bias" not in result
        assert result["model"] == "grok-3"
        assert result["temperature"] == 1.0

    def test_moonshot_strips_unsupported(self):
        shim = get_shim("moonshot--chat_completions")
        assert shim is not None
        body = {
            "model": "moonshot-v1-8k",
            "logprobs": True,
            "top_logprobs": 3,
            "logit_bias": {},
            "seed": 99,
            "temperature": 0.5,
            "messages": [],
        }
        result = apply_transforms(shim.post_ir_transforms, body)
        assert "logprobs" not in result
        assert "top_logprobs" not in result
        assert "logit_bias" not in result
        assert "seed" not in result
        assert result["model"] == "moonshot-v1-8k"
        assert result["temperature"] == 0.5

    def test_qwen_strips_unsupported(self):
        shim = get_shim("qwen--chat_completions")
        assert shim is not None
        body = {
            "model": "qwen-max",
            "frequency_penalty": 0.5,
            "logit_bias": {"50256": -100},
            "temperature": 0.7,
            "messages": [],
        }
        result = apply_transforms(shim.post_ir_transforms, body)
        assert "frequency_penalty" not in result
        assert "logit_bias" not in result
        assert result["model"] == "qwen-max"
        assert result["temperature"] == 0.7

    def test_minimax_strips_unsupported(self):
        shim = get_shim("minimax--chat_completions")
        assert shim is not None
        body = {
            "model": "MiniMax-M2",
            "logprobs": True,
            "top_logprobs": 3,
            "seed": 42,
            "stop": ["END"],
            "temperature": 0.8,
            "messages": [],
        }
        result = apply_transforms(shim.post_ir_transforms, body)
        assert "logprobs" not in result
        assert "top_logprobs" not in result
        assert "seed" not in result
        assert "stop" not in result
        assert result["model"] == "MiniMax-M2"
        assert result["temperature"] == 0.8

    def test_zhipu_strips_unsupported(self):
        shim = get_shim("zhipu--chat_completions")
        assert shim is not None
        body = {
            "model": "glm-4",
            "n": 2,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "logprobs": True,
            "top_logprobs": 5,
            "logit_bias": {},
            "seed": 99,
            "temperature": 0.8,
            "messages": [],
        }
        result = apply_transforms(shim.post_ir_transforms, body)
        assert "n" not in result
        assert "presence_penalty" not in result
        assert "frequency_penalty" not in result
        assert "logprobs" not in result
        assert "top_logprobs" not in result
        assert "logit_bias" not in result
        assert "seed" not in result
        assert result["model"] == "glm-4"
        assert result["temperature"] == 0.8


# ---------------------------------------------------------------------------
# Integration: convert() with transforms
# ---------------------------------------------------------------------------


class TestConvertWithTransforms:
    @pytest.fixture(autouse=True)
    def _load_builtins(self):

        load_providers_with_moved()

    def test_convert_applies_source_pre_ir_transforms(self):
        """Source shim's pre_ir_transforms should normalise before conversion."""
        custom = ProviderShim(
            name="custom-oai",
            format="chat_completions",
            pre_ir_transforms=(rename_field("custom_field", "model"),),
        )
        register_shim(custom)

        from llm_rosetta import convert

        body = {
            "custom_field": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
        }
        result = convert(body, "messages", source_provider="custom-oai")
        assert "model" in result

    def test_convert_applies_target_post_ir_transforms(self):
        """Target shim's post_ir_transforms should adapt after conversion."""
        custom = ProviderShim(
            name="custom-target",
            format="chat_completions",
            post_ir_transforms=(strip_fields("logprobs"),),
        )
        register_shim(custom)

        from llm_rosetta import convert

        body = {
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
        }
        result = convert(body, "custom-target", source_provider="chat_completions")
        assert "logprobs" not in result

    def test_convert_without_shim_still_works(self):
        """Base type conversion without shim should work as before."""
        from llm_rosetta import convert

        body = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
        }
        result = convert(body, "messages", source_provider="chat_completions")
        assert "messages" in result

    def test_convert_idempotent_transforms(self):
        """Duplicate transforms should be harmless."""
        t = strip_fields("logprobs")
        custom = ProviderShim(
            name="idem-test",
            format="chat_completions",
            post_ir_transforms=(t, t),
        )
        register_shim(custom)

        from llm_rosetta import convert

        body = {
            "model": "test",
            "logprobs": True,
            "messages": [{"role": "user", "content": "hello"}],
        }
        result = convert(
            body,
            "idem-test",
            source_provider="chat_completions",
        )
        assert "logprobs" not in result


# ---------------------------------------------------------------------------
# Message-level transforms
# ---------------------------------------------------------------------------


class TestReplaceMessageField:
    def test_replaces_matching_value(self):
        t = replace_message_field("role", "developer", "system")
        body = {"messages": [{"role": "developer", "content": "hi"}]}
        result = t(body)
        assert result["messages"][0]["role"] == "system"

    def test_noop_on_non_matching_value(self):
        t = replace_message_field("role", "developer", "system")
        body = {"messages": [{"role": "user", "content": "hi"}]}
        result = t(body)
        assert result["messages"][0]["role"] == "user"

    def test_noop_on_no_messages(self):
        t = replace_message_field("role", "developer", "system")
        body = {"model": "gpt-4"}
        result = t(body)
        assert result == {"model": "gpt-4"}

    def test_multiple_messages(self):
        t = replace_message_field("role", "developer", "system")
        body = {
            "messages": [
                {"role": "developer", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "developer", "content": "more"},
            ]
        }
        result = t(body)
        assert result["messages"][0]["role"] == "system"
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][2]["role"] == "system"

    def test_idempotent(self):
        t = replace_message_field("role", "developer", "system")
        body = {"messages": [{"role": "developer", "content": "hi"}]}
        result1 = t(body)
        result2 = t(result1)
        assert result1 == result2

    def test_repr(self):
        t = replace_message_field("role", "developer", "system")
        assert repr(t) == "replace_message_field('role', 'developer', 'system')"


class TestDefaultMessageField:
    def test_sets_none_to_default(self):
        t = default_message_field("content", "")
        body = {"messages": [{"role": "assistant", "content": None}]}
        result = t(body)
        assert result["messages"][0]["content"] == ""

    def test_noop_on_existing_value(self):
        t = default_message_field("content", "")
        body = {"messages": [{"role": "user", "content": "hello"}]}
        result = t(body)
        assert result["messages"][0]["content"] == "hello"

    def test_sets_default_on_missing_field(self):
        t = default_message_field("content", "")
        body = {"messages": [{"role": "user"}]}
        result = t(body)
        # field absent, get() returns None → sets default
        assert result["messages"][0]["content"] == ""

    def test_noop_on_no_messages(self):
        t = default_message_field("content", "")
        body = {"model": "gpt-4"}
        result = t(body)
        assert result == {"model": "gpt-4"}

    def test_idempotent(self):
        t = default_message_field("content", "")
        body = {"messages": [{"role": "assistant", "content": None}]}
        result1 = t(body)
        result2 = t(result1)
        assert result1 == result2

    def test_repr(self):
        t = default_message_field("content", "")
        assert repr(t) == "default_message_field('content', '')"


class TestStripFieldsForModel:
    def test_strips_when_model_matches(self):
        t = strip_fields_for_model(r"^claudeopus47", "temperature")
        body = {"model": "claudeopus47", "temperature": 0.7, "messages": []}
        result = t(body)
        assert "temperature" not in result
        assert result["model"] == "claudeopus47"

    def test_strips_with_normalised_model(self):
        """Model name is normalised (lowercase, non-alnum stripped)."""
        t = strip_fields_for_model(r"^claudeopus47", "temperature")
        body = {"model": "Claude-Opus-4.7", "temperature": 0.7, "messages": []}
        result = t(body)
        assert "temperature" not in result

    def test_noop_when_model_no_match(self):
        t = strip_fields_for_model(r"^claudeopus47", "temperature")
        body = {"model": "gpt-4o", "temperature": 0.7, "messages": []}
        result = t(body)
        assert result["temperature"] == 0.7

    def test_noop_when_no_model(self):
        t = strip_fields_for_model(r"^claudeopus47", "temperature")
        body = {"temperature": 0.7, "messages": []}
        result = t(body)
        assert result["temperature"] == 0.7

    def test_multiple_keys(self):
        t = strip_fields_for_model(r"^claudeopus47", "temperature", "top_p")
        body = {"model": "claudeopus47", "temperature": 0.7, "top_p": 0.9}
        result = t(body)
        assert "temperature" not in result
        assert "top_p" not in result

    def test_idempotent(self):
        t = strip_fields_for_model(r"^claudeopus47", "temperature")
        body = {"model": "claudeopus47", "temperature": 0.7}
        result1 = t(body)
        result2 = t(result1)
        assert result1 == result2

    def test_repr(self):
        t = strip_fields_for_model(r"^claudeopus47", "temperature")
        assert repr(t) == "strip_fields_for_model('^claudeopus47', 'temperature')"


# ---------------------------------------------------------------------------
# Argo OpenAI Chat shim integration
# ---------------------------------------------------------------------------


class TestFlattenSystemContent:
    """Tests for flatten_system_content() body-level transform."""

    def test_flattens_array_to_string(self):
        """Content array is joined into a plain string."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {
            "model": "gemini-3.5-flash",
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Be helpful."},
                        {"type": "text", "text": "Be concise."},
                    ],
                },
                {"role": "user", "content": "Hi"},
            ],
        }
        result = flatten_system_content()(body)
        assert result["messages"][0]["content"] == "Be helpful. Be concise."

    def test_idempotent_string_unchanged(self):
        """Already-string content is left as-is."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hi"},
            ],
        }
        result = flatten_system_content()(body)
        assert result["messages"][0]["content"] == "Be helpful."

    def test_idempotent_double_apply(self):
        """Applying twice produces the same result."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {
            "model": "test",
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Hello"}],
                },
            ],
        }
        f = flatten_system_content()
        result1 = f(body)
        result2 = f(result1)
        assert result1 == result2

    def test_no_system_message_noop(self):
        """No system message → no-op."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {
            "model": "test",
            "messages": [{"role": "user", "content": "Hi"}],
        }
        result = flatten_system_content()(body)
        assert result == body

    def test_no_messages_noop(self):
        """Missing messages key → no-op."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {"model": "test"}
        result = flatten_system_content()(body)
        assert result == body

    def test_pattern_match(self):
        """Only flattens when model matches pattern."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {
            "model": "gemini25flash",
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Hello"}],
                },
            ],
        }
        result = flatten_system_content(pattern=r"^gemini")(body)
        assert result["messages"][0]["content"] == "Hello"

    def test_pattern_no_match(self):
        """Non-matching model → no-op."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {
            "model": "gpt5nano",
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Hello"}],
                },
            ],
        }
        result = flatten_system_content(pattern=r"^gemini")(body)
        # Should NOT flatten — content stays as array
        assert isinstance(result["messages"][0]["content"], list)

    def test_user_messages_untouched(self):
        """Only system messages are flattened, user messages stay as-is."""
        from llm_rosetta.contracts.transform import flatten_system_content

        body = {
            "model": "test",
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "System"}],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "User"}],
                },
            ],
        }
        result = flatten_system_content()(body)
        assert result["messages"][0]["content"] == "System"
        assert isinstance(result["messages"][1]["content"], list)

    def test_repr(self):
        """Transform has a readable repr."""
        from llm_rosetta.contracts.transform import flatten_system_content

        assert repr(flatten_system_content()) == "flatten_system_content()"
        assert (
            repr(flatten_system_content(pattern=r"^gemini"))
            == "flatten_system_content(pattern='^gemini')"
        )


class TestDefaultToolDescription:
    """Tests for the default_tool_description transform."""

    def test_fills_null_description(self):
        from llm_rosetta.contracts.transform import default_tool_description

        body = {
            "tools": [
                {"type": "function", "function": {"name": "fn1", "description": None}},
            ],
            "messages": [],
        }
        result = default_tool_description()(body)
        assert result["tools"][0]["function"]["description"] == ""

    def test_fills_missing_description(self):
        from llm_rosetta.contracts.transform import default_tool_description

        body = {
            "tools": [
                {"type": "function", "function": {"name": "fn1"}},
            ],
            "messages": [],
        }
        result = default_tool_description()(body)
        assert result["tools"][0]["function"]["description"] == ""

    def test_preserves_existing_description(self):
        from llm_rosetta.contracts.transform import default_tool_description

        body = {
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "fn1", "description": "Get weather"},
                },
            ],
            "messages": [],
        }
        result = default_tool_description()(body)
        assert result["tools"][0]["function"]["description"] == "Get weather"

    def test_no_tools_is_noop(self):
        from llm_rosetta.contracts.transform import default_tool_description

        body = {"messages": [{"role": "user", "content": "hi"}]}
        result = default_tool_description()(body)
        assert "tools" not in result

    def test_custom_default(self):
        from llm_rosetta.contracts.transform import default_tool_description

        body = {
            "tools": [
                {"type": "function", "function": {"name": "fn1", "description": None}},
            ],
        }
        result = default_tool_description("n/a")(body)
        assert result["tools"][0]["function"]["description"] == "n/a"

    def test_multiple_tools(self):
        from llm_rosetta.contracts.transform import default_tool_description

        body = {
            "tools": [
                {"type": "function", "function": {"name": "fn1", "description": None}},
                {
                    "type": "function",
                    "function": {"name": "fn2", "description": "exists"},
                },
                {"type": "function", "function": {"name": "fn3"}},
            ],
        }
        result = default_tool_description()(body)
        assert result["tools"][0]["function"]["description"] == ""
        assert result["tools"][1]["function"]["description"] == "exists"
        assert result["tools"][2]["function"]["description"] == ""

    def test_repr(self):
        from llm_rosetta.contracts.transform import default_tool_description

        assert repr(default_tool_description()) == "default_tool_description('')"
        assert (
            repr(default_tool_description("n/a")) == "default_tool_description('n/a')"
        )


class TestRewriteHarmonyToolCalls:
    """Tests for the rewrite_harmony_tool_calls response transform."""

    def test_rewrites_nonstreaming_content(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Chicago"}}<|end_message|>',
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        result = rewrite_harmony_tool_calls()(body)
        msg = result["choices"][0]["message"]
        assert msg["content"] is None
        assert len(msg["tool_calls"]) == 1
        assert msg["tool_calls"][0]["function"]["name"] == "get_weather"
        assert '"city"' in msg["tool_calls"][0]["function"]["arguments"]
        assert msg["tool_calls"][0]["type"] == "function"
        assert msg["tool_calls"][0]["id"].startswith("call_")
        assert result["choices"][0]["finish_reason"] == "tool_calls"

    def test_rewrites_streaming_delta(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        chunk = {
            "choices": [
                {
                    "delta": {
                        "content": '<|content_invoke_tool_json|>{"name":"write","args":{"path":"/tmp/f"}}<|end_message|>',
                    },
                    "finish_reason": None,
                }
            ]
        }
        result = rewrite_harmony_tool_calls()(chunk)
        delta = result["choices"][0]["delta"]
        assert delta["content"] is None
        assert len(delta["tool_calls"]) == 1
        assert delta["tool_calls"][0]["function"]["name"] == "write"
        assert result["choices"][0]["finish_reason"] == "tool_calls"

    def test_noop_when_tool_calls_present(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_existing",
                                "type": "function",
                                "function": {"name": "fn", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        result = rewrite_harmony_tool_calls()(body)
        assert result["choices"][0]["message"]["tool_calls"][0]["id"] == "call_existing"

    def test_noop_without_harmony_token(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Hello, how can I help?",
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        result = rewrite_harmony_tool_calls()(body)
        assert result["choices"][0]["message"]["content"] == "Hello, how can I help?"
        assert "tool_calls" not in result["choices"][0]["message"]

    def test_noop_empty_body(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        assert rewrite_harmony_tool_calls()({}) == {}
        assert rewrite_harmony_tool_calls()({"choices": []}) == {"choices": []}

    def test_malformed_json_in_harmony_token(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "<|content_invoke_tool_json|>{bad json}<|end_message|>",
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        result = rewrite_harmony_tool_calls()(body)
        assert "tool_calls" not in result["choices"][0]["message"]

    def test_call_delimiter_variant(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<|content_invoke_tool_json|>{"name":"fn","args":{}}<|call|>',
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        result = rewrite_harmony_tool_calls()(body)
        assert len(result["choices"][0]["message"]["tool_calls"]) == 1

    def test_arguments_key_variant(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<|content_invoke_tool_json|>{"name":"fn","arguments":{"x":1}}<|end_message|>',
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        result = rewrite_harmony_tool_calls()(body)
        tc = result["choices"][0]["message"]["tool_calls"][0]
        assert '"x"' in tc["function"]["arguments"]

    def test_repr(self):
        from llm_rosetta.contracts.transform import rewrite_harmony_tool_calls

        assert repr(rewrite_harmony_tool_calls()) == "rewrite_harmony_tool_calls()"


class TestBackfillReasoningContent:
    """DeepSeek thinking mode requires ``reasoning_content`` on assistant
    tool-call messages when the history ends on a tool result."""

    @staticmethod
    def _tool_call_msg(**extra):
        msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        }
        msg.update(extra)
        return msg

    @staticmethod
    def _tool_result():
        return {"role": "tool", "tool_call_id": "c1", "content": "ok"}

    def test_fills_when_history_ends_on_tool(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(),
                self._tool_result(),
            ]
        }
        result = backfill_reasoning_content()(body)
        assert result["messages"][1]["reasoning_content"] == ""

    def test_noop_when_history_ends_on_user(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(),
                {"role": "user", "content": "and now"},
            ]
        }
        result = backfill_reasoning_content()(body)
        assert "reasoning_content" not in result["messages"][1]

    def test_preserves_existing_value(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(reasoning_content="reasoned"),
                self._tool_result(),
            ]
        }
        result = backfill_reasoning_content()(body)
        assert result["messages"][1]["reasoning_content"] == "reasoned"

    def test_fills_plain_assistant_turns_too(self):
        """The requirement covers every assistant turn, not only tool calls."""
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        plain = {"role": "assistant", "content": "no tools here"}
        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                plain,
                self._tool_call_msg(),
                self._tool_result(),
            ]
        }
        result = backfill_reasoning_content()(body)
        assert result["messages"][1]["reasoning_content"] == ""
        assert result["messages"][2]["reasoning_content"] == ""

    def test_fills_when_trailing_turn_is_an_assistant_answer(self):
        """A history that ends on an assistant answer after a tool round."""
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(),
                self._tool_result(),
                {"role": "assistant", "content": "done"},
            ],
            "tools": [{"type": "function", "function": {"name": "f"}}],
        }
        result = backfill_reasoning_content()(body)
        assert result["messages"][1]["reasoning_content"] == ""
        assert result["messages"][3]["reasoning_content"] == ""

    def test_noop_when_ends_on_assistant_without_tools(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "done"},
            ]
        }
        result = backfill_reasoning_content()(body)
        assert "reasoning_content" not in result["messages"][1]

    def test_fills_ending_on_tool_even_without_tools_parameter(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(),
                self._tool_result(),
            ]
        }
        result = backfill_reasoning_content()(body)
        assert result["messages"][1]["reasoning_content"] == ""

    def test_idempotent(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        transform = backfill_reasoning_content()
        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(),
                self._tool_result(),
            ]
        }
        once = transform(body)
        twice = transform(once)
        assert once == twice

    def test_noop_without_messages(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        assert backfill_reasoning_content()({"model": "m"}) == {"model": "m"}

    def test_logs_the_backfill_count(self, caplog):
        """The drop upstream is silent on the wire; the count goes to the log."""
        import logging

        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(),
                self._tool_result(),
            ]
        }
        with caplog.at_level(logging.DEBUG, logger="llm_rosetta.ir.primitives.body"):
            backfill_reasoning_content()(body)
        assert "backfilled reasoning_content on 1" in caplog.text

    def test_silent_when_nothing_to_backfill(self, caplog):
        import logging

        from llm_rosetta.contracts.transform import backfill_reasoning_content

        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                self._tool_call_msg(reasoning_content="reasoned"),
                self._tool_result(),
            ]
        }
        with caplog.at_level(logging.DEBUG, logger="llm_rosetta.ir.primitives.body"):
            backfill_reasoning_content()(body)
        assert "backfilled" not in caplog.text

    def test_repr(self):
        from llm_rosetta.contracts.transform import backfill_reasoning_content

        assert (
            repr(backfill_reasoning_content())
            == "backfill_reasoning_content('reasoning_content')"
        )
