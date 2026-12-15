"""
Tests for auto-detection and conversion functionality
"""

from typing import Any, cast

import pytest

from llm_rosetta import convert, detect_provider, get_converter_for_provider
from llm_rosetta.shims._loader import load_providers


class TestDetectProvider:
    """测试 provider 自动检测功能"""

    def test_detect_openai_chat_simple(self):
        """测试检测简单的 OpenAI Chat 格式"""
        body = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        }
        assert detect_provider(body) == "chat_completions"

    def test_detect_openai_chat_with_multimodal(self):
        """测试检测带多模态内容的 OpenAI Chat 格式"""
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.jpg"},
                        },
                    ],
                }
            ]
        }
        assert detect_provider(body) == "chat_completions"

    def test_detect_openai_chat_with_tools(self):
        """测试检测带工具调用的 OpenAI Chat 格式"""
        body = {
            "messages": [
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "SF"}',
                            },
                        }
                    ],
                },
            ]
        }
        assert detect_provider(body) == "chat_completions"

    def test_detect_openai_responses_with_input(self):
        """测试检测 OpenAI Responses API 格式（input 字段）"""
        body = {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hello"}],
                }
            ]
        }
        assert detect_provider(body) == "open_responses"

    def test_detect_openai_responses_with_output(self):
        """测试检测 OpenAI Responses API 格式（output 字段）"""
        body = {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi!"}],
                }
            ]
        }
        assert detect_provider(body) == "open_responses"

    def test_detect_openai_responses_with_function_call(self):
        """测试检测带函数调用的 Responses API 格式"""
        body = {
            "input": [
                {"type": "function_call", "call_id": "123", "name": "get_weather"}
            ]
        }
        assert detect_provider(body) == "open_responses"

    def test_detect_openai_responses_with_reasoning(self):
        """测试检测带推理的 Responses API 格式"""
        body = {"output": [{"type": "reasoning", "reasoning": "Let me think..."}]}
        assert detect_provider(body) == "open_responses"

    def test_detect_anthropic_simple(self):
        """测试检测简单的 Anthropic 格式"""
        # Anthropic 格式通常包含 max_tokens 或其他特征
        body = {
            "model": "claude-3-sonnet-20240229",
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
            ],
        }
        # 注意：仅有 messages 和 text 类型的内容无法明确区分，会默认为 openai_chat
        # 需要添加 Anthropic 特有字段
        assert detect_provider(body) == "chat_completions"  # 默认行为

        # 添加 system 字段后可以识别为 Anthropic
        body_with_system = {
            "system": "You are helpful",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
            ],
        }
        assert detect_provider(body_with_system) == "messages"

    def test_detect_anthropic_with_system(self):
        """测试检测带 system 的 Anthropic 格式"""
        body = {
            "system": "You are a helpful assistant",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
            ],
        }
        assert detect_provider(body) == "messages"

    def test_detect_anthropic_with_tool_use(self):
        """测试检测带工具使用的 Anthropic 格式"""
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "123",
                            "name": "get_weather",
                            "input": {},
                        }
                    ],
                }
            ]
        }
        assert detect_provider(body) == "messages"

    def test_detect_anthropic_with_image(self):
        """测试检测带图像的 Anthropic 格式"""
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's this?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/image.jpg",
                            },
                        },
                    ],
                }
            ]
        }
        assert detect_provider(body) == "messages"

    def test_detect_google_simple(self):
        """测试检测简单的 Google GenAI 格式"""
        body = {"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}
        assert detect_provider(body) == "google_generate"

    def test_detect_google_with_system_instruction(self):
        """测试检测带 system_instruction 的 Google 格式"""
        body = {
            "system_instruction": {"parts": [{"text": "You are helpful"}]},
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        }
        assert detect_provider(body) == "google_generate"

    def test_detect_google_with_function_call(self):
        """测试检测带函数调用的 Google 格式"""
        body = {
            "contents": [
                {
                    "role": "model",
                    "parts": [
                        {
                            "function_call": {
                                "name": "get_weather",
                                "args": {"location": "SF"},
                            }
                        }
                    ],
                }
            ]
        }
        assert detect_provider(body) == "google_generate"

    def test_detect_google_with_inline_data(self):
        """测试检测带 inline_data 的 Google 格式"""
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": "base64data",
                            }
                        }
                    ],
                }
            ]
        }
        assert detect_provider(body) == "google_generate"

    def test_detect_invalid_input(self):
        """测试无效输入"""
        assert detect_provider({}) is None
        assert detect_provider({"unknown": "field"}) is None
        assert detect_provider(cast(Any, "not a dict")) is None
        assert detect_provider(cast(Any, None)) is None

    def test_detect_empty_messages(self):
        """测试空消息列表"""
        body = {"messages": []}
        # 空消息列表应该返回 openai_chat（默认）
        assert detect_provider(body) == "chat_completions"


class TestGetConverterForProvider:
    """测试获取转换器功能"""

    def test_get_openai_chat_converter(self):
        """测试获取 OpenAI Chat 转换器"""
        from llm_rosetta.converters import ChatCompletionsConverter

        converter = get_converter_for_provider("chat_completions")
        assert isinstance(converter, ChatCompletionsConverter)

    def test_get_openai_responses_converter(self):
        """测试获取 Responses 转换器（openai_responses 别名到 open_responses 基类）"""
        from llm_rosetta.converters import OpenResponsesConverter

        converter = get_converter_for_provider("openai--open_responses")
        assert isinstance(converter, OpenResponsesConverter)

    def test_get_anthropic_converter(self):
        """测试获取 Anthropic 转换器"""
        from llm_rosetta.converters import MessagesConverter

        converter = get_converter_for_provider("messages")
        assert isinstance(converter, MessagesConverter)

    def test_get_google_converter(self):
        """测试获取 Google 转换器"""
        from llm_rosetta.converters import GoogleGenerateConverter

        converter = get_converter_for_provider("google_generate")
        assert isinstance(converter, GoogleGenerateConverter)

    def test_get_invalid_provider(self):
        """测试无效的 provider"""
        with pytest.raises(ValueError, match="Unsupported provider"):
            get_converter_for_provider(cast(Any, "invalid_provider"))


class TestConvert:
    """测试自动转换功能"""

    @pytest.fixture(autouse=True)
    def _ensure_shims(self):
        """Ensure provider shims are loaded (may be cleared by other tests)."""
        load_providers()

    def test_convert_openai_to_google(self):
        """测试从 OpenAI Chat 转换到 Google"""
        openai_body = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        }

        google_body = convert(openai_body, "google_generate")

        assert "contents" in google_body
        assert len(google_body["contents"]) == 2
        assert google_body["contents"][0]["role"] == "user"
        assert google_body["contents"][1]["role"] == "model"

    def test_convert_anthropic_to_openai(self):
        """测试从 Anthropic 转换到 OpenAI Chat"""
        # 使用明确的 Anthropic 格式（带 system 字段）
        anthropic_body = {
            "system": "You are helpful",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi!"}]},
            ],
        }

        openai_body = convert(anthropic_body, "chat_completions")

        assert "messages" in openai_body
        assert len(openai_body["messages"]) >= 2
        # 验证消息存在（可能包含 system 消息）
        assert any(msg.get("role") == "user" for msg in openai_body["messages"])
        assert any(msg.get("role") == "assistant" for msg in openai_body["messages"])

    def test_convert_google_to_anthropic(self):
        """测试从 Google 转换到 Anthropic"""
        # Google 请求格式（包含 contents）
        google_body = {
            "model": "gemini-2.0-flash",
            "contents": [{"role": "user", "parts": [{"text": "Hi!"}]}],
            "config": {},
        }

        anthropic_body = convert(
            google_body, "messages", source_provider="google_generate"
        )

        assert "messages" in anthropic_body
        assert len(anthropic_body["messages"]) == 1
        assert anthropic_body["messages"][0]["role"] == "user"
        assert anthropic_body["messages"][0]["content"][0]["text"] == "Hi!"

    def test_convert_with_explicit_source(self):
        """测试显式指定源 provider"""
        body = {"messages": [{"role": "user", "content": "Hello"}]}

        # 显式指定为 OpenAI
        result = convert(body, "google_generate", source_provider="chat_completions")
        assert "contents" in result

    def test_convert_same_provider_explicit_baseline(self):
        """An explicit baseline=True hands a same-format body back untouched.

        The default became baseline=False (#1862), so the original intent of
        this test needs the argument spelled out.
        """
        openai_body = {"messages": [{"role": "user", "content": "Hello"}]}

        result = convert(openai_body, "chat_completions", baseline=True)
        assert result == openai_body

    def test_convert_same_provider_baseline_off(self):
        """baseline=False normalises params even when source==target."""
        openai_body = {
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "gpt-4o",
            "max_tokens": 256,
        }

        result = convert(openai_body, "chat_completions", baseline=False)

        # max_tokens should be normalised to max_completion_tokens
        assert "max_completion_tokens" in result
        assert "max_tokens" not in result
        assert result["max_completion_tokens"] == 256
        # messages should survive the round-trip
        assert result["messages"][0]["content"] == "Hello"

    def test_convert_uses_target_shim_reasoning_config(self):
        """Registered target shim reasoning config applies in convert()."""
        openai_body = {
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "none",
        }

        result = convert(
            openai_body,
            "deepseek--chat_completions",
            source_provider="chat_completions",
        )

        assert result["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in result

    def test_convert_responses_uses_nested_reasoning_effort(self):
        """Responses conversion emits official nested reasoning.effort field."""
        responses_body = {
            "input": "Hello",
            "reasoning": {"effort": "xhigh"},
        }

        result = convert(
            responses_body,
            "openai--open_responses",
            source_provider="openai--open_responses",
            baseline=False,
        )

        assert result["reasoning"] == {"effort": "xhigh"}
        assert "reasoning_effort" not in result

    def test_convert_with_tools(self):
        """测试带工具定义的转换"""
        openai_body = {
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
        }

        google_body = convert(openai_body, "google_generate")

        # Google puts tools inside config
        assert "config" in google_body
        assert "tools" in google_body["config"]
        assert len(google_body["config"]["tools"]) == 1

    def test_convert_undetectable_source(self):
        """测试无法检测源格式时抛出错误"""
        invalid_body = {"unknown": "format"}

        with pytest.raises(ValueError, match="Unable to detect source provider"):
            convert(invalid_body, "google_generate")

    def test_convert_openai_responses_to_chat(self):
        """测试从 OpenAI Responses 转换到 Chat"""
        responses_body = {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hello"}],
                }
            ]
        }

        chat_body = convert(responses_body, "chat_completions")

        assert "messages" in chat_body
        assert chat_body["messages"][0]["content"] == "Hello"

    @pytest.mark.parametrize("refusal", ["I cannot do that", ""])
    def test_convert_responses_history_distinguishes_absent_and_explicit_refusal(
        self, refusal
    ):
        request = {
            "model": "m",
            "input": [
                {"role": "user", "content": "Hello"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi"}],
                },
                {"role": "user", "content": "One more question"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": refusal}],
                },
                {"role": "user", "content": "Try something else"},
            ],
        }

        messages = convert(
            request, "chat_completions", source_provider="open_responses"
        )["messages"]

        assert [m["role"] for m in messages] == [
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
        assert messages[1]["content"] == "Hi"
        assert "refusal" not in messages[1]
        assert messages[3]["refusal"] == refusal

    def test_convert_with_multimodal_content(self):
        """测试多模态内容的转换"""
        openai_body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's this?"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,/9j/4AAQ",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ]
        }

        anthropic_body = convert(openai_body, "messages")

        assert "messages" in anthropic_body
        assert len(anthropic_body["messages"][0]["content"]) == 2
        assert anthropic_body["messages"][0]["content"][0]["type"] == "text"
        assert anthropic_body["messages"][0]["content"][1]["type"] == "image"

    def test_convert_roundtrip(self):
        """测试往返转换的一致性"""
        original = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        }

        # OpenAI -> Anthropic -> OpenAI (更简单的往返路径)
        anthropic_body = convert(original, "messages")
        back_to_openai = convert(
            anthropic_body, "chat_completions", source_provider="messages"
        )

        assert "messages" in back_to_openai
        assert len(back_to_openai["messages"]) >= 2
        # 验证消息存在
        assert any(msg.get("role") == "user" for msg in back_to_openai["messages"])
        assert any(msg.get("role") == "assistant" for msg in back_to_openai["messages"])


class TestEdgeCases:
    """测试边缘情况"""

    def test_detect_ambiguous_messages_format(self):
        """测试模糊的消息格式（可能是 OpenAI 或 Anthropic）"""
        # 这种格式可能被识别为任一种，但应该有一致的行为
        body = {"messages": [{"role": "user", "content": []}]}
        result = detect_provider(body)
        # 应该返回某个有效的 provider，不应该是 None
        assert result in ["chat_completions", "messages"]

    def test_convert_empty_messages(self):
        """测试空消息列表的转换"""
        body = {"messages": []}
        result = convert(body, "google_generate")
        assert "contents" in result
        assert result["contents"] == []

    def test_detect_with_nested_content(self):
        """测试嵌套内容的检测"""
        # 仅有 text 类型无法明确区分，默认为 openai_chat
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello"},
                        {"type": "text", "text": "World"},
                    ],
                }
            ]
        }
        assert detect_provider(body) == "chat_completions"  # 默认行为

        # 添加 Anthropic 特有内容类型可以识别
        body_with_image = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's this?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/img.jpg",
                            },
                        },
                    ],
                }
            ]
        }
        assert detect_provider(body_with_image) == "messages"


# ---------------------------------------------------------------------------
# convert_response() tests
# ---------------------------------------------------------------------------


class TestConvertResponse:
    """Tests for the convert_response() convenience function."""

    def test_basic_roundtrip(self):
        """Request→Response round-trip through convert_response()."""
        from llm_rosetta import convert, convert_response

        request_body = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
        }

        # Convert request to Anthropic format
        anthropic_request = convert(
            request_body, "messages", source_provider="chat_completions"
        )
        assert "messages" in anthropic_request

        # Simulate an Anthropic response
        anthropic_response = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Hi there!"}],
            "model": "claude-sonnet-4-20250514",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

        # Convert response back to OpenAI format
        openai_response = convert_response(
            anthropic_response,
            request_body,
            source_provider="chat_completions",
            target_provider="messages",
        )

        assert "choices" in openai_response
        assert openai_response["choices"][0]["message"]["content"] == "Hi there!"

    def test_same_provider_explicit_baseline(self):
        """An explicit baseline=True returns a same-provider body as-is.

        The default became baseline=False (#1862).
        """
        from llm_rosetta import convert_response

        request = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
        response = {
            "id": "chatcmpl-123",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
        }

        result = convert_response(
            response,
            request,
            source_provider="chat_completions",
            target_provider="chat_completions",
            baseline=True,
        )
        assert result == response

    def test_baseline_off_same_provider(self):
        """baseline=False triggers full pipeline even for same provider."""
        from llm_rosetta import convert_response

        request = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}],
        }
        response = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

        result = convert_response(
            response,
            request,
            source_provider="chat_completions",
            target_provider="chat_completions",
            baseline=False,
        )
        assert "choices" in result
        assert result["choices"][0]["message"]["content"] == "hello"


class TestSameFormatThroughIr:
    """The library entry points take the IR path for a same-format call (#1862).

    The default of ``baseline`` is ``False``: the library and the gateway run
    the same path, and only an explicit ``baseline=True`` skips the IR.
    """

    _RESPONSES_FORCED_NAMELESS = {
        "model": "m",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}],
            }
        ],
        "tools": [{"type": "function", "name": "a", "parameters": {"type": "object"}}],
        "tool_choice": {"type": "function"},
    }

    def test_convert_normalises_a_same_format_body_by_default(self):
        body = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 256,
        }

        result = convert(body, "chat_completions")

        assert result["max_completion_tokens"] == 256
        assert "max_tokens" not in result

    def test_convert_default_matches_an_explicit_baseline_false(self):
        body = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 256,
        }

        assert convert(body, "chat_completions") == convert(
            body, "chat_completions", baseline=False
        )

    def test_convert_baseline_true_still_returns_the_body_untouched(self):
        body = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 256,
        }

        assert convert(body, "chat_completions", baseline=True) == body

    def test_a_body_the_reader_rejects_raises_by_default(self):
        from llm_rosetta.converters.base.errors import ConversionError

        body = {
            "model": "m",
            "max_tokens": 5,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "bogus"}}],
                }
            ],
        }

        with pytest.raises(ConversionError):
            convert(body, "messages", source_provider="messages")

    def test_the_same_rejected_body_passes_through_with_baseline_true(self):
        body = {
            "model": "m",
            "max_tokens": 5,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "bogus"}}],
                }
            ],
        }

        result = convert(body, "messages", source_provider="messages", baseline=True)

        assert result == body

    def test_a_same_format_choice_that_widens_permissions_raises_by_default(self):
        from llm_rosetta.converters.base.errors import ConversionError

        with pytest.raises(ConversionError, match="more freedom"):
            convert(
                self._RESPONSES_FORCED_NAMELESS,
                "open_responses",
                source_provider="open_responses",
            )

    def test_allow_permission_widening_lets_the_same_format_choice_through(self):
        result = convert(
            self._RESPONSES_FORCED_NAMELESS,
            "open_responses",
            source_provider="open_responses",
            allow_permission_widening=True,
        )

        assert result["tool_choice"] == "required"

    def test_baseline_true_keeps_the_nameless_forced_choice_as_written(self):
        result = convert(
            self._RESPONSES_FORCED_NAMELESS,
            "open_responses",
            source_provider="open_responses",
            baseline=True,
        )

        assert result["tool_choice"] == {"type": "function"}

    def test_convert_response_goes_through_the_ir_by_default(self):
        from llm_rosetta import convert_response

        request = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
        response = {
            "id": "chatcmpl-123",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
        }

        result = convert_response(
            response,
            request,
            source_provider="chat_completions",
            target_provider="chat_completions",
        )
        explicit = convert_response(
            response,
            request,
            source_provider="chat_completions",
            target_provider="chat_completions",
            baseline=False,
        )

        assert result != response
        assert result == explicit
        assert result["object"] == "chat.completion"
        assert result["choices"][0]["message"]["content"] == "hello"


# ---------------------------------------------------------------------------
# ConversionPipeline dual-shim tests
# ---------------------------------------------------------------------------


class TestDualShimPipeline:
    """Tests for ConversionPipeline with source_shim and target_shim."""

    def test_source_shim_pre_ir_transforms_applied(self):
        """Source shim pre_ir_transforms are applied before Source→IR."""
        from llm_rosetta.pipeline import ConversionPipeline
        from llm_rosetta.shims import register_shim, unregister_shim
        from llm_rosetta.contracts.shim import ProviderShim
        from llm_rosetta.contracts.transform import strip_fields

        shim = ProviderShim(
            name="__test_src__",
            format="chat_completions",
            pre_ir_transforms=(strip_fields("custom_field"),),
        )
        register_shim(shim)
        try:
            pipeline = ConversionPipeline(
                "chat_completions",
                "messages",
                source_shim="__test_src__",
            )
            body = {
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hi"}],
                "custom_field": "should-be-stripped",
            }
            result = pipeline.convert_request(body)
            # custom_field should be stripped by source shim, so it won't
            # appear in the converted Anthropic body
            assert "custom_field" not in result
        finally:
            unregister_shim("__test_src__")

    def test_dual_shim_both_transforms_applied(self):
        """Both source and target shim transforms are applied."""
        from llm_rosetta.pipeline import ConversionPipeline
        from llm_rosetta.shims import register_shim, unregister_shim
        from llm_rosetta.contracts.shim import ProviderShim
        from llm_rosetta.contracts.transform import set_defaults, strip_fields

        src_shim = ProviderShim(
            name="__test_dual_src__",
            format="chat_completions",
            pre_ir_transforms=(strip_fields("src_marker"),),
        )
        tgt_shim = ProviderShim(
            name="__test_dual_tgt__",
            format="messages",
            post_ir_transforms=(set_defaults(tgt_marker=True),),
        )
        register_shim(src_shim)
        register_shim(tgt_shim)
        try:
            pipeline = ConversionPipeline(
                "chat_completions",
                "messages",
                source_shim="__test_dual_src__",
                target_shim="__test_dual_tgt__",
            )
            body = {
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hi"}],
                "src_marker": "strip-me",
            }
            result = pipeline.convert_request(body)
            assert "src_marker" not in result
            assert result.get("tgt_marker") is True
        finally:
            unregister_shim("__test_dual_src__")
            unregister_shim("__test_dual_tgt__")

    def test_baseline_with_dual_shims(self):
        """Passthrough mode applies both source and target body transforms."""
        from llm_rosetta.pipeline import ConversionPipeline
        from llm_rosetta.shims import register_shim, unregister_shim
        from llm_rosetta.contracts.shim import ProviderShim
        from llm_rosetta.contracts.transform import set_defaults, strip_fields

        src_shim = ProviderShim(
            name="__test_pass_src__",
            format="chat_completions",
            pre_ir_transforms=(strip_fields("src_quirk"),),
        )
        tgt_shim = ProviderShim(
            name="__test_pass_tgt__",
            format="chat_completions",
            post_ir_transforms=(set_defaults(tgt_added=True),),
        )
        register_shim(src_shim)
        register_shim(tgt_shim)
        try:
            pipeline = ConversionPipeline(
                "chat_completions",
                "chat_completions",
                source_shim="__test_pass_src__",
                target_shim="__test_pass_tgt__",
                baseline=True,
            )
            body = {
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hi"}],
                "src_quirk": "strip-me",
            }
            result = pipeline.convert_request(body)
            assert "src_quirk" not in result
            assert result.get("tgt_added") is True
        finally:
            unregister_shim("__test_pass_src__")
            unregister_shim("__test_pass_tgt__")

    def test_shim_none_no_deprecation(self):
        """shim=None should not trigger a deprecation warning."""
        import warnings

        from llm_rosetta.pipeline import ConversionPipeline

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pipeline = ConversionPipeline("chat_completions", "messages", shim=None)
            assert not any(issubclass(x.category, DeprecationWarning) for x in w)

        body = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}],
        }
        result = pipeline.convert_request(body)
        assert "messages" in result

    def test_shim_keyword_emits_deprecation(self):
        """Legacy shim= with a non-None value emits DeprecationWarning."""
        import warnings

        from llm_rosetta.pipeline import ConversionPipeline

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ConversionPipeline("chat_completions", "messages", shim="nonexistent")
            assert any(issubclass(x.category, DeprecationWarning) for x in w)

    def test_shim_and_target_shim_raises(self):
        """Passing both shim= and target_shim= raises ValueError."""
        import pytest

        from llm_rosetta.pipeline import ConversionPipeline

        with pytest.raises(ValueError, match="Cannot pass both"):
            ConversionPipeline(
                "chat_completions",
                "messages",
                target_shim="some-shim",
                shim="other-shim",
            )

    def test_source_shim_none_no_transforms(self):
        """source_shim=None means no source-side transforms."""
        from llm_rosetta.pipeline import ConversionPipeline

        pipeline = ConversionPipeline("chat_completions", "messages", source_shim=None)
        assert pipeline._source_pre_ir_transforms == ()
        assert pipeline._source_post_ir_transforms == ()


class TestDetectGoogleInteractions:
    """Tests for Google Interactions API auto-detection."""

    def test_detect_string_input(self):
        body = {"model": "gemini-3.6-flash", "input": "Hello!"}
        assert detect_provider(body) == "google_interactions"

    def test_detect_step_list_input(self):
        body = {
            "model": "gemini-3.6-flash",
            "input": [
                {"type": "user_input", "content": [{"type": "text", "text": "Hi"}]},
            ],
        }
        assert detect_provider(body) == "google_interactions"

    def test_detect_multi_turn_steps(self):
        body = {
            "model": "gemini-3.6-flash",
            "input": [
                {"type": "user_input", "content": [{"type": "text", "text": "Hi"}]},
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": "Hello!"}],
                },
                {"type": "user_input", "content": [{"type": "text", "text": "Bye"}]},
            ],
        }
        assert detect_provider(body) == "google_interactions"

    def test_detect_content_list_input(self):
        body = {
            "model": "gemini-3.6-flash",
            "input": [
                {"type": "text", "text": "Describe this."},
                {"type": "image", "data": "base64data", "mime_type": "image/png"},
            ],
        }
        assert detect_provider(body) == "google_interactions"

    def test_detect_with_thinking(self):
        body = {
            "model": "gemini-3.6-flash",
            "input": "Think about this.",
            "generation_config": {"thinking_level": "medium"},
        }
        assert detect_provider(body) == "google_interactions"

    def test_not_confused_with_google_generate_content(self):
        """generateContent format (contents with parts) should still detect as google."""
        body = {
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        }
        assert detect_provider(body) == "google_generate"

    def test_not_confused_with_openai_responses(self):
        """OpenAI Responses input items should not match interactions."""
        body = {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hi"}],
                },
            ],
        }
        assert detect_provider(body) == "open_responses"

    def test_get_interactions_converter(self):
        converter = get_converter_for_provider("google_interactions")
        from llm_rosetta.converters.llm.google_interactions import (
            GoogleInteractionsConverter,
        )

        assert isinstance(converter, GoogleInteractionsConverter)
