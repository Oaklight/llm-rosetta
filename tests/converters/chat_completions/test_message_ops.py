"""
OpenAI Chat MessageOps unit tests.
"""

from typing import Any, Union, cast

import pytest

from llm_rosetta.conversion_warnings import WarningSink

from llm_rosetta.converters.llm.chat_completions import ChatCompletionsConverter

from llm_rosetta._vendor.validate import validate
from llm_rosetta.converters.base.tools.multimodal_patch import (
    has_multimodal_content,
    is_synthetic_tool_content_msg,
)
from llm_rosetta.converters.llm.chat_completions.content_ops import (
    ChatCompletionsContentOps,
)
from llm_rosetta.ir.tools.orphan_fix import (
    UNANSWERED_TOOL_CALL,
    UnrepairableToolHistory,
    normalize_tool_pairing,
)
from llm_rosetta.converters.llm.chat_completions.message_ops import (
    ChatCompletionsMessageOps,
)
from llm_rosetta.converters.llm.chat_completions.tool_ops import ChatCompletionsToolOps
from llm_rosetta.ir.model import Message, ToolCallPart, ToolResultPart
from llm_rosetta.ir.model.extensions_experimental import ExtensionItem


def _write(messages, message_ops):
    """Repair at the request boundary, then write — the production order."""
    sink = WarningSink()
    repaired = normalize_tool_pairing(messages, warnings=sink)
    result, warnings = message_ops.ir_messages_to_p(repaired)
    return result, [str(warning) for warning in sink] + warnings


class TestChatCompletionsMessageOps:
    """Unit tests for ChatCompletionsMessageOps."""

    def setup_method(self):
        """Set up test fixtures."""
        self.content_ops = ChatCompletionsContentOps()
        self.tool_ops = ChatCompletionsToolOps()
        self.message_ops = ChatCompletionsMessageOps(self.content_ops, self.tool_ops)

    # ==================== IR → Provider ====================

    def test_system_message_to_p(self):
        """Test IR system message → OpenAI system message."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are helpful."}],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(result) == 1
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are helpful."
        assert warnings == []

    def test_user_text_message_to_p(self):
        """Test IR user text message → OpenAI user message (string content)."""
        messages = cast(
            list[Message],
            [{"role": "user", "content": [{"type": "text", "text": "Hello!"}]}],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello!"

    def test_user_multimodal_message_to_p(self):
        """Test IR user multimodal message → OpenAI user message (list content)."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's this?"},
                        {
                            "type": "image",
                            "image_url": "https://example.com/img.jpg",
                        },
                    ],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert isinstance(result[0]["content"], list)
        assert len(result[0]["content"]) == 2

    def test_user_message_drops_orphan_tool_result(self):
        """An unpaired tool result cannot be emitted as a wire tool message."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Here's the result"},
                        {
                            "type": "tool_result",
                            "tool_call_id": "call_1",
                            "result": "42",
                        },
                    ],
                }
            ],
        )
        result, warnings = _write(messages, self.message_ops)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Here's the result"
        assert any("no tool call declares it" in warning for warning in warnings)

    def test_user_message_only_tool_result(self):
        """A user message containing only an orphan tool result is dropped."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_call_id": "call_1",
                            "result": "done",
                        }
                    ],
                }
            ],
        )
        with pytest.raises(UnrepairableToolHistory) as raised:
            _write(messages, self.message_ops)

        assert "call_1" in str(raised.value)

    def test_assistant_text_message_to_p(self):
        """Test IR assistant text message → OpenAI assistant message."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hi there!"}],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        assert result[0]["content"] == "Hi there!"

    def test_assistant_tool_call_message_to_p(self):
        """Test IR assistant with tool calls → OpenAI assistant with tool_calls."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="call_1",
                            tool_name="get_weather",
                            tool_input={"city": "NYC"},
                        )
                    ],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(result) == 1
        msg = result[0]
        assert msg["role"] == "assistant"
        assert msg["content"] is None
        assert len(msg["tool_calls"]) == 1
        assert msg["tool_calls"][0]["function"]["name"] == "get_weather"

    def test_assistant_text_and_tool_calls_to_p(self):
        """Test assistant with both text and tool calls."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me check"},
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="c1",
                            tool_name="search",
                            tool_input={},
                        ),
                    ],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        msg = result[0]
        assert msg["content"] == "Let me check"
        assert len(msg["tool_calls"]) == 1

    def test_assistant_empty_content_to_p(self):
        """Test assistant with empty content."""
        messages = cast(list[Message], [{"role": "assistant", "content": []}])
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert result[0]["content"] == ""

    def test_assistant_refusal_to_p(self):
        """Test assistant with refusal part."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "refusal", "refusal": "I cannot do that"},
                    ],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert result[0]["refusal"] == "I cannot do that"

    def test_p_assistant_refusal_to_ir_validates(self):
        """Provider refusal → IR must satisfy IR validation.

        OpenAI returns `content: null` with a populated `refusal` field when a
        request is declined. The converter turns that into a RefusalPart, so
        the resulting message has to validate as an IR Message. Previously it
        did not, and the gateway answered a plain refusal with a 502.
        """
        ir = self.message_ops._p_message_to_ir(
            {
                "role": "assistant",
                "content": None,
                "refusal": "I cannot help with that.",
            }
        )
        assert ir["content"][0] == {
            "type": "refusal",
            "refusal": "I cannot help with that.",
        }
        validate(ir, Message)

    def test_tool_message_to_p(self):
        """A tool message without an assistant declaration is dropped."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "tool",
                    "content": [
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_1",
                            result="Result data",
                        )
                    ],
                }
            ],
        )
        with pytest.raises(UnrepairableToolHistory) as raised:
            _write(messages, self.message_ops)

        assert "call_1" in str(raised.value)

    def test_extension_items_handling(self):
        """Test extension items produce warnings."""
        items = cast(
            list[Union[Message, ExtensionItem]],
            [
                {
                    "type": "system_event",
                    "event_type": "session_start",
                    "timestamp": "2024-01-01T00:00:00Z",
                },
                {
                    "type": "batch_marker",
                    "batch_id": "batch_1",
                    "batch_type": "start",
                },
                {
                    "type": "session_control",
                    "control_type": "cancel_tool",
                    "target_id": "call_1",
                },
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(items)
        assert len(warnings) == 3
        assert "System event ignored" in warnings[0]
        assert "Extension item ignored: batch_marker" in warnings[1]
        assert "Extension item ignored: session_control" in warnings[2]

    def test_file_content_warning(self):
        """Test file content in user message produces warning."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "user",
                    "content": [{"type": "file", "file_data": {"data": "x"}}],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(warnings) == 1
        assert "File content not supported" in warnings[0]

    def test_reasoning_content_ir_to_p(self):
        """Test IR ReasoningPart → reasoning_content field in assistant message."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "reasoning": "thinking step by step"},
                        {"type": "text", "text": "The answer is 42"},
                    ],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(warnings) == 0
        assert result[0]["role"] == "assistant"
        assert result[0]["reasoning_content"] == "thinking step by step"
        assert result[0]["content"] == "The answer is 42"

    def test_reasoning_content_ir_to_p_only_reasoning(self):
        """Test IR assistant message with only ReasoningPart."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [{"type": "reasoning", "reasoning": "thinking"}],
                }
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)
        assert len(warnings) == 0
        assert result[0]["reasoning_content"] == "thinking"
        assert result[0]["content"] == ""

    def test_reasoning_content_p_to_ir(self):
        """Test reasoning_content field in provider message → IR ReasoningPart."""
        messages = [
            {
                "role": "assistant",
                "reasoning_content": "Let me think...",
                "content": "The answer is 42",
            }
        ]
        result = cast(list[Any], self.message_ops.p_messages_to_ir(messages))
        assistant_msg = result[0]
        assert assistant_msg["role"] == "assistant"
        parts = assistant_msg["content"]
        assert len(parts) == 2
        assert parts[0]["type"] == "reasoning"
        assert parts[0]["reasoning"] == "Let me think..."
        assert parts[1]["type"] == "text"
        assert parts[1]["text"] == "The answer is 42"

    def test_empty_reasoning_content_tool_call_round_trip(self):
        """Test explicit empty reasoning_content survives a tool call round-trip."""
        provider_messages = [
            {
                "role": "assistant",
                "reasoning_content": "",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    }
                ],
            }
        ]

        ir_messages = cast(
            list[Message], self.message_ops.p_messages_to_ir(provider_messages)
        )
        restored, warnings = self.message_ops.ir_messages_to_p(ir_messages)

        assert warnings == []
        assert ir_messages[0]["content"][0] == {
            "type": "reasoning",
            "reasoning": "",
        }
        assert restored[0]["reasoning_content"] == ""
        assert restored[0]["tool_calls"][0]["id"] == "call_1"

    def test_reasoning_content_p_to_ir_no_reasoning(self):
        """Test standard assistant message without reasoning_content."""
        messages = [{"role": "assistant", "content": "Hello"}]
        result = cast(list[Any], self.message_ops.p_messages_to_ir(messages))
        parts = result[0]["content"]
        assert len(parts) == 1
        assert parts[0]["type"] == "text"

    def test_reasoning_content_round_trip(self):
        """Test round-trip: DeepSeek-style response → IR → back preserves reasoning_content."""
        provider_messages = [
            {
                "role": "assistant",
                "reasoning_content": "Step 1: analyze\nStep 2: conclude",
                "content": "The answer is 42",
            }
        ]
        # Provider → IR
        ir_messages = self.message_ops.p_messages_to_ir(provider_messages)
        # IR → Provider
        restored, warnings = self.message_ops.ir_messages_to_p(
            cast(list[Message], ir_messages)
        )
        assert len(warnings) == 0
        assert restored[0]["reasoning_content"] == "Step 1: analyze\nStep 2: conclude"
        assert restored[0]["content"] == "The answer is 42"

    def test_reasoning_content_with_tool_calls(self):
        """Test reasoning_content + content + tool_calls together."""
        messages = [
            {
                "role": "assistant",
                "reasoning_content": "I need to call a tool",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    }
                ],
            }
        ]
        result = cast(list[Any], self.message_ops.p_messages_to_ir(messages))
        parts = result[0]["content"]
        # reasoning first, then tool call (no text since content is empty)
        assert parts[0]["type"] == "reasoning"
        assert parts[0]["reasoning"] == "I need to call a tool"
        assert parts[1]["type"] == "tool_call"

    # ==================== Tool message reordering ====================

    def test_reorder_tool_messages_after_interleaved_user(self):
        """Tool messages are moved next to their assistant tool_calls."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="call_1",
                            tool_name="exec_command",
                            tool_input={"cmd": "ls"},
                        )
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Warning: use apply_patch"}],
                },
                {
                    "role": "tool",
                    "content": [
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_1",
                            result="file.txt",
                        )
                    ],
                },
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)

        assert [m["role"] for m in result] == ["assistant", "tool", "user"]
        assert result[1]["tool_call_id"] == "call_1"
        assert any("Reordered tool messages" in w for w in warnings)

    def test_reorder_preserves_correct_order(self):
        """No reorder warning when tool messages already follow assistant."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="call_1",
                            tool_name="search",
                            tool_input={"q": "test"},
                        )
                    ],
                },
                {
                    "role": "tool",
                    "content": [
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_1",
                            result="found it",
                        )
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "thanks"}],
                },
            ],
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages)

        assert [m["role"] for m in result] == ["assistant", "tool", "user"]
        assert not any("Reordered" in w for w in warnings)

    def test_reorder_reused_tool_call_ids_consumes_results_once(self):
        """Reused IDs get distinct wire IDs and each result is emitted once."""

        def tool_call(call_id: str, name: str) -> ToolCallPart:
            return ToolCallPart(
                type="tool_call",
                tool_call_id=call_id,
                tool_name=name,
                tool_input={},
            )

        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        tool_call("call_shared", "first_shared"),
                        tool_call("call_other", "first_other"),
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "interleaved"},
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_shared",
                            result="first shared result",
                        ),
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_other",
                            result="first other result",
                        ),
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        tool_call("call_shared", "second_shared"),
                        tool_call("call_other", "second_other"),
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "second interleaving"},
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_shared",
                            result="second shared result",
                        ),
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_other",
                            result="second other result",
                        ),
                    ],
                },
            ],
        )

        result, warnings = _write(messages, self.message_ops)

        assistants = [m for m in result if m["role"] == "assistant"]
        tools = [m for m in result if m["role"] == "tool"]
        declared_ids = [
            call["id"] for assistant in assistants for call in assistant["tool_calls"]
        ]
        result_ids = [tool["tool_call_id"] for tool in tools]
        assert len(result_ids) == 4
        assert len(result_ids) == len(set(result_ids))
        assert result_ids == declared_ids
        assert [tool["content"] for tool in tools] == [
            "first shared result",
            "first other result",
            "second shared result",
            "second other result",
        ]
        assert assistants[0]["tool_calls"][0]["id"] == "call_shared"
        assert assistants[1]["tool_calls"][0]["id"] != "call_shared"
        assert any("Renamed duplicate tool_call_id" in w for w in warnings)
        assert any("Reordered tool messages" in w for w in warnings)

    def test_reorder_ambiguous_reused_id_keeps_the_client_order(self):
        """Ambiguous results bind in the order the client sent them."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="call_repeat",
                            tool_name="first",
                            tool_input={},
                        )
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="call_repeat",
                            tool_name="second",
                            tool_input={},
                        )
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_repeat",
                            result="first result in input order",
                        ),
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_repeat",
                            result="second result in input order",
                        ),
                    ],
                },
            ],
        )

        result, warnings = _write(messages, self.message_ops)

        assistants = [m for m in result if m["role"] == "assistant"]
        tools = [m for m in result if m["role"] == "tool"]
        assert len(tools) == 2
        assert tools[0]["tool_call_id"] == assistants[0]["tool_calls"][0]["id"]
        assert tools[0]["content"] == "first result in input order"
        assert tools[1]["tool_call_id"] == assistants[1]["tool_calls"][0]["id"]
        assert tools[1]["content"] == "second result in input order"
        assert any("Renamed duplicate tool_call_id" in w for w in warnings)

    def test_reorder_reused_id_adds_placeholder_for_unanswered_occurrence(self):
        """The IR set-based orphan check cannot fill a repeated ID occurrence."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "assistant",
                    "content": [
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="call_repeat",
                            tool_name="first",
                            tool_input={},
                        )
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        ToolCallPart(
                            type="tool_call",
                            tool_call_id="call_repeat",
                            tool_name="second",
                            tool_input={},
                        )
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_repeat",
                            result="second result",
                        )
                    ],
                },
            ],
        )

        result, warnings = _write(messages, self.message_ops)

        assistants = [m for m in result if m["role"] == "assistant"]
        tools = [m for m in result if m["role"] == "tool"]
        assert len(tools) == 2
        assert tools[0]["tool_call_id"] == assistants[0]["tool_calls"][0]["id"]
        assert tools[0]["content"] == "second result"
        assert tools[1]["tool_call_id"] == assistants[1]["tool_calls"][0]["id"]
        assert tools[1]["content"] == UNANSWERED_TOOL_CALL
        assert len({tool["tool_call_id"] for tool in tools}) == 2
        assert any(
            "Inserted placeholder for unanswered tool_call_id" in w for w in warnings
        )

    def test_reorder_drops_orphan_tool_result_with_warning(self):
        """A result without a matching call cannot remain invalid wire data."""
        messages = cast(
            list[Message],
            [
                {
                    "role": "user",
                    "content": [
                        ToolResultPart(
                            type="tool_result",
                            tool_call_id="call_missing",
                            result="orphan result",
                        )
                    ],
                }
            ],
        )

        with pytest.raises(UnrepairableToolHistory) as raised:
            _write(messages, self.message_ops)

        assert "call_missing" in str(raised.value)

    # ==================== Provider → IR ====================

    def test_p_system_to_ir(self):
        """Test OpenAI system message → IR SystemMessage."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [{"role": "system", "content": "Be helpful"}]
            ),
        )
        assert len(result) == 1
        assert result[0]["role"] == "system"
        assert result[0]["content"][0]["text"] == "Be helpful"

    def test_p_user_string_to_ir(self):
        """Test OpenAI user message with string content → IR UserMessage."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir([{"role": "user", "content": "Hello"}]),
        )
        assert result[0]["role"] == "user"
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][0]["text"] == "Hello"

    def test_p_user_multimodal_to_ir(self):
        """Test OpenAI user multimodal message → IR UserMessage."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Look at this"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/img.jpg"},
                            },
                        ],
                    }
                ]
            ),
        )
        assert len(result[0]["content"]) == 2
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][1]["type"] == "image"

    def test_p_assistant_with_tool_calls_to_ir(self):
        """Test OpenAI assistant with tool_calls → IR AssistantMessage."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "NYC"}',
                                },
                            }
                        ],
                    }
                ]
            ),
        )
        msg = result[0]
        assert msg["role"] == "assistant"
        assert len(msg["content"]) == 1
        assert msg["content"][0]["type"] == "tool_call"
        assert msg["content"][0]["tool_name"] == "get_weather"

    def test_p_assistant_with_refusal_to_ir(self):
        """Test OpenAI assistant with refusal → IR AssistantMessage."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [{"role": "assistant", "content": None, "refusal": "Cannot do that"}]
            ),
        )
        msg = result[0]
        assert any(p.get("type") == "refusal" for p in msg["content"])

    def test_p_tool_to_ir(self):
        """Test OpenAI tool role message → IR ToolMessage."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [{"role": "tool", "tool_call_id": "call_1", "content": "42"}]
            ),
        )
        assert result[0]["role"] == "tool"
        assert result[0]["content"][0]["type"] == "tool_result"
        assert result[0]["content"][0]["tool_call_id"] == "call_1"
        assert result[0]["content"][0]["result"] == "42"

    def test_p_tool_list_content_to_ir(self):
        """Direct tool list content normalizes provider blocks to IR."""
        data_url = "data:image/png;base64,aW1hZ2U="
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [
                    {
                        "role": "tool",
                        "tool_call_id": "call_multimodal",
                        "content": [
                            {"type": "text", "text": "Screenshot result"},
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url, "detail": "high"},
                            },
                        ],
                    }
                ]
            ),
        )

        tool_result = result[0]["content"][0]
        assert result[0]["role"] == "tool"
        assert tool_result["type"] == "tool_result"
        assert tool_result["tool_call_id"] == "call_multimodal"
        assert [part["type"] for part in tool_result["result"]] == ["text", "image"]
        assert tool_result["result"][0]["text"] == "Screenshot result"
        assert tool_result["result"][1]["image_data"] == {
            "data": "aW1hZ2U=",
            "media_type": "image/png",
        }
        assert tool_result["result"][1]["detail"] == "high"

    def test_p_function_to_ir(self):
        """Test OpenAI deprecated function role → IR ToolMessage."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [{"role": "function", "name": "old_func", "content": "result"}]
            ),
        )
        assert result[0]["role"] == "tool"
        assert "legacy_function_old_func" in result[0]["content"][0]["tool_call_id"]

    def test_p_audio_input_to_ir(self):
        """Test OpenAI input_audio → IR FilePart."""
        result = cast(
            list[Any],
            self.message_ops.p_messages_to_ir(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {"data": "audio_data", "format": "mp3"},
                            }
                        ],
                    }
                ]
            ),
        )
        assert result[0]["content"][0]["type"] == "file"
        assert result[0]["content"][0]["file_data"]["media_type"] == "audio/mp3"

    # ==================== Round-trip ====================

    def test_messages_round_trip(self):
        """Test messages round-trip: IR → Provider → IR."""
        ir_messages = cast(
            list[Message],
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Be helpful"}],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello"}],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hi!"}],
                },
            ],
        )
        provider_msgs, _ = self.message_ops.ir_messages_to_p(ir_messages)
        restored = cast(list[Any], self.message_ops.p_messages_to_ir(provider_msgs))

        assert len(restored) == 3
        assert restored[0]["role"] == "system"
        assert restored[0]["content"][0]["text"] == "Be helpful"
        assert restored[1]["role"] == "user"
        assert restored[1]["content"][0]["text"] == "Hello"
        assert restored[2]["role"] == "assistant"
        assert restored[2]["content"][0]["text"] == "Hi!"


class TestMultimodalToolResultPacking:
    """Tests for Phase 2 multimodal tool result dual encoding (packing/unpacking)."""

    def setup_method(self):
        """Set up test fixtures."""
        self.content_ops = ChatCompletionsContentOps()
        self.tool_ops = ChatCompletionsToolOps()
        self.message_ops = ChatCompletionsMessageOps(self.content_ops, self.tool_ops)

    # --- Helper builders ---

    @staticmethod
    def _make_ir_conversation(
        tool_results: list[ToolResultPart],
    ) -> list[Message]:
        """Build a minimal IR conversation with an assistant tool_calls + tool results.

        Creates: [user "run tools"] → [assistant with tool_calls] → [tool results].
        """
        tool_calls = [
            ToolCallPart(
                type="tool_call",
                tool_call_id=tr["tool_call_id"],
                tool_name=f"fn_{tr['tool_call_id']}",
                tool_input={},
                tool_type="function",
            )
            for tr in tool_results
        ]
        return cast(
            list[Message],
            [
                {"role": "user", "content": [{"type": "text", "text": "run tools"}]},
                {"role": "assistant", "content": tool_calls},
                {"role": "tool", "content": list(tool_results)},
            ],
        )

    # ==================== Packing Tests ====================

    def test_text_only_no_packing(self):
        """Text-only tool result → no synthetic user message."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_1",
            result="plain text result",
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, warnings = self.message_ops.ir_messages_to_p(ir_msgs)

        # Should be: user, assistant, tool — no synthetic user msg
        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "tool"]
        assert result[2]["content"] == "plain text result"

    def test_image_only_packing(self):
        """Image-only tool result → image lives only in the synthetic user msg."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_img",
            result=[
                {"type": "image", "image_url": "https://example.com/chart.png"},
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, _ = self.message_ops.ir_messages_to_p(ir_msgs)

        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "tool", "user"]

        # Packed image is stripped from the tool message; with no text left
        # the tool slot is an empty string, the only shape strict upstreams
        # accept (#1121).
        assert result[2]["content"] == ""

        # Synthetic user message has tagged image_url
        synthetic = result[3]
        parts = synthetic["content"]
        assert parts[0]["type"] == "text"
        assert '<tool-content call-id="call_img">' in parts[0]["text"]
        assert any(p["type"] == "image_url" for p in parts)
        assert parts[-1]["type"] == "text"
        assert parts[-1]["text"] == "</tool-content>"

    def test_mixed_text_image_packing(self):
        """Text+image tool result → both packed in synthetic user msg."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_mix",
            result=[
                {"type": "text", "text": "Here is the chart:"},
                {"type": "image", "image_url": "https://example.com/img.png"},
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, _ = self.message_ops.ir_messages_to_p(ir_msgs)

        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "tool", "user"]

        synthetic = result[3]["content"]
        # open tag, text, image_url, close tag
        assert len(synthetic) == 4
        assert synthetic[0]["text"].startswith("<tool-content")
        assert synthetic[1]["type"] == "text"
        assert synthetic[1]["text"] == "Here is the chart:"
        assert synthetic[2]["type"] == "image_url"
        assert synthetic[3]["text"] == "</tool-content>"

    def test_multiple_tools_partial_packing(self):
        """Two tools: one text-only, one image → only image tool gets packed."""
        tr_text = ToolResultPart(
            type="tool_result",
            tool_call_id="call_t",
            result="just text",
        )
        tr_img = ToolResultPart(
            type="tool_result",
            tool_call_id="call_i",
            result=[{"type": "image", "image_url": "https://example.com/x.png"}],
        )
        ir_msgs = self._make_ir_conversation([tr_text, tr_img])
        result, _ = self.message_ops.ir_messages_to_p(ir_msgs)

        roles = [m["role"] for m in result]
        # user, assistant, tool(text), tool(img), user(synthetic)
        assert roles == ["user", "assistant", "tool", "tool", "user"]

        # Only one <tool-content> section in synthetic msg
        synthetic = result[4]["content"]
        open_tags = [
            p
            for p in synthetic
            if p.get("type") == "text" and "<tool-content" in p.get("text", "")
        ]
        assert len(open_tags) == 1
        assert 'call-id="call_i"' in open_tags[0]["text"]

    def test_multiple_multimodal_one_user_msg(self):
        """Two multimodal tools → one synthetic user msg with two sections."""
        tr_a = ToolResultPart(
            type="tool_result",
            tool_call_id="call_a",
            result=[{"type": "image", "image_url": "https://example.com/a.png"}],
        )
        tr_b = ToolResultPart(
            type="tool_result",
            tool_call_id="call_b",
            result=[{"type": "image", "image_url": "https://example.com/b.png"}],
        )
        ir_msgs = self._make_ir_conversation([tr_a, tr_b])
        result, _ = self.message_ops.ir_messages_to_p(ir_msgs)

        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "tool", "tool", "user"]

        synthetic = result[4]["content"]
        open_tags = [
            p
            for p in synthetic
            if p.get("type") == "text" and "<tool-content" in p.get("text", "")
        ]
        assert len(open_tags) == 2
        close_tags = [
            p
            for p in synthetic
            if p.get("type") == "text" and p.get("text") == "</tool-content>"
        ]
        assert len(close_tags) == 2

    # ==================== Unpacking Tests ====================

    def test_unpack_synthetic_user_message(self):
        """Provider messages with synthetic msg → IR tool result recovers multimodal."""
        provider_msgs = [
            {"role": "user", "content": "run tools"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_u1",
                        "type": "function",
                        "function": {"name": "plot", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_u1",
                "content": '[{"type":"image","image_url":"https://example.com/plot.png"}]',
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": '<tool-content call-id="call_u1">'},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/plot.png"},
                    },
                    {"type": "text", "text": "</tool-content>"},
                ],
            },
        ]
        ir_msgs = cast(list[Message], self.message_ops.p_messages_to_ir(provider_msgs))

        # Should have: user, assistant, tool — synthetic user removed
        roles = [m["role"] for m in ir_msgs]
        assert roles == ["user", "assistant", "tool"]

        # Tool result should have multimodal content (from synthetic msg)
        tool_result = ir_msgs[2]["content"][0]
        assert tool_result["type"] == "tool_result"
        assert isinstance(tool_result["result"], list)
        assert tool_result["result"][0]["type"] == "image"

    def test_unpack_preserves_normal_user(self):
        """Normal user message is not affected by unpacking."""
        provider_msgs = [
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm fine!"},
        ]
        ir_msgs = cast(list[Message], self.message_ops.p_messages_to_ir(provider_msgs))

        assert len(ir_msgs) == 2
        assert ir_msgs[0]["role"] == "user"
        assert cast(dict, ir_msgs[0]["content"][0])["text"] == "Hello, how are you?"

    # ==================== Roundtrip Tests ====================

    def test_roundtrip_multimodal(self):
        """IR → Chat → IR roundtrip preserves image content."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_rt",
            result=[
                {"type": "text", "text": "chart output:"},
                {"type": "image", "image_url": "https://example.com/chart.png"},
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        provider_msgs, _ = self.message_ops.ir_messages_to_p(ir_msgs)
        restored = cast(list[Message], self.message_ops.p_messages_to_ir(provider_msgs))

        # Find the tool message
        tool_msg = [m for m in restored if m["role"] == "tool"][0]
        result = tool_msg["content"][0]["result"]
        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["type"] == "text"
        assert result[0]["text"] == "chart output:"
        assert result[1]["type"] == "image"

    def test_roundtrip_text_only(self):
        """IR → Chat → IR roundtrip for text-only (no packing occurs)."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_txt",
            result="just text",
        )
        ir_msgs = self._make_ir_conversation([tr])
        provider_msgs, _ = self.message_ops.ir_messages_to_p(ir_msgs)
        restored = cast(list[Message], self.message_ops.p_messages_to_ir(provider_msgs))

        tool_msg = [m for m in restored if m["role"] == "tool"][0]
        result = tool_msg["content"][0]["result"]
        assert result == "just text"

    def test_roundtrip_mixed_tools(self):
        """IR → Chat → IR with mixed text/multimodal tools."""
        tr_text = ToolResultPart(
            type="tool_result",
            tool_call_id="call_m1",
            result="plain result",
        )
        tr_img = ToolResultPart(
            type="tool_result",
            tool_call_id="call_m2",
            result=[
                {"type": "image", "image_url": "https://example.com/img.png"},
            ],
        )
        ir_msgs = self._make_ir_conversation([tr_text, tr_img])
        provider_msgs, _ = self.message_ops.ir_messages_to_p(ir_msgs)
        restored = cast(list[Message], self.message_ops.p_messages_to_ir(provider_msgs))

        tool_msgs = [m for m in restored if m["role"] == "tool"]
        # Text tool result preserved as string
        text_tr = [
            m for m in tool_msgs if m["content"][0]["tool_call_id"] == "call_m1"
        ][0]
        assert isinstance(text_tr["content"][0]["result"], str)
        # Image tool result preserved as list with ImagePart
        img_tr = [m for m in tool_msgs if m["content"][0]["tool_call_id"] == "call_m2"][
            0
        ]
        assert isinstance(img_tr["content"][0]["result"], list)
        assert img_tr["content"][0]["result"][0]["type"] == "image"

    # ==================== Detection & Edge Cases ====================

    def test_is_synthetic_detection(self):
        """_is_synthetic_tool_content_msg correctly identifies synthetic vs normal."""
        synthetic = {
            "role": "user",
            "content": [
                {"type": "text", "text": '<tool-content call-id="call_1">'},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/x.png"},
                },
                {"type": "text", "text": "</tool-content>"},
            ],
        }
        normal_user = {"role": "user", "content": "Hello!"}
        normal_user_list = {
            "role": "user",
            "content": [{"type": "text", "text": "Hello!"}],
        }
        assistant = {"role": "assistant", "content": "Hi!"}

        assert is_synthetic_tool_content_msg(synthetic) is True
        assert is_synthetic_tool_content_msg(normal_user) is False
        assert is_synthetic_tool_content_msg(normal_user_list) is False
        assert is_synthetic_tool_content_msg(assistant) is False

    def test_file_part_skipped_with_warning(self):
        """File parts in multimodal tool result produce warning, skipped during packing."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_f",
            result=[
                {"type": "text", "text": "some data"},
                {
                    "type": "file",
                    "file_data": {"data": "abc", "media_type": "text/plain"},
                },
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, warnings = self.message_ops.ir_messages_to_p(ir_msgs)

        # Should still pack (text part survives)
        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "tool", "user"]
        assert any("File content not supported" in w for w in warnings)

        # Synthetic msg should have text but not file
        synthetic = result[3]["content"]
        types = [p["type"] for p in synthetic]
        assert "text" in types
        # No file-related part type in synthetic
        assert "file" not in types

    def test_packed_image_bytes_not_duplicated(self):
        """Base64 image payload appears exactly once in the converted messages.

        Regression for #480: the tool message used to carry a json.dumps copy
        of the same base64 alongside the synthetic user message, doubling
        payload size and tripping upstream request-size limits.
        """
        import json

        b64 = "A" * 4096
        data_url = f"data:image/png;base64,{b64}"
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_big",
            result=[
                {"type": "text", "text": "rendered page"},
                {
                    "type": "image",
                    "image_data": {"media_type": "image/png", "data": b64},
                },
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, _ = self.message_ops.ir_messages_to_p(ir_msgs)

        assert json.dumps(result).count(b64) == 1

        # The surviving copy is the real image block in the synthetic message
        synthetic = result[-1]
        assert synthetic["role"] == "user"
        images = [p for p in synthetic["content"] if p.get("type") == "image_url"]
        assert len(images) == 1
        assert images[0]["image_url"]["url"] == data_url

        # Text is still readable in the tool slot, as a string (#1121)
        assert result[2]["content"] == "rendered page"

    def test_unpackable_image_dropped_from_tool_message(self):
        """An image that fails both packing and IR→Chat conversion is dropped.

        Stripping only applies to blocks that actually made it into the
        synthetic message; otherwise the content would be lost entirely.
        """

        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_bad",
            result=[
                {"type": "image", "detail": "auto"},  # no url and no data
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, warnings = self.message_ops.ir_messages_to_p(ir_msgs)

        assert any("Skipped image in tool result packing" in w for w in warnings)
        tool_msg = [m for m in result if m["role"] == "tool"][0]
        # Unpackable image block is dropped during IR→Chat conversion
        # (no URL/data means it can't be converted to Chat image_url), so
        # nothing is left but the empty string the tool role requires.
        assert tool_msg["content"] == ""

    def test_has_multimodal_content_helper(self):
        """has_multimodal_content correctly detects multimodal vs text-only."""
        assert has_multimodal_content("just a string") is False
        assert has_multimodal_content([{"type": "text", "text": "hi"}]) is False
        assert has_multimodal_content([{"type": "image", "image_url": "x"}]) is True
        assert (
            has_multimodal_content(
                [{"type": "text", "text": "hi"}, {"type": "image", "image_url": "x"}]
            )
            is True
        )
        assert has_multimodal_content([]) is False
        assert has_multimodal_content(None) is False

    # ==================== supports_multimodal_tool_result flag ====================

    def test_supports_multimodal_skips_packing(self):
        """When supports_multimodal_tool_result=True, no synthetic user msg."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_img",
            result=[
                {"type": "image", "image_url": "https://example.com/chart.png"},
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, _ = self.message_ops.ir_messages_to_p(
            ir_msgs, supports_multimodal_tool_result=True
        )

        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "tool"]
        assert "user" not in roles[3:]  # no synthetic user msg

    def test_supports_multimodal_preserves_content(self):
        """When supports_multimodal_tool_result=True, image stays in tool result."""

        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_img",
            result=[
                {"type": "text", "text": "chart:"},
                {"type": "image", "image_url": "https://example.com/chart.png"},
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, _ = self.message_ops.ir_messages_to_p(
            ir_msgs, supports_multimodal_tool_result=True
        )

        tool_msg = [m for m in result if m["role"] == "tool"][0]
        content = tool_msg["content"]
        assert isinstance(content, list)
        assert len(content) == 2
        types = [c["type"] for c in content]
        assert "text" in types
        assert "image_url" in types

    def test_default_false_still_packs(self):
        """Default (False) behavior unchanged — still packs multimodal."""
        tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_img",
            result=[
                {"type": "image", "image_url": "https://example.com/chart.png"},
            ],
        )
        ir_msgs = self._make_ir_conversation([tr])
        result, _ = self.message_ops.ir_messages_to_p(ir_msgs)

        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "tool", "user"]


class TestRefusalInRequestHistory:
    """Chat request history carries a refusal only for an explicit refusal part."""

    def setup_method(self):
        content_ops = ChatCompletionsContentOps()
        tool_ops = ChatCompletionsToolOps()
        self.ops = ChatCompletionsMessageOps(content_ops, tool_ops)

    def test_text_history_omits_refusal(self):
        """Replaying a normal assistant turn must not add a null refusal."""
        ir_messages = cast(
            list,
            [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
                {"role": "user", "content": [{"type": "text", "text": "Repeat that"}]},
            ],
        )
        result, _ = self.ops.ir_messages_to_p(ir_messages)
        assistant = result[1]
        assert assistant["content"] == "Hello"
        assert "refusal" not in assistant

    def test_tool_call_history_omits_refusal(self):
        """A tool call still has null content, but no refusal placeholder."""
        ir_messages = cast(
            list,
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_call",
                            "tool_call_id": "call_1",
                            "tool_name": "fn",
                            "tool_input": {},
                        }
                    ],
                },
            ],
        )
        result, _ = self.ops.ir_messages_to_p(ir_messages)
        assistant = [m for m in result if m["role"] == "assistant"][0]
        assert assistant["content"] is None
        assert "refusal" not in assistant

    @pytest.mark.parametrize("text", ["I cannot do that", ""])
    def test_history_preserves_explicit_refusal(self, text):
        """An explicit refusal part is not the same as an absent one."""
        ir_messages = cast(
            list,
            [
                {
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": text}],
                },
            ],
        )
        result, _ = self.ops.ir_messages_to_p(ir_messages)
        assistant = [m for m in result if m["role"] == "assistant"][0]
        assert assistant["refusal"] == text


class TestRefusalBuildResponseMessage:
    """Tests for refusal in _build_response_message (response path, #430)."""

    def setup_method(self):
        from llm_rosetta.converters.llm.chat_completions import ChatCompletionsConverter

        self.converter = ChatCompletionsConverter()

    def test_response_message_always_has_refusal(self):
        """_build_response_message outputs refusal: None for normal response."""
        ir_response = {
            "id": "test",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Hello"}],
                    },
                    "finish_reason": {"reason": "stop"},
                }
            ],
        }
        result = self.converter.response_to_provider(ir_response)  # ty: ignore[invalid-argument-type]
        msg = result["choices"][0]["message"]
        assert "refusal" in msg
        assert msg["refusal"] is None

    def test_response_message_refusal_has_text(self):
        """_build_response_message outputs refusal text when present."""
        ir_response = {
            "id": "test",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "refusal", "refusal": "Cannot do that"}],
                    },
                    "finish_reason": {"reason": "stop"},
                }
            ],
        }
        result = self.converter.response_to_provider(ir_response)  # ty: ignore[invalid-argument-type]
        msg = result["choices"][0]["message"]
        assert msg["refusal"] == "Cannot do that"


class TestCitationHistory:
    """A citation in history is an annotation on the assistant message."""

    def test_annotations_are_written_on_the_assistant_message(self):
        """Measured live: the endpoint accepts them (HTTP 200)."""
        converter = ChatCompletionsConverter()
        request, warnings = converter.request_to_provider(
            cast(
                Any,
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "q"}]},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "a"},
                                {
                                    "type": "citation",
                                    "citation_type": "url_citation",
                                    "url": "https://example.com",
                                    "title": "Example",
                                    "start_index": 0,
                                    "end_index": 5,
                                },
                            ],
                        },
                    ],
                },
            )
        )
        assert request["messages"][1]["annotations"] == [
            {
                "type": "url_citation",
                "url_citation": {
                    "start_index": 0,
                    "end_index": 5,
                    "title": "Example",
                    "url": "https://example.com",
                },
            }
        ]
        assert warnings == []

    def test_a_citation_without_a_url_is_reported(self):
        """A char_location has no annotation form; the drop is not silent."""
        converter = ChatCompletionsConverter()
        _, warnings = converter.request_to_provider(
            cast(
                Any,
                {
                    "model": "m",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "a"},
                                {
                                    "type": "citation",
                                    "citation_type": "char_location",
                                    "cited_text": "quoted",
                                },
                            ],
                        }
                    ],
                },
            )
        )
        assert any("char_location" in w for w in warnings)
