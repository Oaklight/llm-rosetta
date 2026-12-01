"""A native target without an approval concept gets no approval parts (#1862).

Anthropic and Gemini replay an MCP call as it is but have no approval request
or response, so a Responses client's carried approvals are removed (a settled
approval without a word), the message they stood in goes with them, and the
turns they separated are one turn again.  A request that expands a server is
not native: the target sees functions, so its history is function pairs.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.api import ConversionPipeline

_TOOL = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "require_approval": "never",
}


def _history() -> list[dict[str, Any]]:
    return [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "q"}],
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Let me look."}],
        },
        {
            "type": "mcp_approval_request",
            "id": "mcpr_1",
            "server_label": "deepwiki",
            "name": "ask",
            "arguments": "{}",
        },
        {
            "type": "mcp_approval_response",
            "approval_request_id": "mcpr_1",
            "approve": True,
        },
        {
            "type": "mcp_call",
            "id": "mcp_1",
            "server_label": "deepwiki",
            "name": "ask",
            "arguments": "{}",
            "approval_request_id": "mcpr_1",
            "output": "ans",
            "status": "completed",
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "done"}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "more"}],
        },
    ]


def _convert(target: str, shim: str | None, **kw: Any) -> tuple[Any, list[Any]]:
    pipe = ConversionPipeline(
        "open_responses", target, target_shim=shim, baseline=False, **kw
    )
    out = pipe.convert_request(
        {"model": "m", "max_tokens": 50, "input": _history(), "tools": [_TOOL]}
    )
    return pipe, out["messages"]


class TestANativeTargetWithoutApprovals:
    def test_no_message_is_left_empty(self) -> None:
        _, messages = _convert("messages", "anthropic--messages")
        assert all(m["content"] for m in messages)

    def test_the_turn_the_approval_split_is_one_turn(self) -> None:
        _, messages = _convert("messages", "anthropic--messages")
        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert [b["type"] for b in messages[1]["content"]] == [
            "text",
            "mcp_tool_use",
            "mcp_tool_result",
            "text",
        ]

    def test_a_settled_approval_is_dropped_without_a_warning(self) -> None:
        pipe, _ = _convert("messages", "anthropic--messages")
        assert not [w for w in pipe.warnings if "pproval" in str(w)]


class TestARequestThatExpandsAServer:
    def test_the_history_is_a_function_pair_not_native_blocks(self) -> None:
        # ``always`` needs approval, a native Anthropic target cannot ask, so the
        # server is expanded (the gateway intercepts) and the target sees functions.
        tool = {**_TOOL, "require_approval": "always"}
        pipe = ConversionPipeline(
            "open_responses",
            "messages",
            target_shim="anthropic--messages",
            baseline=False,
            mcp_executor=True,
        )
        ir = pipe.read_request(
            {"model": "m", "max_tokens": 50, "input": _history(), "tools": [tool]}
        )
        out = pipe.write_request(
            ir,
            mcp_listings={
                "deepwiki": [{"name": "ask", "input_schema": {"type": "object"}}]
            },
        )
        kinds = {b["type"] for m in out["messages"] for b in m["content"]}
        assert "mcp_tool_use" not in kinds
        assert "tool_use" in kinds
        assert "mcp_servers" not in out
