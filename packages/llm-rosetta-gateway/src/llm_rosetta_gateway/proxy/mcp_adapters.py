"""The client-format adapters of the MCP loop, beyond the Responses client.

Decision record: #1862, comments 7271795156 and 7295783404.  Each adapter reads
and writes the body of one client format for ``run_loop`` (see
:class:`~llm_rosetta_gateway.proxy.mcp_loop.ClientAdapter`).  The converter
that reads a client's request and writes its response knows these blocks
already; the adapter only finds the calls the gateway has to run in the body
the pipeline wrote, appends each result beside its call, and builds the next
step's history.

**No approval concept.**  Anthropic's connector has no approval field, so a
declaration from it means "not declared" for approval (decision item 5): the
plan gates nothing, the loop holds nothing and asks nothing, and
``approvals`` is false.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, ClassVar

from .mcp_loop import McpCall, McpResult


def _text_blocks(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text}]


class MessagesAdapter:
    """The Anthropic Messages client's shape of an executed MCP call.

    A call the gateway has not run is an ``mcp_tool_use`` block with no
    ``mcp_tool_result`` after it (the converter writes a pending call that way
    on the response leg); a call it ran is followed by its result block in the
    same assistant message, which is the pair the API itself returns.
    """

    approvals: ClassVar[bool] = False
    #: The converter writes the stream blocks of a finished MCP turn
    #: (``replay_response_stream``), so a streaming client is served too.
    streams: ClassVar[bool] = True

    @staticmethod
    def _blocks(body: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [b for b in body.get("content") or [] if isinstance(b, dict)]

    @staticmethod
    def declares_mcp(body: Mapping[str, Any]) -> bool:
        """Whether the client's body declares an MCP server (a cheap pre-check)."""
        if body.get("mcp_servers"):
            return True
        return any(
            isinstance(t, dict) and t.get("type") == "mcp_toolset"
            for t in body.get("tools") or ()
        )

    @classmethod
    def pending(cls, body: Mapping[str, Any]) -> list[McpCall]:
        blocks = cls._blocks(body)
        answered = {
            b.get("tool_use_id") for b in blocks if b.get("type") == "mcp_tool_result"
        }
        calls: list[McpCall] = []
        for block in blocks:
            if block.get("type") != "mcp_tool_use" or block.get("id") in answered:
                continue
            arguments = block.get("input")
            calls.append(
                McpCall(
                    str(block.get("id") or ""),
                    str(block.get("server_name") or ""),
                    str(block.get("name") or ""),
                    arguments if isinstance(arguments, dict) else {},
                )
            )
        return calls

    @classmethod
    def has_client_calls(cls, body: Mapping[str, Any]) -> bool:
        """A call to a tool the client declared itself (a mixed turn)."""
        return any(b.get("type") == "tool_use" for b in cls._blocks(body))

    @classmethod
    def complete(
        cls, body: Mapping[str, Any], results: Mapping[str, McpResult]
    ) -> list[dict[str, Any]]:
        """The step's content blocks, each run call followed by its result."""
        out: list[dict[str, Any]] = []
        for block in cls._blocks(body):
            out.append(block)
            result = results.get(str(block.get("id") or ""))
            if block.get("type") == "mcp_tool_use" and result is not None:
                out.append(
                    {
                        "type": "mcp_tool_result",
                        "tool_use_id": block["id"],
                        "is_error": result.is_error,
                        "content": _text_blocks(result.text),
                    }
                )
        return out

    @staticmethod
    def next_body(
        original: Mapping[str, Any],
        earlier: list[dict[str, Any]],
        listings: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """The client's body plus what the earlier steps did.

        The earlier blocks are one assistant message after the client's own
        messages.  The listings do not ride along: ``mcp_tool_listing`` is
        accepted only under a beta header a converter cannot send, so a later
        step finds the tools through the fetch cache instead.
        """
        body = dict(original)
        messages = list(body.get("messages") or [])
        if earlier:
            messages.append({"role": "assistant", "content": list(earlier)})
        body["messages"] = messages
        if "tool_choice" in body and isinstance(body["tool_choice"], dict):
            if body["tool_choice"].get("type") in ("any", "tool"):
                # A forcing choice is answered by the step that ran the call.
                body["tool_choice"] = {"type": "auto"}
        return body

    @staticmethod
    def merge(
        earlier: list[dict[str, Any]],
        last: Mapping[str, Any],
        usage: Mapping[str, Any],
        *,
        status: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """The one message the client gets: every step's blocks, in order."""
        merged = dict(last)
        merged["content"] = [*earlier, *(last.get("content") or [])]
        if usage:
            merged["usage"] = dict(usage)
        if status is not None:
            # The turn stopped short of an answer; Anthropic's ``pause_turn``
            # is the stop reason that says to send it back to continue.
            merged["stop_reason"] = "pause_turn"
            merged["stop_details"] = {"reason": reason} if reason else None
        return merged

    @staticmethod
    def usage_of(body: Mapping[str, Any]) -> Any:
        return body.get("usage")

    @staticmethod
    def without_items(body: Mapping[str, Any]) -> dict[str, Any]:
        return {**body, "content": []}

    @staticmethod
    def empty_body() -> dict[str, Any]:
        return {
            "id": "",
            "type": "message",
            "role": "assistant",
            "model": "",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
        }

    @classmethod
    def ask(
        cls, output: list[dict[str, Any]], held: list[McpCall]
    ) -> list[dict[str, Any]]:
        raise AssertionError("an Anthropic client has no approval concept")


_STEP_TYPES = frozenset(
    {"user_input", "model_output", "thought", "function_call", "function_result"}
)


def _bare_tool(name: str, server: str) -> str:
    """The tool's own name: a step's ``name`` is ``<server>:<tool>`` (measured)."""
    for separator in (":", "_"):
        prefix = f"{server}{separator}"
        if server and name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix) :]
    return name


class InteractionsAdapter:
    """The Gemini Interactions client's shape of an executed MCP call.

    A call the gateway has not run is a ``mcp_server_tool_call`` step with no
    ``mcp_server_tool_result`` step for its id (the converter writes a pending
    call that way on the response leg); a call it ran is followed by a result
    step whose ``result.call_tool_result_json`` is the MCP ``CallToolResult``
    as a JSON string, and the interaction is ``completed``.  Both steps name the
    tool ``<server>:<tool>``, measured live (2026-12-01).
    """

    approvals: ClassVar[bool] = False
    #: The converter writes the stream events of a finished MCP turn
    #: (``replay_response_stream``: the call and result steps keep their own
    #: index and their ``step.stop``), so a streaming client is served too.
    streams: ClassVar[bool] = True

    @staticmethod
    def _steps(body: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [s for s in body.get("steps") or [] if isinstance(s, dict)]

    @staticmethod
    def declares_mcp(body: Mapping[str, Any]) -> bool:
        """Whether the client's body declares an MCP server (a cheap pre-check)."""
        return any(
            isinstance(t, dict) and t.get("type") == "mcp_server"
            for t in body.get("tools") or ()
        )

    @classmethod
    def pending(cls, body: Mapping[str, Any]) -> list[McpCall]:
        steps = cls._steps(body)
        answered = {
            s.get("call_id") for s in steps if s.get("type") == "mcp_server_tool_result"
        }
        calls: list[McpCall] = []
        for step in steps:
            if step.get("type") != "mcp_server_tool_call" or step.get("id") in answered:
                continue
            server = str(step.get("server_name") or "")
            arguments = step.get("arguments")
            calls.append(
                McpCall(
                    str(step.get("id") or ""),
                    server,
                    _bare_tool(str(step.get("name") or ""), server),
                    arguments if isinstance(arguments, dict) else {},
                )
            )
        return calls

    @classmethod
    def has_client_calls(cls, body: Mapping[str, Any]) -> bool:
        """A call to a tool the client declared itself (a mixed turn)."""
        return any(s.get("type") == "function_call" for s in cls._steps(body))

    @classmethod
    def complete(
        cls, body: Mapping[str, Any], results: Mapping[str, McpResult]
    ) -> list[dict[str, Any]]:
        """The step's steps, each run call followed by its result step."""
        out: list[dict[str, Any]] = []
        for step in cls._steps(body):
            out.append(step)
            result = results.get(str(step.get("id") or ""))
            if step.get("type") == "mcp_server_tool_call" and result is not None:
                payload: dict[str, Any] = {
                    "content": _text_blocks(result.text),
                }
                if result.is_error:
                    payload["isError"] = True
                done: dict[str, Any] = {
                    "type": "mcp_server_tool_result",
                    "call_id": step["id"],
                    "name": step.get("name", ""),
                    "result": {"call_tool_result_json": json.dumps(payload)},
                }
                if step.get("server_name"):
                    done["server_name"] = step["server_name"]
                out.append(done)
        return out

    @staticmethod
    def next_body(
        original: Mapping[str, Any],
        earlier: list[dict[str, Any]],
        listings: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """The client's body plus what the earlier steps did, as input steps."""
        body = dict(original)
        given = body.get("input")
        if isinstance(given, str):
            steps: list[Any] = [
                {"type": "user_input", "content": [{"type": "text", "text": given}]}
            ]
        elif (
            isinstance(given, list)
            and given
            and isinstance(given[0], dict)
            and given[0].get("type") in _STEP_TYPES
        ):
            steps = list(given)
        elif isinstance(given, list) and given:
            steps = [{"type": "user_input", "content": list(given)}]
        else:
            steps = []
        body["input"] = [*steps, *earlier]
        config = body.get("generation_config")
        if isinstance(config, dict) and "tool_choice" in config:
            # A forcing choice is answered by the step that ran the call.
            choice = config["tool_choice"]
            if choice == "any":
                relaxed: Any = "auto"
            elif isinstance(choice, dict) and isinstance(
                choice.get("allowed_tools"), dict
            ):
                relaxed = {"allowed_tools": {**choice["allowed_tools"], "mode": "auto"}}
            else:
                relaxed = choice
            body["generation_config"] = {**config, "tool_choice": relaxed}
        return body

    @staticmethod
    def merge(
        earlier: list[dict[str, Any]],
        last: Mapping[str, Any],
        usage: Mapping[str, Any],
        *,
        status: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """The one interaction the client gets: every step's steps, in order."""
        merged = dict(last)
        merged["steps"] = [*earlier, *(last.get("steps") or [])]
        if usage:
            merged["usage"] = dict(usage)
        if status is not None:
            merged["status"] = "incomplete"
        return merged

    @staticmethod
    def usage_of(body: Mapping[str, Any]) -> Any:
        return body.get("usage")

    @staticmethod
    def without_items(body: Mapping[str, Any]) -> dict[str, Any]:
        return {**body, "steps": []}

    @staticmethod
    def empty_body() -> dict[str, Any]:
        return {
            "id": "",
            "object": "interaction",
            "model": "",
            "status": "completed",
            "steps": [],
        }

    @classmethod
    def ask(
        cls, output: list[dict[str, Any]], held: list[McpCall]
    ) -> list[dict[str, Any]]:
        raise AssertionError("a Gemini client has no approval concept")


#: The adapter of each client format beyond Responses (by wire format).
ADAPTERS: dict[str, type] = {
    "messages": MessagesAdapter,
    "google_interactions": InteractionsAdapter,
}
