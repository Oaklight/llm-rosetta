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

from llm_rosetta.contracts.usage import usage_object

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
        original: Mapping[str, Any] | None = None,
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
        return usage_object("messages", body)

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
        original: Mapping[str, Any] | None = None,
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
        return usage_object("google_interactions", body)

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


#: The request flag that makes generateContent show the calls Google ran.
_INVOCATION_KEYS = (
    "includeServerSideToolInvocations",
    "include_server_side_tool_invocations",
)


def _asked_for_invocations(original: Mapping[str, Any] | None) -> bool:
    """Whether the client asked to see the provider-run calls it gets back."""
    config = (original or {}).get("toolConfig") or (original or {}).get("tool_config")
    if not isinstance(config, dict):
        return False
    return any(bool(config.get(key)) for key in _INVOCATION_KEYS)


def _candidate(body: Mapping[str, Any] | None) -> dict[str, Any]:
    """The first candidate of a generateContent body, or an empty one."""
    candidates = (body or {}).get("candidates") or []
    first = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    return first


def _parts(body: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    content = _candidate(body).get("content") or {}
    return [p for p in content.get("parts") or [] if isinstance(p, dict)]


def _mcp_part(part: Mapping[str, Any]) -> Any:
    """The ``toolCall`` / ``toolResponse`` payload of a part, if it has one."""
    return (
        part.get("toolCall")
        or part.get("tool_call")
        or part.get("toolResponse")
        or part.get("tool_response")
    )


def _google_name(server: str, tool: str) -> str:
    """``server:tool`` as generateContent names an MCP call (measured)."""
    return f"{server}:{tool}" if server else tool


class GenerateContentAdapter:
    """The generateContent client's shape of an executed MCP call.

    Google shows the calls it runs only to a client that set
    ``toolConfig.includeServerSideToolInvocations`` (measured 2026-12-01: with
    the flag a ``toolCall`` part and its ``toolResponse`` part; without it,
    text only).  So the loop reads and writes the parts while it runs, and the
    final answer keeps them only when the client asked: ``merge`` drops them
    otherwise, which is what the API would have answered.

    The history leg cannot carry the parts back (replayed they are a 400), so
    the next step carries the earlier calls and results as the parts they are
    in the client's body and lets the converter write them as the function
    pair history takes.
    """

    approvals: ClassVar[bool] = False
    #: The converter writes the stream parts of a finished MCP turn.
    streams: ClassVar[bool] = True

    @staticmethod
    def declares_mcp(body: Mapping[str, Any]) -> bool:
        """Whether the client's body declares an MCP server (a cheap pre-check)."""
        return any(
            isinstance(tool, dict) and tool.get("mcpServers")
            for tool in body.get("tools") or ()
        )

    @classmethod
    def pending(cls, body: Mapping[str, Any]) -> list[McpCall]:
        parts = _parts(body)
        answered = {
            str(_mcp_part(p).get("id") or "")
            for p in parts
            if isinstance(_mcp_part(p), dict)
            and ("toolResponse" in p or "tool_response" in p)
        }
        calls: list[McpCall] = []
        for part in parts:
            call = part.get("toolCall") or part.get("tool_call")
            if not isinstance(call, dict) or str(call.get("id") or "") in answered:
                continue
            name = str(call.get("toolName") or call.get("tool_name") or "")
            server, _, tool = name.partition(":")
            arguments = call.get("args")
            calls.append(
                McpCall(
                    str(call.get("id") or ""),
                    server if tool else "",
                    tool if tool else name,
                    arguments if isinstance(arguments, dict) else {},
                )
            )
        return calls

    @classmethod
    def has_client_calls(cls, body: Mapping[str, Any]) -> bool:
        """A call to a tool the client declared itself (a mixed turn)."""
        return any("functionCall" in p or "function_call" in p for p in _parts(body))

    @classmethod
    def complete(
        cls, body: Mapping[str, Any], results: Mapping[str, McpResult]
    ) -> list[dict[str, Any]]:
        """The candidate's parts, each run call followed by its result part."""
        out: list[dict[str, Any]] = []
        for part in _parts(body):
            out.append(part)
            call = part.get("toolCall") or part.get("tool_call")
            if not isinstance(call, dict):
                continue
            result = results.get(str(call.get("id") or ""))
            if result is None:
                continue
            payload: dict[str, Any] = {
                "content": _text_blocks(result.text),
            }
            if result.is_error:
                payload["isError"] = True
            out.append(
                {
                    "toolResponse": {
                        "id": call.get("id"),
                        "name": call.get("toolName") or call.get("tool_name"),
                        "response": {"call_tool_result_json": json.dumps(payload)},
                    }
                }
            )
        return out

    @staticmethod
    def next_body(
        original: Mapping[str, Any],
        earlier: list[dict[str, Any]],
        listings: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """The client's body plus what the earlier steps did, as a model turn.

        The converter reads the parts as the MCP calls they are and writes them
        to the upstream as the function pair history takes.
        """
        body = dict(original)
        contents = list(body.get("contents") or [])
        if earlier:
            contents.append({"role": "model", "parts": list(earlier)})
        body["contents"] = contents
        config = body.get("toolConfig") or body.get("tool_config")
        if isinstance(config, dict):
            choice = config.get("functionCallingConfig") or config.get(
                "function_calling_config"
            )
            if isinstance(choice, dict) and choice.get("mode") == "ANY":
                # A forcing choice is answered by the step that ran the call.
                relaxed = {**choice, "mode": "AUTO"}
                key = (
                    "functionCallingConfig"
                    if "functionCallingConfig" in config
                    else "function_calling_config"
                )
                body["toolConfig" if "toolConfig" in body else "tool_config"] = {
                    **config,
                    key: relaxed,
                }
        return body

    @staticmethod
    def merge(
        earlier: list[dict[str, Any]],
        last: Mapping[str, Any],
        usage: Mapping[str, Any],
        *,
        status: str | None = None,
        reason: str | None = None,
        original: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The one response the client gets, trimmed to what it asked to see."""
        merged = dict(last)
        parts = [*earlier, *_parts(last)]
        if not _asked_for_invocations(original):
            # The API answers text only to a client that did not ask for the
            # provider-run calls, so the gateway's own calls are not shown.
            parts = [p for p in parts if _mcp_part(p) is None]
        candidates = list(merged.get("candidates") or [])
        first = (
            dict(candidates[0])
            if candidates and isinstance(candidates[0], dict)
            else {}
        )
        # The last step's own finish reason stays: only the parts are the
        # whole turn's.
        first["content"] = {"role": "model", "parts": parts}
        merged["candidates"] = [first, *candidates[1:]]
        if usage:
            merged["usageMetadata"] = dict(usage)
        return merged

    @staticmethod
    def usage_of(body: Mapping[str, Any]) -> Any:
        return usage_object("google_generate", body)

    @staticmethod
    def without_items(body: Mapping[str, Any]) -> dict[str, Any]:
        return {**body, "candidates": []}

    @staticmethod
    def empty_body() -> dict[str, Any]:
        return {"candidates": []}

    @classmethod
    def ask(
        cls, output: list[dict[str, Any]], held: list[McpCall]
    ) -> list[dict[str, Any]]:
        raise AssertionError("a Gemini client has no approval concept")


#: The adapter of each client format beyond Responses (by wire format).
ADAPTERS: dict[str, type] = {
    "messages": MessagesAdapter,
    "google_interactions": InteractionsAdapter,
    "google_generate": GenerateContentAdapter,
}
