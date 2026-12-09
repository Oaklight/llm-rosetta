"""Running the calls an upstream makes to the tools of an MCP server.

Decision record: #1862, comment 7271795156.

**Why the gateway runs them.**  A client that declares an MCP server delegates
the connection and the call to the provider.  When the upstream cannot run MCP
itself, the server's tools reach it as function tools (see
``plan_mcp_groups``), and the upstream's calls to them are run here, with the
result handed back to the model.  The client gets the calls in its own shape.
There is deliberately no switch that returns the call to the client instead.

**Only members of an MCP group are run, never a plain function tool.**  A
function tool the client declared is the client's to run.  A call is run only
if its tool is a member of a declared, resolved MCP group (the request's
allow, deny and read-only filters already selected the members); any other call
is left alone, and a call to a tool that is not a member gets an error result
instead of a connection.

**Bounds, and what happens at each** (the defaults are in :class:`ExecPolicy`,
operator-configurable under ``mcp.exec``):

* calls per request: a call past the limit is not run and gets an error result;
* time per call and total time: a call that runs out of either gets an error
  result (``timeout``);
* size of one result and of all results: a result past the cap is cut and says
  so; once the total is spent, a result is replaced by an error result.

A result carries text only.  A block of another type (an image, a resource)
becomes a short placeholder that names its type and size, counts against the
caps, and is reported once with the server's name and the type.

**Failures.**  A connection, guard or protocol failure becomes an error result
that names the server and a category and nothing the server or the gateway
knows.  A tool-level error the server itself reports is passed through (capped,
and as untrusted as any other result) so the model can repair its call.

**Never twice.**  The executor runs each call once and holds no state.  The
loop that calls it keeps what ran in the conversation, so an upstream step that
is retried does not run a call again, and what ran is returned to the client
even when a later step fails.

**Same address policy as the fetch.**  Every call goes through
:func:`..transport.mcp_fetch.call_tool`: a public address, pinned, no redirect,
no proxy; a credential is revealed only for the request it authorizes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from llm_rosetta.contracts.usage import usage_object

from ..transport.mcp_exec import ExecPolicy
from ..transport.mcp_fetch import (
    BLOCKED_ADDRESS,
    FETCH_FAILED,
    TIMEOUT,
    TOO_LARGE,
    CalledTool,
    FetchPolicy,
    FetchRefused,
    call_tool,
)
from .mcp_resolve import credential_headers

#: Marks the end of a result that was cut at the cap.
TRUNCATED = "\n[truncated]"

#: The pseudo server a tool-search bridge's synthetic call is addressed to.
#: It is not an MCP server: the loop runs it through the bridge, and the
#: client never sees this name (the bridge rewrites the call into the
#: dialect's own tool-search items before the answer leaves the gateway).
BRIDGE_SERVER = "__tool_search__"

#: Result text for a call that was not run.
NOT_RUN = {
    "calls": "the request's budget of tool calls is spent",
    "time": "the request's time budget is spent",
    "results": "the request's budget of tool results is spent",
    "unknown": "this server has no such tool in this request",
    "arguments": "the call's arguments were not a JSON object",
}

Caller = Callable[..., Awaitable[CalledTool]]


@dataclass
class Budget:
    """What one request has spent so far; shared by all its steps."""

    policy: ExecPolicy = field(default_factory=ExecPolicy)
    started: float = field(default_factory=time.monotonic)
    calls: int = 0
    result_bytes: int = 0

    def remaining_s(self) -> float:
        return self.policy.total_time_s - (time.monotonic() - self.started)


@dataclass(frozen=True)
class McpServer:
    """A declared server the executor may call: where it is and how to log in."""

    url: str
    auth: Mapping[str, Any] = field(default_factory=dict)
    #: The tools the request's filters left as members.
    tools: frozenset[str] = frozenset()


@dataclass(frozen=True)
class McpCall:
    """One call the upstream made to a member of an MCP group."""

    call_id: str
    server: str
    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    #: The arguments text, when it did not parse as a JSON object.
    raw_arguments: str | None = None


@dataclass(frozen=True)
class McpResult:
    """What a call came to, for the model and for the client's ``mcp_call``."""

    call_id: str
    text: str
    is_error: bool
    #: Why the gateway could not run the call; ``None`` for a result the server
    #: gave (a tool-level error included) and for a denial.
    category: str | None = None


#: How an ``mcp_call.error`` names each failure the gateway itself had: the
#: OpenAI form (``MCPProtocolError`` or ``HTTPError``) and its code.  Only the
#: category is said, never what a server or the network answered.
_FAILURE_FORMS: dict[str, tuple[str, int]] = {
    BLOCKED_ADDRESS: ("http_error", 403),
    TIMEOUT: ("http_error", 504),
    FETCH_FAILED: ("http_error", 502),
    TOO_LARGE: ("mcp_protocol_error", -32603),
    "calls": ("http_error", 429),
    "time": ("http_error", 429),
    "results": ("http_error", 429),
    "unknown": ("mcp_protocol_error", -32602),
    "arguments": ("mcp_protocol_error", -32602),
}


def error_object(result: McpResult) -> dict[str, Any]:
    """The ``mcp_call.error`` object of a failed result (the OpenAI schema).

    A tool-level error the server reported, and a denial, are
    ``mcp_tool_execution_error`` with the text as ``content``.  A failure of the
    gateway's own is ``http_error`` or ``mcp_protocol_error`` with a code and
    the message the model read (server name and category only).
    """
    if result.category is None:
        return {"type": "mcp_tool_execution_error", "content": result.text}
    kind, code = _FAILURE_FORMS.get(result.category, ("http_error", 502))
    return {"type": kind, "code": code, "message": result.text}


@dataclass
class ExecOutcome:
    """The results, in the order of the calls, and the calls held back."""

    results: list[McpResult] = field(default_factory=list)
    #: Calls to a tool that needs approval: not run, answered by approval.
    held: list[McpCall] = field(default_factory=list)


def _failed(call: McpCall, text: str, category: str) -> McpResult:
    return McpResult(call.call_id, text, True, category)


def render(
    server: str, result: CalledTool, cap: int, *, warnings: Any = None
) -> tuple[str, bool]:
    """A tool result as the text the model reads, cut at ``cap`` bytes.

    Text blocks pass.  Another type becomes a placeholder naming its type and
    size, and one warning per result names the server and the types.

    Returns:
        The text (the cut marker included in ``cap``), and whether it was cut.
    """
    parts: list[str] = []
    omitted: list[str] = []
    for block in result.content:
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
            continue
        kind = str(block.get("mimeType") or block.get("type") or "content")
        size = _size_of(block)
        parts.append(f"[{kind}, {size} omitted]")
        omitted.append(str(block.get("type") or "content"))
    if not parts and result.structured is not None:
        parts.append(json.dumps(result.structured, default=str))
    if omitted:
        if warnings is not None:
            warnings.report_loss(
                f"A result of the MCP server {server!r} held {len(omitted)} "
                f"block(s) that are not text ({', '.join(sorted(set(omitted)))}); "
                "each was replaced by a placeholder",
                code="downgraded",
                subject=server,
            )
    text = "\n".join(parts)
    encoded = text.encode("utf-8")
    if len(encoded) <= cap:
        return text, False
    # The marker is part of what the cap pays for, so a result never exceeds it.
    keep = max(0, cap - len(TRUNCATED.encode("utf-8")))
    return encoded[:keep].decode("utf-8", errors="ignore") + TRUNCATED, True


def _size_of(block: Mapping[str, Any]) -> str:
    """The size of a block's payload, for the placeholder."""
    payload = block.get("data") or block.get("blob") or json.dumps(block, default=str)
    size = len(str(payload)) * 3 // 4 if block.get("data") else len(str(payload))
    return f"{size / 1024:.0f} KiB" if size >= 1024 else f"{size} B"


async def execute_calls(
    calls: Iterable[McpCall],
    servers: Mapping[str, McpServer],
    gated: Mapping[str, set[str] | None],
    budget: Budget,
    *,
    fetch_policy: FetchPolicy,
    caller: Caller | None = None,
    warnings: Any = None,
    bridge: Any = None,
) -> ExecOutcome:
    """Run the calls of one upstream step, once each, and return their results.

    Args:
        calls: The step's calls to members of MCP groups.
        servers: The declared servers by group name.
        gated: Per server, the tools that need approval (``None``: all of its
            tools).  Such a call is held, not run.
        budget: What the request has spent; updated.
        fetch_policy: The address policy (the operator's, as for the fetch).
        caller: Replaces :func:`call_tool` (tests).
        warnings: The conversion's warning sink, for losses (or ``None``).

    Returns:
        The results in the order of ``calls`` (without the held ones, which are
        listed apart).
    """
    caller = caller or call_tool
    outcome = ExecOutcome()
    semaphore = asyncio.Semaphore(budget.policy.concurrency)
    pending: list[tuple[int, McpCall]] = []
    results: dict[int, McpResult] = {}
    for index, call in enumerate(calls):
        refusal = _refuse(call, servers, gated, budget)
        if refusal is None:
            budget.calls += 1
            pending.append((index, call))
        elif refusal == "held":
            outcome.held.append(call)
        else:
            results[index] = _failed(call, NOT_RUN[refusal], refusal)

    async def run(index: int, call: McpCall) -> None:
        async with semaphore:
            if call.server == BRIDGE_SERVER:
                results[index] = (
                    bridge.run(call)
                    if bridge is not None
                    else _failed(call, NOT_RUN["unknown"], "unknown")
                )
                return
            results[index] = await _run_one(
                call, servers[call.server], budget, fetch_policy, caller, warnings
            )

    await asyncio.gather(*(run(i, c) for i, c in pending))
    outcome.results = [results[i] for i in sorted(results)]
    return outcome


def _refuse(
    call: McpCall,
    servers: Mapping[str, McpServer],
    gated: Mapping[str, set[str] | None],
    budget: Budget,
) -> str | None:
    """Why a call is not run, or ``None`` when it is.  ``"held"`` waits for approval."""
    server = servers.get(call.server)
    if server is None or call.tool not in server.tools:
        return "unknown"
    needs = gated.get(call.server, set())
    if needs is None or call.tool in needs:
        return "held"
    if call.raw_arguments is not None:
        return "arguments"
    if budget.calls >= budget.policy.max_calls:
        return "calls"
    if budget.remaining_s() <= 0:
        return "time"
    if budget.result_bytes >= budget.policy.total_result_bytes:
        return "results"
    return None


async def _run_one(
    call: McpCall,
    server: McpServer,
    budget: Budget,
    fetch_policy: FetchPolicy,
    caller: Caller,
    warnings: Any,
) -> McpResult:
    limit = min(budget.policy.call_time_s, budget.remaining_s())
    if limit <= 0:
        return _failed(call, NOT_RUN["time"], "time")
    try:
        answer = await caller(
            server.url,
            call.tool,
            dict(call.arguments),
            headers=credential_headers(server.auth),
            policy=dataclasses.replace(
                fetch_policy, max_response_size=budget.policy.response_bytes
            ),
            timeout=limit,
        )
    except FetchRefused as exc:
        # A category and the server's name; nothing the server or the gateway
        # knows about the failure.
        return _failed(
            call,
            f"MCP server {call.server!r} call failed: {exc.category}",
            exc.category,
        )
    except Exception:  # noqa: BLE001 - one bad call must not end the request
        return _failed(
            call,
            f"MCP server {call.server!r} call failed: {FETCH_FAILED}",
            FETCH_FAILED,
        )
    room = max(
        0,
        min(
            budget.policy.result_bytes,
            budget.policy.total_result_bytes - budget.result_bytes,
        ),
    )
    text, _ = render(call.server, answer, room, warnings=warnings)
    budget.result_bytes += len(text.encode("utf-8"))
    return McpResult(call.call_id, text, answer.is_error)


# ---------------------------------------------------------------------------
# The loop: one client request, several upstream steps
# ---------------------------------------------------------------------------
#
# The state of the loop is the client's own body.  Step ``k`` is the whole
# ordinary request path (conversion, failover, retries, quota) run on the
# client's body plus what the earlier steps did, written in the client's own
# shape.  That is the body the client would send itself on its next request, so
# a request and a loop step are the same thing, and nothing about the calls
# that ran is kept anywhere else.  A step that fails and is retried is retried
# with the same history, so an executed call is never run twice.


@dataclass
class McpRequestState:
    """What the first step learned about the MCP servers of this request."""

    servers: dict[str, McpServer] = field(default_factory=dict)
    gated: dict[str, set[str] | None] = field(default_factory=dict)
    listings: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    fetch_policy: FetchPolicy = field(default_factory=FetchPolicy)
    exec_policy: ExecPolicy = field(default_factory=ExecPolicy)
    warnings: Any = None
    #: The tool-search bridge, when this request uses one (see
    #: :mod:`.tool_search_bridge`).  Typed as ``Any`` to keep the loop free of
    #: an import cycle.
    bridge: Any = None

    @property
    def expanded(self) -> bool:
        return bool(self.servers)


def adapter_for(source_provider: str) -> type[ClientAdapter] | None:
    """The adapter of a client format, or ``None`` when the gateway cannot run its calls.

    One adapter per client format keeps what the loop needs to know about a
    body (where its calls are, how a result is written beside a call, how a
    later step's history is made) in one place; the loop itself is the same for
    every format.
    """
    from llm_rosetta.api import resolve_format

    from .mcp_adapters import ADAPTERS

    return {**_ADAPTERS, **ADAPTERS}.get(resolve_format(source_provider))


def has_mcp_adapter(source_provider: str) -> bool:
    """Whether the gateway can run the calls of a request in this client format."""
    return adapter_for(source_provider) is not None


def serves_mcp(source_provider: str, body: Mapping[str, Any]) -> bool:
    """Whether the gateway runs the calls of this request when it expands a server.

    The format needs an adapter, and a streaming request needs the format's
    adapter to replay a finished body as a stream: a streaming request it
    cannot replay is not expanded, because its calls would reach the client as
    plain function calls that nothing runs.
    """
    adapter = adapter_for(source_provider)
    if adapter is None:
        return False
    return adapter.streams or not body.get("stream")


def declares_mcp(source_provider: str, body: Mapping[str, Any]) -> bool:
    """Whether a request of this client format may need the MCP loop."""
    adapter = adapter_for(source_provider)
    return (
        adapter is not None
        and serves_mcp(source_provider, body)
        and adapter.declares_mcp(body)
    )


def state_from_pipeline(
    pipeline: Any, fetch_policy: FetchPolicy, exec_policy: ExecPolicy
) -> McpRequestState | None:
    """The loop's state for a prepared request, or ``None`` when it has no loop.

    A request has a loop when the plan expanded at least one MCP server for it.
    """
    plan = pipeline.context.options.get("mcp_plan")
    if plan is None or not plan.expanded:
        return None
    groups = (pipeline.ir_request or {}).get("tool_groups") or {}
    state = McpRequestState(
        fetch_policy=fetch_policy,
        exec_policy=exec_policy,
        warnings=pipeline.warnings,
        gated=dict(plan.gated),
        listings={
            k: list(v)
            for k, v in (pipeline.context.options.get("mcp_listings") or {}).items()
        },
    )
    for name in plan.expanded:
        decl = groups[name]["source"]
        state.servers[name] = McpServer(
            url=decl["origin"]["value"],
            auth=decl.get("auth") or {},
            tools=frozenset(plan.members.get(name, ())),
        )
    return state


def relax_tool_choice(choice: Any) -> Any:
    """What a Responses ``tool_choice`` becomes once a step has run its call.

    ``required`` and every form that forces one tool (``function``, ``custom``,
    ``mcp``, ``namespace``) are met by that call, so the next step is free
    (``auto``).  An ``allowed_tools`` object keeps its restriction and drops
    its ``required`` mode.  ``none`` and ``auto`` stand as they are.
    """
    if choice == "required":
        return "auto"
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind == "allowed_tools":
            return (
                {**choice, "mode": "auto"}
                if choice.get("mode") == "required"
                else choice
            )
        if kind in ("function", "custom", "mcp", "namespace"):
            return "auto"
    return choice


class ClientAdapter(Protocol):
    """How the loop reads and writes the body of one client format.

    The loop is the same for every format: it finds the calls a step made,
    runs them, writes each result beside its call and builds the next step from
    the history.  Everything that depends on the shape of the client's body is
    behind this interface.  An adapter is a class of static and class methods;
    the loop passes the class around, not an instance.

    ``approvals`` says whether the format has an approval concept.  A format
    without one means "not declared" (decision record 7271795156, item 5): the
    plan gates nothing, and the loop never holds a call or asks.
    """

    approvals: ClassVar[bool]
    #: Whether a finished body of this format can be replayed as a stream
    #: (``BaseConverter.replay_response_stream`` writes it).  A format that
    #: cannot is served only for a non-streaming request.
    streams: ClassVar[bool]

    @staticmethod
    def declares_mcp(body: Mapping[str, Any]) -> bool:
        """Whether the client's body declares an MCP server (a cheap pre-check)."""
        ...

    @classmethod
    def pending(cls, body: Mapping[str, Any]) -> list[McpCall]:
        """The calls to an MCP server's tools this step made and nobody ran."""
        ...

    @classmethod
    def has_client_calls(cls, body: Mapping[str, Any]) -> bool:
        """A call to a tool the client declared itself (a mixed turn)."""
        ...

    @classmethod
    def complete(
        cls, body: Mapping[str, Any], results: Mapping[str, McpResult]
    ) -> list[dict[str, Any]]:
        """The step's output items, each run call carrying its result."""
        ...

    @staticmethod
    def next_body(
        original: Mapping[str, Any],
        earlier: list[dict[str, Any]],
        listings: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """The client's body plus what the earlier steps did."""
        ...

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
        """The one response the client gets: every step's output, in order.

        ``original`` is the client's own request body: a format whose answer
        depends on what the client asked for (Google's
        ``includeServerSideToolInvocations``) reads it there.
        """
        ...

    @staticmethod
    def usage_of(body: Mapping[str, Any]) -> Any:
        """The usage object a step's body carries."""
        ...

    @staticmethod
    def without_items(body: Mapping[str, Any]) -> dict[str, Any]:
        """The step's body with its output items taken out (what is left to merge)."""
        ...

    @staticmethod
    def empty_body() -> dict[str, Any]:
        """A body with nothing in it, for a merge when no step answered."""
        ...

    @classmethod
    def ask(
        cls, output: list[dict[str, Any]], held: list[McpCall]
    ) -> list[dict[str, Any]]:
        """The output with each held call replaced by its approval request."""
        ...


class ResponsesAdapter:
    """The Responses client's shape of an executed MCP call.

    A call the gateway has not run is an ``mcp_call`` item with no ``output``
    and no ``error``; a call it ran has one of the two.
    """

    approvals: ClassVar[bool] = True
    streams: ClassVar[bool] = True

    @staticmethod
    def _items(body: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [i for i in body.get("output") or [] if isinstance(i, dict)]

    @classmethod
    def pending(cls, body: Mapping[str, Any]) -> list[McpCall]:
        calls: list[McpCall] = []
        for item in cls._items(body):
            if (
                item.get("type") != "mcp_call"
                or item.get("output") is not None
                or item.get("error")
            ):
                continue
            raw = item.get("arguments")
            arguments: Any = {}
            raw_arguments = None
            if isinstance(raw, str) and raw.strip():
                try:
                    arguments = json.loads(raw)
                except ValueError:
                    arguments = None
                if not isinstance(arguments, dict):
                    arguments, raw_arguments = {}, raw
            calls.append(
                McpCall(
                    str(item.get("id") or ""),
                    str(item.get("server_label") or ""),
                    str(item.get("name") or ""),
                    arguments,
                    raw_arguments,
                )
            )
        return calls

    @staticmethod
    def declares_mcp(body: Mapping[str, Any]) -> bool:
        """Whether the client's body declares an MCP server (a cheap pre-check)."""
        return any(
            isinstance(t, dict) and t.get("type") == "mcp"
            for t in body.get("tools") or ()
        )

    @classmethod
    def has_client_calls(cls, body: Mapping[str, Any]) -> bool:
        """A call to a tool the client declared itself (a mixed turn)."""
        return any(i.get("type") == "function_call" for i in cls._items(body))

    @classmethod
    def complete(
        cls, body: Mapping[str, Any], results: Mapping[str, McpResult]
    ) -> list[dict[str, Any]]:
        """The step's output with each run call carrying its result."""
        out: list[dict[str, Any]] = []
        for item in cls._items(body):
            result = results.get(str(item.get("id") or ""))
            if item.get("type") == "mcp_call" and result is not None:
                item = dict(item)
                if result.is_error:
                    item["error"] = error_object(result)
                    item["status"] = "failed"
                else:
                    item["output"] = result.text
                    item["status"] = "completed"
            out.append(item)
        return out

    @staticmethod
    def next_body(
        original: Mapping[str, Any],
        earlier: list[dict[str, Any]],
        listings: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """The client's body plus what the earlier steps did.

        The servers' listings ride along as ``mcp_list_tools`` items, which is
        how a client carries them back: a later step finds its tools in the
        history and does not fetch them again.
        """
        body = dict(original)
        if "tool_choice" in body:
            # A forcing choice is answered by the step that ran the call; left
            # in place it would force the next step to call again, until the
            # budget ends it.
            body["tool_choice"] = relax_tool_choice(body["tool_choice"])
        items = body.get("input")
        if isinstance(items, str):
            items = [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": items}],
                }
            ]
        carried = [
            {
                "type": "mcp_list_tools",
                "id": f"mcpl_{name}",
                "server_label": name,
                "tools": tools,
            }
            for name, tools in listings.items()
        ]
        body["input"] = [*(items or []), *carried, *earlier]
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
        """The one response the client gets: every step's output, in order."""
        merged = dict(last)
        merged["output"] = [*earlier, *(last.get("output") or [])]
        if usage:
            merged["usage"] = dict(usage)
        if status is not None:
            merged["status"] = status
            merged["incomplete_details"] = {"reason": reason} if reason else None
        return merged

    @staticmethod
    def usage_of(body: Mapping[str, Any]) -> Any:
        return usage_object("open_responses", body)

    @staticmethod
    def without_items(body: Mapping[str, Any]) -> dict[str, Any]:
        return {**body, "output": []}

    @staticmethod
    def empty_body() -> dict[str, Any]:
        return {"id": "", "object": "response", "output": [], "model": ""}

    @classmethod
    def ask(
        cls, output: list[dict[str, Any]], held: list[McpCall]
    ) -> list[dict[str, Any]]:
        """The step's output with each held call replaced by its approval request."""
        from .mcp_approval import approval_request_item

        by_id = {c.call_id: c for c in held}
        return [
            approval_request_item(by_id[str(i.get("id") or "")])
            if i.get("type") == "mcp_call" and str(i.get("id") or "") in by_id
            else i
            for i in output
        ]


#: The adapter of each client format (by wire format).
_ADAPTERS: dict[str, type[ClientAdapter]] = {"open_responses": ResponsesAdapter}


def add_usage(total: dict[str, Any], usage: Any) -> None:
    """Add one step's ``usage`` into the running total (numbers add, objects recurse)."""
    if not isinstance(usage, Mapping):
        return
    for key, value in usage.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value
        elif isinstance(value, Mapping):
            add_usage(total.setdefault(key, {}), value)


Step = Callable[[dict[str, Any]], Awaitable[tuple[Any, dict[str, Any]]]]


def _json_response(body: Mapping[str, Any], like: Any) -> Any:
    from llm_rosetta_gateway._vendor.httpserver import JSONResponse

    return JSONResponse(dict(body))


async def run_loop(
    first: tuple[Any, dict[str, Any]],
    body: dict[str, Any],
    state: McpRequestState,
    step: Step,
    *,
    caller: Caller | None = None,
    earlier: list[dict[str, Any]] | None = None,
    budget: Budget | None = None,
    adapter: type[ClientAdapter] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run the upstream steps of one client request until the model is done.

    Args:
        first: What the first step returned (its response and profile).
        body: The client's own body.
        state: The servers, tools and bounds the first step learned.
        step: Runs one step on a client body: the ordinary request path.
        caller: Replaces :func:`call_tool` (tests).
        earlier: Items that already ran before the first step (the calls an
            approval released); they head the client's output.
        budget: What the request has spent already (the same release).
        adapter: The client format's adapter (the Responses one by default).

    Returns:
        The one response the client gets, and the profile.  The response holds
        every step's output in order, with each executed call carrying its
        result; usage is the sum of the steps'.  It is returned even when a
        later step fails, as ``incomplete`` with the reason, so the client's
        history shows the side effects that happened.
    """
    adapter = adapter or ResponsesAdapter
    budget = budget or Budget(state.exec_policy)
    earlier = list(earlier or [])
    usage: dict[str, Any] = {}
    response, profile = first
    stats = {"steps": 1, "calls": 0, "failed": 0}
    closing = False
    while True:
        if response.status_code != 200:
            return _after_failure(
                adapter, earlier, usage, response, profile, stats, original=body
            )
        data = json.loads(bytes(response.body).decode("utf-8"))
        add_usage(usage, adapter.usage_of(data))
        calls = adapter.pending(data)
        if not calls or closing:
            merged = adapter.merge(
                earlier,
                data,
                usage,
                original=body,
                **({"status": "incomplete", "reason": "mcp_budget"} if calls else {}),
            )
            return _finish(merged, profile, stats, response)
        outcome = await execute_calls(
            calls,
            state.servers,
            state.gated,
            budget,
            fetch_policy=state.fetch_policy,
            caller=caller,
            warnings=state.warnings,
            bridge=state.bridge,
        )
        results = {r.call_id: r for r in outcome.results}
        stats["calls"] += len(results)
        stats["failed"] += sum(1 for r in results.values() if r.is_error)
        done = adapter.complete(data, results)
        if outcome.held:
            # Interception: a call that needs approval is not run.  The client
            # is asked about the very call the model made, and what ran in this
            # step is returned with the question (#1862, record 7271795156).
            earlier.extend(adapter.ask(done, outcome.held))
            tail = adapter.without_items(data)
            return _finish(
                adapter.merge(earlier, tail, usage, original=body),
                profile,
                stats,
                response,
            )
        earlier.extend(done)
        if adapter.has_client_calls(data):
            # A mixed turn: the model also called a tool the client declared.
            # What the gateway could run has run; the client runs the rest and
            # sends everything back, and that is the next request.
            tail = adapter.without_items(data)
            return _finish(
                adapter.merge(earlier, tail, usage, original=body),
                profile,
                stats,
                response,
            )
        if budget.remaining_s() <= 0:
            tail = adapter.without_items(data)
            merged = adapter.merge(
                earlier,
                tail,
                usage,
                status="incomplete",
                reason="max_time",
                original=body,
            )
            return _finish(merged, profile, stats, response)
        next_body = adapter.next_body(body, earlier, state.listings)
        if stats["steps"] >= budget.policy.max_steps:
            # Out of steps: one last call with tools off, so the model answers
            # from what it has.
            next_body["tool_choice"] = "none"
            closing = True
            if state.warnings is not None:
                state.warnings.report_loss(
                    f"The request used its {budget.policy.max_steps} steps of "
                    "MCP tool calls; the model was asked to answer without more",
                    code="downgraded",
                    subject="mcp",
                )
        try:
            response, profile_k = await step(next_body)
        except Exception:  # noqa: BLE001 - what ran must still reach the client
            tail = adapter.without_items(data)
            merged = adapter.merge(
                earlier,
                tail,
                usage,
                status="incomplete",
                reason="upstream_error",
                original=body,
            )
            return _finish(merged, profile, stats, response)
        stats["steps"] += 1
        profile = _merge_profile(profile, profile_k)


def _merge_profile(first: dict[str, Any], later: dict[str, Any]) -> dict[str, Any]:
    merged = dict(first)
    for key in ("upstream_ms",):
        if key in later:
            merged[key] = merged.get(key, 0) + later[key]
    return merged


def _after_failure(
    adapter: type[ClientAdapter],
    earlier: list[dict[str, Any]],
    usage: dict[str, Any],
    response: Any,
    profile: dict[str, Any],
    stats: dict[str, int],
    *,
    original: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """A step failed: nothing ran in it, but earlier steps' calls did."""
    profile = {**profile, "mcp_steps": stats["steps"], "mcp_calls": stats["calls"]}
    if not earlier:
        return response, profile
    merged = adapter.merge(
        earlier,
        adapter.empty_body(),
        usage,
        status="incomplete",
        reason="upstream_error",
        original=original,
    )
    return _json_response(merged, response), profile


def _finish(
    merged: Mapping[str, Any], profile: dict[str, Any], stats: dict[str, int], like: Any
) -> tuple[Any, dict[str, Any]]:
    profile = {
        **profile,
        "mcp_steps": stats["steps"],
        "mcp_calls": stats["calls"],
        "mcp_failed": stats["failed"],
    }
    return _json_response(merged, like), profile
