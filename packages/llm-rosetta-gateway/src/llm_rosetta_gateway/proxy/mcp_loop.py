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
import json
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..transport.mcp_fetch import CalledTool, FetchPolicy, FetchRefused, call_tool
from .mcp_resolve import credential_headers

#: Marks the end of a result that was cut at the cap.
TRUNCATED = "\n[truncated]"

#: Result text for a call that was not run.
NOT_RUN = {
    "calls": "the request's budget of tool calls is spent",
    "time": "the request's time budget is spent",
    "results": "the request's budget of tool results is spent",
    "unknown": "this server has no such tool in this request",
    "arguments": "the call's arguments were not a JSON object",
}

Caller = Callable[..., Awaitable[CalledTool]]


@dataclass(frozen=True)
class ExecPolicy:
    """The bounds of one request's tool calls."""

    max_steps: int = 8
    total_time_s: float = 120.0
    call_time_s: float = 30.0
    result_bytes: int = 64 * 1024
    total_result_bytes: int = 256 * 1024
    max_calls: int = 16
    concurrency: int = 4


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


@dataclass
class ExecOutcome:
    """The results, in the order of the calls, and the calls held back."""

    results: list[McpResult] = field(default_factory=list)
    #: Calls to a tool that needs approval: not run, answered by approval.
    held: list[McpCall] = field(default_factory=list)


def _failed(call: McpCall, text: str) -> McpResult:
    return McpResult(call.call_id, text, True)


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
    caller: Caller = call_tool,
    warnings: Any = None,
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
            results[index] = _failed(call, NOT_RUN[refusal])

    async def run(index: int, call: McpCall) -> None:
        async with semaphore:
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
        return _failed(call, NOT_RUN["time"])
    try:
        answer = await caller(
            server.url,
            call.tool,
            dict(call.arguments),
            headers=credential_headers(server.auth),
            policy=fetch_policy,
            timeout=limit,
        )
    except FetchRefused as exc:
        # A category and the server's name; nothing the server or the gateway
        # knows about the failure.
        return _failed(call, f"MCP server {call.server!r} call failed: {exc.category}")
    except Exception:  # noqa: BLE001 - one bad call must not end the request
        return _failed(call, f"MCP server {call.server!r} call failed: fetch failed")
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
