"""The opt-in bridge that runs tool search for an upstream that cannot.

Decision record: #394 (2026-12-01).  With the gateway's ``tool_search.bridge``
switch off (the default) nothing here runs and a request is byte-identical to
today: a client's tool-search declaration keeps the drop/report path, and no
synthetic tool is declared.  With the switch on and a client that *declared*
tool search while the upstream's shim does not say ``tools.search_mode:
native``, the gateway declares one function tool in the client construct's
place, runs the model's search call itself over the request's corpus, and
answers in the client's own dialect.

The search is a tool call in the same loop that runs MCP calls: it is a pseudo
server (:data:`BRIDGE_SERVER`), so approval, budgets, usage and the request log
see one kind of step.  The tools a search returns are enabled in the next
upstream request of the same loop; the client declaration's own tools are
withheld until then.

What the client sees is the measured native shape, attached through
``provider_passthrough_items``: Responses gets ``tool_search_call`` +
``tool_search_output``, Anthropic gets ``server_tool_use`` +
``tool_search_tool_result`` with ``tool_reference`` entries.  The gateway never
re-implements a converter: the items are the ones the core helpers own.

The bridge does not run in a request that also expands an MCP server.  The two
loops would fight over the same history and the client would see one synthetic
tool where it declared two protocols; such a request keeps today's behaviour
and carries a warning.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from llm_rosetta.api import (
    ToolDefinition,
    ToolSearchDeclaration,
    get_shim,
    ToolSearchIndex,
    deferred_tool_names,
    find_tool_search_declaration,
    messages_tool_search_blocks,
    query_from_arguments,
    responses_tool_search_items,
    synthetic_tool_search_name,
    synthetic_tool_search_tool,
)
from llm_rosetta.contracts.shim import ProviderShim

from .mcp_loop import BRIDGE_SERVER, McpCall, McpResult, adapter_for

#: How much of a tool description the model sees in a search result.
_DESCRIPTION_LIMIT = 300
#: The result text is capped so one search cannot spend the request's budget.
_RESULT_LIMIT = 16_000


@dataclass(frozen=True)
class ToolSearchEvent:
    """One search the model asked for, and what it returned."""

    query: str
    tool_names: tuple[str, ...]


@dataclass
class ToolSearchBridge:
    """The state of one request's bridge: corpus, index, and what it returned."""

    source: str
    declaration: ToolSearchDeclaration
    top_k: int
    min_relative_score: float
    native_tools: list[dict[str, Any]]
    deferred: frozenset[str]
    synthetic_name: str = ""
    events: list[ToolSearchEvent] = field(default_factory=list)
    _index: ToolSearchIndex | None = None
    _corpus: list[ToolDefinition] = field(default_factory=list)

    @classmethod
    def for_request(
        cls,
        *,
        source: str,
        target: str,
        body: Mapping[str, Any],
        shim: ProviderShim | None,
        enabled: bool,
        top_k: int,
        min_relative_score: float,
    ) -> ToolSearchBridge | None:
        """Build the state when the switch is on and this request bridges.

        Args:
            source: The client's format.
            target: The upstream's format.
            body: The client's request body.
            shim: The resolved target shim, when the route names one.
            enabled: The gateway's ``tool_search.bridge`` switch.
            top_k: The search's hit limit.
            min_relative_score: The relative score floor.

        Returns:
            The bridge state, or ``None`` when the request keeps today's path.
        """
        if not enabled:
            return None
        declaration = find_tool_search_declaration(source, body)
        if declaration is None:
            return None
        if shim is not None and shim.tools.search_mode == "native":
            return None
        raw_tools = body.get("tools")
        native = [dict(tool) for tool in raw_tools or [] if isinstance(tool, dict)]
        return cls(
            source=source,
            declaration=declaration,
            top_k=top_k,
            min_relative_score=min_relative_score,
            native_tools=native,
            deferred=deferred_tool_names(source, body),
        )

    # -- request leg ---------------------------------------------------------

    def apply(self, ir_request: dict[str, Any]) -> None:
        """Withhold deferred tools, add the synthetic tool and the loaded hits.

        Called after the client body is read into IR and before it is written
        upstream, on every step of the loop.  The corpus and index are built
        once; the hit set grows as the model searches.
        """
        tools = list(ir_request.get("tools") or [])
        if self._index is None:
            self._corpus = [
                cast(ToolDefinition, tool)
                for tool in tools
                if not self._is_declaration(tool)
            ]
            self._index = ToolSearchIndex(
                self._corpus,
                top_k=self.top_k,
                min_relative_score=self.min_relative_score,
            )
            self.synthetic_name = synthetic_tool_search_name(self._corpus)
        hits = self.hit_names()
        withheld = self.deferred - hits
        loaded = [tool for tool in self._corpus if tool.get("name") in hits]
        upstream = [
            tool
            for tool in self._corpus
            if tool.get("name") not in withheld and tool.get("name") not in hits
        ]
        upstream.append(synthetic_tool_search_tool(self.synthetic_name))
        upstream.extend(loaded)
        ir_request["tools"] = upstream
        choice = ir_request.get("tool_choice")
        if isinstance(choice, dict):
            names = {self.declaration.name, "tool_search"}
            if choice.get("tool_name") in names or any(
                ref.get("name") in names for ref in choice.get("allowed_tools") or ()
            ):
                ir_request.pop("tool_choice", None)

    def _is_declaration(self, tool: Mapping[str, Any]) -> bool:
        if self.source == "messages":
            return tool.get("name") == self.declaration.name
        native = tool.get("_passthrough")
        if isinstance(native, Mapping) and native.get("type") == "tool_search":
            return True
        metadata = tool.get("metadata")
        return isinstance(metadata, Mapping) and metadata.get("provider_type") == (
            "tool_search"
        )

    # -- execution -----------------------------------------------------------

    def run(self, call: McpCall) -> McpResult:
        """Answer one synthetic search call."""
        query = query_from_arguments(call.arguments)
        hits = self._index.search(query) if self._index is not None else []
        names: list[str] = []
        for hit in hits:
            name = hit.tool.get("name")
            if isinstance(name, str) and name and name not in names:
                names.append(name)
        self.events.append(ToolSearchEvent(query=query, tool_names=tuple(names)))
        return McpResult(call.call_id, self._result_text(names), False)

    def _result_text(self, names: Iterable[str]) -> str:
        by_name = {tool.get("name"): tool for tool in self._corpus}
        rows: list[dict[str, Any]] = []
        for name in names:
            tool = by_name.get(name, {})
            rows.append(
                {
                    "name": name,
                    "description": str(tool.get("description") or "")[
                        :_DESCRIPTION_LIMIT
                    ],
                    "server": tool.get("tool_group") or None,
                }
            )
        payload: dict[str, Any] = {"tools": rows}
        if not rows:
            payload["note"] = (
                "No tool matched. Try a different description of what the "
                "tool should do."
            )
        text = json.dumps(payload, ensure_ascii=False)
        if len(text) > _RESULT_LIMIT:
            text = text[:_RESULT_LIMIT] + "\n[truncated]"
        return text

    def hit_names(self) -> set[str]:
        return {name for event in self.events for name in event.tool_names}

    # -- client-shape adapter pieces ----------------------------------------

    def pending_calls(self, body: Mapping[str, Any]) -> list[McpCall]:
        """The synthetic calls in a client-shaped step body."""
        calls: list[McpCall] = []
        for item in self._synthetic_calls(body):
            raw = item.get("arguments", item.get("input"))
            arguments: Any = raw
            if isinstance(raw, str):
                try:
                    arguments = json.loads(raw)
                except ValueError:
                    arguments = {}
            if not isinstance(arguments, Mapping):
                arguments = {}
            calls.append(
                McpCall(
                    str(item.get("call_id") or item.get("id") or ""),
                    BRIDGE_SERVER,
                    self.synthetic_name,
                    dict(arguments),
                )
            )
        return calls

    def complete(
        self,
        body: Mapping[str, Any],
        results: Mapping[str, McpResult],
        base_items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Append each synthetic call's function result after its call."""
        if not results:
            return base_items
        out: list[dict[str, Any]] = []
        for item in self._all_items(body):
            out.append(item)
            call_id = str(item.get("call_id") or item.get("id") or "")
            result = results.get(call_id)
            if result is None or not self._is_synthetic(item):
                continue
            if self.source == "messages":
                out.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": [{"type": "text", "text": result.text}],
                    }
                )
            else:
                out.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": result.text,
                    }
                )
        return out

    def has_client_calls(self, body: Mapping[str, Any], base: bool) -> bool:
        """Whether the step calls a tool the client declared (not our search)."""
        if not base:
            return False
        for item in self._all_items(body):
            if self._is_synthetic(item):
                continue
            if item.get("type") in ("function_call", "tool_use"):
                return True
        return False

    def next_body(
        self,
        original: Mapping[str, Any],
        earlier: list[dict[str, Any]],
        listings: Mapping[str, list[dict[str, Any]]],
        base: Callable[..., dict[str, Any]],
    ) -> dict[str, Any]:
        """The next step's client body.  Messages needs role grouping."""
        if self.source != "messages":
            return base(original, earlier, listings)
        body = dict(original)
        messages = list(body.get("messages") or [])
        assistant = [
            block
            for block in earlier
            if block.get("type") in ("text", "tool_use", "server_tool_use")
        ]
        results = [block for block in earlier if block.get("type") == "tool_result"]
        if assistant:
            messages.append({"role": "assistant", "content": assistant})
        if results:
            messages.append({"role": "user", "content": results})
        body["messages"] = messages
        if isinstance(body.get("tool_choice"), dict):
            if body["tool_choice"].get("type") in ("any", "tool"):
                body["tool_choice"] = {"type": "auto"}
        return body

    def finish(self, merged: dict[str, Any]) -> dict[str, Any]:
        """Replace the synthetic call/result pairs with the native items."""
        if not self.events:
            return merged
        native = self._native_items()
        key = "content" if self.source == "messages" else "output"
        items = merged.get(key)
        if not isinstance(items, list):
            return merged
        synthetic_ids = {
            str(item.get("call_id") or item.get("id") or "")
            for item in items
            if isinstance(item, Mapping) and self._is_synthetic(item)
        }
        out: list[dict[str, Any]] = []
        placed = False
        for item in items:
            if not isinstance(item, Mapping):
                out.append(item)
                continue
            if self._is_synthetic(item):
                if not placed:
                    out.extend(native)
                    placed = True
                continue
            if item.get("type") in ("function_call_output", "tool_result"):
                answered = str(item.get("call_id") or item.get("tool_use_id") or "")
                if answered in synthetic_ids:
                    continue
            out.append(item)
        merged[key] = out
        return merged

    def _native_items(self) -> list[dict[str, Any]]:
        if self.source == "messages":
            blocks: list[dict[str, Any]] = []
            for event in self.events:
                blocks.extend(
                    messages_tool_search_blocks(
                        query=event.query,
                        search_tool_name=self.declaration.name,
                        wire_type=self.declaration.wire_type,
                        tool_names=event.tool_names,
                        top_k=self.top_k,
                    )
                )
            return blocks
        items: list[dict[str, Any]] = []
        for event in self.events:
            items.extend(
                responses_tool_search_items(
                    query=event.query,
                    native_tools=self.native_tools,
                    hit_names=event.tool_names,
                )
            )
        return items

    # -- item helpers --------------------------------------------------------

    def _all_items(self, body: Mapping[str, Any]) -> list[dict[str, Any]]:
        key = "content" if self.source == "messages" else "output"
        return [item for item in body.get(key) or () if isinstance(item, dict)]

    def _synthetic_calls(self, body: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [
            item
            for item in self._all_items(body)
            if self._is_synthetic(item)
            and item.get("type") in ("function_call", "tool_use")
        ]

    def _is_synthetic(self, item: Mapping[str, Any]) -> bool:
        return bool(self.synthetic_name) and item.get("name") == self.synthetic_name


def bridge_for(
    route: Any, body: Mapping[str, Any], config: Any
) -> ToolSearchBridge | None:
    """Build the bridge for this request, or ``None`` when it keeps today's path.

    The switch is read here and nowhere else.  A request that also declares an
    MCP server keeps today's behaviour: the two loops would write the same
    history, and the first release does not mix them.

    Args:
        route: The resolved route.
        body: The client's request body.
        config: The live gateway config, or ``None`` for a bare handler call.

    Returns:
        The bridge, or ``None``.
    """
    if config is None or not getattr(config, "tool_search_bridge", False):
        return None
    adapter = adapter_for(route.source_provider)
    if adapter is not None and adapter.declares_mcp(body):
        return None
    if body.get("stream") is True and route.source_provider == "messages":
        # A streaming Messages client is replayed through its converter, and
        # that converter drops a server-tool kind it does not know.  Until
        # ``tool_search`` is a catalogue kind, such a request keeps today's
        # path rather than losing the answer's search blocks.
        return None
    shim = get_shim(route.shim_name) if route.shim_name else None
    return ToolSearchBridge.for_request(
        source=route.source_provider,
        target=route.target_provider,
        body=body,
        shim=shim,
        enabled=True,
        top_k=getattr(config, "tool_search_top_k", 10),
        min_relative_score=getattr(config, "tool_search_min_relative_score", 0.3),
    )


def adapter_with_bridge(base: Any, bridge: ToolSearchBridge) -> type:
    """Fold the bridge's calls into a client-format adapter class.

    ``run_loop`` takes an adapter class and calls it as a stateless reader of
    the client-shaped step bodies.  The bridge is request state, so the class
    closes over the one instance for this request.

    Args:
        base: The client format's adapter (``ResponsesAdapter`` or
            ``MessagesAdapter``).
        bridge: The request's bridge.

    Returns:
        A subclass of *base* whose pending/complete/merge/next_body see the
        synthetic calls too.
    """

    class _BridgeAdapter(base):  # type: ignore[misc, valid-type]
        @classmethod
        def pending(cls, body: Mapping[str, Any]) -> list[McpCall]:
            return [*base.pending(body), *bridge.pending_calls(body)]

        @classmethod
        def complete(
            cls,
            body: Mapping[str, Any],
            results: Mapping[str, McpResult],
        ) -> list[dict[str, Any]]:
            return bridge.complete(body, results, base.complete(body, results))

        @classmethod
        def has_client_calls(cls, body: Mapping[str, Any]) -> bool:
            return bridge.has_client_calls(body, base.has_client_calls(body))

        @classmethod
        def next_body(
            cls,
            original: Mapping[str, Any],
            earlier: list[dict[str, Any]],
            listings: Mapping[str, list[dict[str, Any]]],
        ) -> dict[str, Any]:
            return bridge.next_body(original, earlier, listings, base.next_body)

        @classmethod
        def merge(cls, earlier, last, usage, **kwargs):  # type: ignore[override]
            merged = base.merge(earlier, last, usage, **kwargs)
            return bridge.finish(merged)

    return _BridgeAdapter


__all__ = [
    "ToolSearchBridge",
    "ToolSearchEvent",
    "adapter_with_bridge",
    "bridge_for",
]
