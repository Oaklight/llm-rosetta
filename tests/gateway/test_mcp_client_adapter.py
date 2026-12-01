"""The MCP loop is the same for every client format (#1862).

What depends on the shape of the client's body is behind ``ClientAdapter``.
A toy format with a different body shape (``blocks`` instead of ``output``,
``tokens`` instead of ``usage``, no approval concept) runs through the same
``run_loop`` the Responses client uses.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, ClassVar

import pytest

from llm_rosetta.api import ConversionPipeline  # noqa: F401  (loads the core surface)
from llm_rosetta_gateway.proxy.mcp_loop import (
    McpCall,
    McpRequestState,
    McpServer,
    ResponsesAdapter,
    adapter_for,
    declares_mcp,
    has_mcp_adapter,
    run_loop,
)
from llm_rosetta_gateway.transport.mcp_fetch import CalledTool


class _Toy:
    """A client format whose body is ``{"blocks": [...], "tokens": {...}}``."""

    approvals: ClassVar[bool] = False
    streams: ClassVar[bool] = False

    @staticmethod
    def declares_mcp(body: Any) -> bool:
        return bool(body.get("servers"))

    @classmethod
    def pending(cls, body: Any) -> list[McpCall]:
        done = {b["call"] for b in body["blocks"] if b["type"] == "result"}
        return [
            McpCall(b["id"], b["server"], b["tool"], b["args"])
            for b in body["blocks"]
            if b["type"] == "call" and b["id"] not in done
        ]

    @classmethod
    def has_client_calls(cls, body: Any) -> bool:
        return any(b["type"] == "function" for b in body["blocks"])

    @classmethod
    def complete(cls, body: Any, results: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for block in body["blocks"]:
            out.append(block)
            if block["type"] == "call" and block["id"] in results:
                out.append(
                    {
                        "type": "result",
                        "call": block["id"],
                        "text": results[block["id"]].text,
                    }
                )
        return out

    @staticmethod
    def next_body(original: Any, earlier: Any, listings: Any) -> dict[str, Any]:
        return {**original, "history": [*original.get("history", []), *earlier]}

    @staticmethod
    def merge(
        earlier: Any,
        last: Any,
        usage: Any,
        *,
        status: Any = None,
        reason: Any = None,
        original: Any = None,
    ) -> dict[str, Any]:
        merged = {**last, "blocks": [*earlier, *last["blocks"]], "tokens": dict(usage)}
        if status:
            merged["status"] = status
            merged["reason"] = reason
        return merged

    @staticmethod
    def usage_of(body: Any) -> Any:
        return body.get("tokens")

    @staticmethod
    def without_items(body: Any) -> dict[str, Any]:
        return {**body, "blocks": []}

    @staticmethod
    def empty_body() -> dict[str, Any]:
        return {"blocks": []}

    @classmethod
    def ask(cls, output: Any, held: Any) -> list[dict[str, Any]]:
        raise AssertionError("a format without approvals never asks")


class _Reply:
    def __init__(self, body: dict[str, Any], status: int = 200) -> None:
        self.status_code = status
        self.body = json.dumps(body).encode()


def _answer(tool: str, args: Any, **kw: Any) -> CalledTool:
    return CalledTool(
        content=[{"type": "text", "text": f"ok {tool}"}],
        structured=None,
        is_error=False,
    )


async def _caller(url: str, name: str, arguments: Any, **kw: Any) -> CalledTool:
    return _answer(name, arguments)


def _state() -> McpRequestState:
    return McpRequestState(
        servers={
            "wiki": McpServer("https://m.example/mcp", {}, frozenset({"ask"})),
        },
        gated={"wiki": set()},
    )


def _run(steps: list[dict[str, Any]], **options: Any):
    sent: list[dict[str, Any]] = []
    later = iter(steps[1:])

    async def step(next_body: dict[str, Any]):
        sent.append(next_body)
        return _Reply(next(later)), {}

    result = asyncio.run(
        run_loop(
            (_Reply(steps[0]), {}),
            {"servers": ["wiki"]},
            _state(),
            step,
            caller=_caller,
            adapter=_Toy,
            **options,
        )
    )
    return result, sent


CALL = {"type": "call", "id": "c1", "server": "wiki", "tool": "ask", "args": {}}


class TestAnotherClientFormat:
    def test_the_loop_runs_a_call_and_writes_the_result_in_the_clients_shape(
        self,
    ) -> None:
        (response, _), sent = _run(
            [
                {"blocks": [CALL], "tokens": {"n": 1}},
                {"blocks": [{"type": "text", "text": "done"}], "tokens": {"n": 2}},
            ]
        )
        body = json.loads(bytes(response.body))
        assert [b["type"] for b in body["blocks"]] == ["call", "result", "text"]
        assert body["blocks"][1]["text"] == "ok ask"
        assert body["tokens"] == {"n": 3}
        assert sent[0]["history"][1]["type"] == "result"

    def test_a_step_without_calls_is_returned_as_it_is(self) -> None:
        (response, _), sent = _run(
            [{"blocks": [{"type": "text", "text": "hi"}], "tokens": {"n": 1}}]
        )
        assert sent == []
        assert json.loads(bytes(response.body))["blocks"][0]["text"] == "hi"

    def test_a_failed_step_after_a_run_call_still_returns_what_ran(self) -> None:
        sent: list[Any] = []

        async def step(next_body: dict[str, Any]):
            sent.append(next_body)
            raise RuntimeError("upstream is gone")

        (response, _) = asyncio.run(
            run_loop(
                (_Reply({"blocks": [CALL], "tokens": {"n": 1}}), {}),
                {"servers": ["wiki"]},
                _state(),
                step,
                caller=_caller,
                adapter=_Toy,
            )
        )
        body = json.loads(bytes(response.body))
        assert body["status"] == "incomplete"
        assert [b["type"] for b in body["blocks"]] == ["call", "result"]


class TestTheRegistry:
    def test_the_responses_client_has_its_adapter(self) -> None:
        assert adapter_for("open_responses") is ResponsesAdapter
        assert has_mcp_adapter("open_responses")

    @pytest.mark.parametrize("fmt", ["chat_completions", "acp"])
    def test_a_format_without_an_adapter_is_not_served(self, fmt: str) -> None:
        assert adapter_for(fmt) is None
        assert not declares_mcp(fmt, {"tools": [{"type": "mcp"}]})

    @pytest.mark.parametrize(
        "fmt",
        ["messages", "google_interactions", "google_generate"],
    )
    def test_every_format_with_a_writer_has_its_adapter(self, fmt: str) -> None:
        assert adapter_for(fmt) is not None

    def test_responses_declares_through_its_adapter(self) -> None:
        assert declares_mcp("open_responses", {"tools": [{"type": "mcp"}]})
        assert not declares_mcp("open_responses", {"tools": []})
