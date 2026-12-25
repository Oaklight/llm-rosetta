"""A second ACP agent is config plus a shim tree, not new gateway code.

Issue #1604 S4 asks two things of the ACP lane: that another agent can join
with only a shim and a provider entry, and that the contract such an agent
must meet is written down.  These tests pin the first part offline: a second
fake agent, with a name that is not ``agy``, is registered from a temporary
shim tree and served end to end through ``create_app``.  No gateway module is
imported or patched for it; the shim's ``connection.transport`` and
``connection.acp_argv`` are the whole configuration.

The same fake agent has modes for the pieces of the protocol the lane treats
as optional or required, so the contract's failure behaviour is exercised as
well: a missing ``initialize`` or ``session/new`` is a status code, a missing
``session/prompt`` is a failure, a missing ``session/set_mode`` or
``session/close`` does not stop a text turn, and an agent advertising neither
``session/resume`` nor ``session/load`` replays into a fresh session.
"""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.api import get_shim, load_providers_from_dir, unregister_shim
from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.app.factory import close_lane_transports
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.transport.acp import AcpTransport
from llm_rosetta_gateway.transport.acp.ledger import (
    LedgerEntry,
    SessionKey,
    block_digests,
)

SHIM_NAME = "secondagent--acp"
VENDOR = "secondagent"
MODEL = "second-model"

#: A minimal ACP v1 agent.  It advertises no session modes and no resume/load
#: capability: the smallest surface the lane accepts.  ``SECOND_ACP_MODE``
#: turns one of the required methods into a JSON-RPC ``Method not found`` so
#: the tests can assert what the gateway does when an agent omits it.
SECOND_AGENT = textwrap.dedent(
    """
    import json, os, sys

    MODE = os.environ.get("SECOND_ACP_MODE", "ok")
    LOG = os.environ.get("SECOND_ACP_LOG", "")
    SESSIONS = [0]
    MCP_SERVERS = []

    def note(kind, **fields):
        if not LOG:
            return
        with open(LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": kind, **fields}) + "\\n")

    def send(payload):
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()

    def error(req_id, code=-32601, message="Method not found"):
        send({"jsonrpc": "2.0", "id": req_id,
              "error": {"code": code, "message": message}})

    def update(session_id, body):
        send({"jsonrpc": "2.0", "method": "session/update",
              "params": {"sessionId": session_id, "update": body}})

    note("start", pid=os.getpid(), argv=sys.argv,
         home=os.environ.get("LLM_ROSETTA_ACP_HOME"))

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            note("initialize", params=params)
            if MODE == "no-initialize":
                error(req_id)
                continue
            send({"jsonrpc": "2.0", "id": req_id, "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "second-acp", "version": "0.1"},
                "agentCapabilities": {},
                "authMethods": [],
            }})
        elif method == "session/new":
            note("new", meta=params.get("_meta"),
                 mcp_servers=params.get("mcpServers") or [],
                 cwd=params.get("cwd"))
            if MODE == "no-new":
                error(req_id)
                continue
            if MODE == "signed-out":
                error(req_id, -32603, "Failed to start conversation")
                continue
            SESSIONS[0] += 1
            sid = "second-sess-%d" % SESSIONS[0]
            MCP_SERVERS.clear()
            MCP_SERVERS.extend(params.get("mcpServers") or [])
            send({"jsonrpc": "2.0", "id": req_id, "result": {
                "sessionId": sid,
                "configOptions": [{
                    "id": "model", "name": "Model", "type": "select",
                    "currentValue": "second-model", "options": [],
                    "category": "model",
                }],
            }})
        elif method == "session/set_mode":
            note("mode-attempt", session=params.get("sessionId"),
                 mode=params.get("modeId"))
            error(req_id)
        elif method == "session/prompt":
            sid = params.get("sessionId")
            text = "".join(
                block.get("text", "")
                for block in params.get("prompt") or []
                if block.get("type") == "text"
            )
            note("prompt", session=sid, text=text)
            if MODE == "no-prompt":
                error(req_id)
                continue
            # An update kind the lane does not model must be ignored, not
            # fail the turn or look like text.
            update(sid, {"sessionUpdate": "available_commands_update",
                         "availableCommands": []})
            reply = text.strip().splitlines()[-1] if text.strip() else ""
            update(sid, {"sessionUpdate": "agent_message_chunk",
                         "content": {"type": "text",
                                     "text": "second agent: " + reply}})
            send({"jsonrpc": "2.0", "id": req_id,
                  "result": {"stopReason": "end_turn"}})
        elif method == "session/cancel":
            note("cancel", session=params.get("sessionId"))
        elif method in ("session/resume", "session/load"):
            note(method.split("/")[1], session=params.get("sessionId"))
            error(req_id)
        elif method == "session/close":
            note("close", session=params.get("sessionId"))
            if MODE == "no-close":
                error(req_id)
                continue
            send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif req_id is not None:
            error(req_id)
    """
)


@dataclass
class SecondAgent:
    """The second fake agent and the temporary tree that declares it."""

    script: Path
    log: Path
    shims: Path

    def entries(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [
            json.loads(line)
            for line in self.log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def kinds(self) -> list[str]:
        return [entry["kind"] for entry in self.entries()]


def _write_shim_tree(root: Path, script: Path) -> None:
    """Write the smallest vendor tree that declares an ACP agent."""
    vendor = root / VENDOR
    (vendor / "llm").mkdir(parents=True)
    (vendor / "provider.yaml").write_text(
        "connection:\n  keyless: true\n",
        encoding="utf-8",
    )
    argv = json.dumps([sys.executable, str(script)])
    (vendor / "llm" / "provider.yaml").write_text(
        textwrap.dedent(
            f"""\
            name: {SHIM_NAME}
            model_type: llm
            format: acp
            default_capabilities: [text]
            connection:
              base_url: http://second.local
              transport: acp
              acp_argv: {argv}
            """
        ),
        encoding="utf-8",
    )


@pytest.fixture
def second_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = tmp_path / "second_agent.py"
    script.write_text(SECOND_AGENT, encoding="utf-8")
    log = tmp_path / "second.log"
    monkeypatch.setenv("SECOND_ACP_LOG", str(log))
    monkeypatch.setenv("SECOND_ACP_MODE", "ok")
    shims = tmp_path / "shims"
    _write_shim_tree(shims, script)
    loaded = load_providers_from_dir(shims)
    assert [shim.name for shim in loaded] == [SHIM_NAME]
    try:
        yield SecondAgent(script=script, log=log, shims=shims)
    finally:
        unregister_shim(SHIM_NAME)


def _config(tmp_path: Path) -> GatewayConfig:
    return GatewayConfig(
        {
            "providers": {"second": {"type": SHIM_NAME}},
            "models": {MODEL: {"providers": [{"name": "second"}]}},
            "server": {
                "data_dir": str(tmp_path / "data"),
                "open_on_no_keys": True,
            },
        }
    )


def _turn(*messages: str, cwd: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": MODEL,
        "system": "",
        "prompt": [{"type": "text", "text": m} for m in messages],
    }
    if cwd is not None:
        body["cwd"] = cwd
    return body


async def _post(
    port: int,
    path: str,
    body: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    raw = json.dumps(body).encode()
    extra = "".join(f"{name}: {value}\r\n" for name, value in (headers or {}).items())
    request = (
        f"POST {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
        f"{extra}\r\n"
    ).encode() + raw
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    head, _, payload = data.partition(b"\r\n\r\n")
    status = int(head.decode().split("\r\n")[0].split()[1])
    return status, json.loads(payload or b"{}")


class TestTheShimTreeIsTheWholeRegistration:
    """A valid ``<vendor>/<type>/provider.yaml`` registers the agent."""

    def test_a_shim_tree_loads_with_no_python_code(self, second_agent):
        shim = get_shim(SHIM_NAME)

        assert shim is not None
        assert (shim.model_type, shim.format) == ("llm", "acp")
        assert shim.connection.transport == "acp"
        assert shim.connection.acp_argv == (
            sys.executable,
            str(second_agent.script),
        )
        assert shim.connection.keyless is True

    def test_the_provider_entry_resolves_to_the_declared_agent(
        self, second_agent, tmp_path
    ):
        config = _config(tmp_path)
        info = config.providers["second"]

        assert info.transport == "acp"
        assert info.acp_argv == (sys.executable, str(second_agent.script))
        assert info.acp_harden is False
        assert info.keyless is True


class TestTheSecondAgentServesTurns:
    """A config entry and a shim are enough to answer a chat request."""

    async def test_a_chat_request_reaches_the_second_agent(
        self, second_agent, tmp_path
    ):
        app = await create_app(_config(tmp_path))
        listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        try:
            status, payload = await _post(
                port,
                "/v1/chat/completions",
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        finally:
            listener.close()
            await listener.wait_closed()
            await close_lane_transports(app)

        assert status == 200
        assert payload["choices"][0]["message"]["content"] == "second agent: hi"
        entries = second_agent.entries()
        kinds = second_agent.kinds()
        assert kinds.index("initialize") < kinds.index("new") < kinds.index("prompt")
        # The missing optional mode surface was asked for, refused with
        # Method not found, and the text turn still completed.
        assert "mode-attempt" in kinds
        # The closing request is sent for a one-off session.
        assert "close" in kinds
        # The agent is not agy: no gateway-owned profile is written or added.
        start = next(entry for entry in entries if entry["kind"] == "start")
        assert str(second_agent.script) in start["argv"]
        assert not any("--gemini-dir" in arg for arg in start["argv"])
        assert not (tmp_path / "data" / "lanes" / "second" / "antigravity-cli").exists()

    async def test_a_dead_session_replays_when_resume_and_load_are_missing(
        self, second_agent, tmp_path
    ):
        """Without resume/load, a dead session replays into a fresh one."""
        config = _config(tmp_path)
        provider = config.providers["second"].with_acp_conversation("conv-1")
        transport = AcpTransport(timeout=5)
        body = _turn("[User]\none", "[Assistant]\ntwo", cwd=str(tmp_path))
        transport.ledger.put(
            LedgerEntry(
                key=SessionKey("second", "conv-1"),
                session_id="second-sess-9",
                cwd=str(tmp_path),
                model=MODEL,
                seen=block_digests([{"type": "text", "text": "[User]\none"}]),
                live=False,
            )
        )
        try:
            response = await transport.send(provider, "", body)
        finally:
            await transport.close()

        assert response.status_code == 200
        kinds = second_agent.kinds()
        assert "resume" not in kinds
        assert "load" not in kinds
        assert kinds.count("new") == 1
        prompts = [
            entry["text"]
            for entry in second_agent.entries()
            if entry["kind"] == "prompt"
        ]
        # The whole conversation, not a tail, went into the fresh session.
        assert len(prompts) == 1
        assert "[User]\none" in prompts[0]
        assert "[Assistant]\ntwo" in prompts[0]


class TestWhatTheLaneDoesWhenAPieceIsMissing:
    """Each required method's absence has one observable outcome."""

    async def test_a_missing_initialize_is_a_503_not_a_session(
        self, second_agent, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("SECOND_ACP_MODE", "no-initialize")
        provider = _config(tmp_path).providers["second"]
        transport = AcpTransport(timeout=5)
        try:
            response = await transport.send(provider, "", _turn("[User]\none"))
        finally:
            await transport.close()

        assert response.status_code == 503
        assert b"could not start the ACP agent" in response.raw_content
        kinds = second_agent.kinds()
        assert "initialize" in kinds
        assert "new" not in kinds
        assert "prompt" not in kinds

    async def test_a_missing_session_new_is_a_502(
        self, second_agent, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("SECOND_ACP_MODE", "no-new")
        provider = _config(tmp_path).providers["second"]
        transport = AcpTransport(timeout=5)
        try:
            response = await transport.send(provider, "", _turn("[User]\none"))
        finally:
            await transport.close()

        assert response.status_code == 502
        assert b"Method not found" in response.raw_content
        kinds = second_agent.kinds()
        assert "new" in kinds
        assert "prompt" not in kinds

    async def test_a_signed_out_second_agent_is_a_503(
        self, second_agent, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("SECOND_ACP_MODE", "signed-out")
        provider = _config(tmp_path).providers["second"]
        transport = AcpTransport(timeout=5)
        try:
            response = await transport.send(provider, "", _turn("[User]\none"))
        finally:
            await transport.close()

        assert response.status_code == 503
        text = response.raw_content.decode()
        assert "could not open a session" in text
        assert "provider 'second'" in text
        assert "Sign the agent CLI in on the gateway host" in text
        # The generic hint must not tell a second agent's operator to sign
        # in with Antigravity's CLI.
        assert "for Antigravity" not in text
        assert "run `agy`" not in text
        assert "prompt" not in second_agent.kinds()

    async def test_a_missing_session_prompt_is_a_502(
        self, second_agent, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("SECOND_ACP_MODE", "no-prompt")
        provider = _config(tmp_path).providers["second"]
        transport = AcpTransport(timeout=5)
        try:
            response = await transport.send(provider, "", _turn("[User]\none"))
        finally:
            await transport.close()

        assert response.status_code == 502
        assert b"Method not found" in response.raw_content
        assert "prompt" in second_agent.kinds()

    async def test_a_missing_session_close_does_not_fail_the_turn(
        self, second_agent, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("SECOND_ACP_MODE", "no-close")
        provider = _config(tmp_path).providers["second"]
        transport = AcpTransport(timeout=5)
        try:
            response = await transport.send(provider, "", _turn("[User]\none"))
        finally:
            await transport.close()

        assert response.status_code == 200
        assert response.body is not None
        texts = [
            update.get("text")
            for update in response.body["updates"]
            if update.get("type") == "text"
        ]
        assert texts == ["second agent: one"]
        assert "close" in second_agent.kinds()
