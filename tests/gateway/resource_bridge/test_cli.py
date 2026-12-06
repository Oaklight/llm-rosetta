"""The CLI composition root, exercised end to end against a throwaway Mansio."""

from __future__ import annotations

import time

import pytest

from llm_rosetta_gateway.resource_bridge.cli import main

pytest.importorskip("mansio", reason="mansio is not installed")
pytest.importorskip("mansio_client", reason="mansio-client is not installed")


def _terminal(requester):
    return [
        message
        for message in requester.dm_read("hub-1", limit=50, directed=True)
        if isinstance(message.metadata, dict)
        and message.metadata.get("kind") == "resource.result"
        and message.metadata.get("status") in ("succeeded", "failed", "cancelled")
    ]


def test_cli_once_publishes_the_default_handler_failure(
    mansio_server, clients, tmp_path
) -> None:
    url, token_store = mansio_server
    _hub, requester = clients
    token = token_store.create_token(user_id=None, label="cli bridge")["token"]
    requester.resource_request(
        "resources",
        job_id="job-cli",
        resource="tool",
        hub="hub-1",
        params={},
    )
    args = [
        "--url",
        url,
        "--user-id",
        "hub-1",
        "--token",
        token,
        "--channel",
        "resources",
        "--start-from",
        "oldest",
        "--state-dir",
        str(tmp_path / "state"),
        "--data-dir",
        str(tmp_path / "data"),
        "--once",
        "--log-level",
        "WARNING",
    ]

    # The first cycle submits the job; the lane fails it with the built-in
    # "no handler installed" error.  A later cycle starts, recovers the
    # terminal, and publishes it.  A few cycles make the lane/claim timing
    # independent.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        assert main(args) == 0
        messages = _terminal(requester)
        if messages:
            break
        time.sleep(0.05)

    messages = _terminal(requester)
    assert messages, "the CLI never published a terminal result"
    metadata = messages[-1].metadata
    assert metadata["status"] == "failed"
    assert "no resource handler" in metadata["error"]
