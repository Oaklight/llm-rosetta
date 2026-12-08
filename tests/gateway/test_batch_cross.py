"""Cross-dialect batch through the gateway (#1509 B4).

The fake upstream answers in the *upstream's* dialect; the client speaks its
own.  What is asserted is the client's view: the ids it was given, the
status words it speaks, and result lines keyed by its own references.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import pytest

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig

from .batch_harness import (
    Served,
    anthropic_provider,
    google_provider,
    openai_provider,
    raw_config,
    start_batch_upstream,
)

OPENAI_LINES = (
    b'{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", '
    b'"body": {"model": "claude-b", "messages": [{"role": "user", '
    b'"content": "one"}]}}\n'
    b'{"custom_id": "b", "method": "POST", "url": "/v1/chat/completions", '
    b'"body": {"model": "claude-b", "messages": [{"role": "user", '
    b'"content": "two"}]}}\n'
)

ANTHROPIC_RESULTS = (
    json.dumps(
        {
            "custom_id": "a",
            "result": {
                "type": "succeeded",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-up",
                    "content": [{"type": "text", "text": "one"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 3, "output_tokens": 1},
                },
            },
        }
    )
    + "\n"
    + json.dumps(
        {
            "custom_id": "b",
            "result": {
                "type": "errored",
                "error": {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "two"},
                },
            },
        }
    )
    + "\n"
).encode()

OPENAI_OUTPUT = (
    json.dumps(
        {
            "id": "batch_req_a",
            "custom_id": "a",
            "response": {
                "status_code": 200,
                "request_id": "req_a",
                "body": {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1796000000,
                    "model": "gpt-x",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            },
            "error": None,
        }
    )
    + "\n"
).encode()

OPENAI_ERROR = (
    json.dumps(
        {
            "id": "batch_req_b",
            "custom_id": "b",
            "response": None,
            "error": {"code": "invalid_request_error", "message": "two"},
        }
    )
    + "\n"
).encode()


def _override(fake, net, method: str, path: str) -> bool:
    """The upstream's answers, in the shapes the cross proxy reads."""
    if method == "GET" and path == "/v1/messages/batches/msgbatch_1":
        net.json(
            200,
            {
                "id": "msgbatch_1",
                "type": "message_batch",
                "processing_status": "ended",
                "request_counts": {
                    "processing": 0,
                    "succeeded": 1,
                    "errored": 1,
                    "canceled": 0,
                    "expired": 0,
                },
                "results_url": "/v1/messages/batches/msgbatch_1/results",
            },
        )
    elif method == "GET" and path == "/v1/messages/batches/msgbatch_1/results":
        net.raw(200, ANTHROPIC_RESULTS, "application/x-jsonl")
    elif method == "GET" and path == "/v1/batches/batch-1":
        net.json(
            200,
            {
                "id": "batch-1",
                "object": "batch",
                "status": "completed",
                "output_file_id": "file-out",
                "request_counts": {"total": 1, "completed": 1, "failed": 0},
            },
        )
    elif method == "GET" and path == "/v1/files/file-out/content":
        net.raw(200, OPENAI_OUTPUT, "application/jsonl")
    elif method == "GET" and path == "/v1/files/file-err/content":
        net.raw(200, OPENAI_ERROR, "application/jsonl")
    elif (
        method == "POST"
        and path.startswith("/v1beta/models/")
        and path.endswith(":batchGenerateContent")
    ):
        # The live create answers a long-running Operation: the job resource
        # (state, createTime, batchStats) is under ``metadata``.
        net.json(
            200,
            {
                "name": "batches/op-1",
                "metadata": {
                    "@type": (
                        "type.googleapis.com/"
                        "google.ai.generativelanguage.v1main.GenerateContentBatch"
                    ),
                    "name": "batches/op-1",
                    "state": "BATCH_STATE_PENDING",
                    "createTime": "2026-12-06T23:18:41Z",
                },
            },
        )
    elif method == "GET" and path == "/v1beta/batches/op-1":
        # And the finished one carries its results under ``response``, with
        # the inlined-responses message nesting the array one level down.
        inner = [
            {
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "ok"}],
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1,
                        "candidatesTokenCount": 1,
                        "totalTokenCount": 2,
                    },
                }
            },
            {"error": {"code": 400, "message": "bad"}},
        ]
        net.json(
            200,
            {
                "name": "batches/op-1",
                "metadata": {
                    "@type": (
                        "type.googleapis.com/"
                        "google.ai.generativelanguage.v1main.GenerateContentBatch"
                    ),
                    "name": "batches/op-1",
                    "state": "BATCH_STATE_SUCCEEDED",
                    "createTime": "2026-12-06T23:18:41Z",
                    "output": {"inlinedResponses": {"inlinedResponses": inner}},
                },
                "done": True,
                "response": {
                    "@type": (
                        "type.googleapis.com/"
                        "google.ai.generativelanguage.v1main"
                        ".GenerateContentBatchOutput"
                    ),
                    "inlinedResponses": {"inlinedResponses": inner},
                },
            },
        )
    else:
        return False
    return True


@pytest.fixture()
def upstream() -> Iterator[tuple[object, str]]:
    with start_batch_upstream(override=_override) as pair:
        yield pair


@asynccontextmanager
async def serve(config: dict) -> AsyncIterator[Served]:
    app = await create_app(GatewayConfig(config))
    import asyncio

    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        yield Served(listener.sockets[0].getsockname()[1])
    finally:
        listener.close()
        await listener.wait_closed()


def config_for(providers, models, tmp_path) -> dict:
    config = raw_config(*providers, models=models)
    config["server"]["data_dir"] = str(tmp_path)
    return config


async def upload(served: Served, lines: bytes) -> tuple[int, dict]:
    from llm_rosetta_gateway.batch.multipart import encode_multipart

    body, content_type = encode_multipart(
        {"purpose": "batch"},
        file_field="file",
        filename="input.jsonl",
        file_bytes=lines,
        boundary="BOUNDARY",
    )
    status, _, raw = await served.request(
        "POST", "/v1/files", body=body, content_type=content_type
    )
    return status, json.loads(raw or b"null")


class TestOpenAIClientToAnthropicUpstream:
    @pytest.fixture()
    def config(self, upstream, tmp_path):
        _fake, url = upstream
        return config_for(
            (("AN", anthropic_provider(url)),),
            {"claude-b": {"provider": "AN", "upstream_model": "claude-up"}},
            tmp_path,
        )

    async def test_the_client_sees_its_own_dialect_throughout(self, config, upstream):
        fake, _url = upstream
        async with serve(config) as served:
            status, stored = await upload(served, OPENAI_LINES)
            assert status == 200
            assert stored["id"].startswith("bclf_")
            assert stored["purpose"] == "batch"
            # The upload never reached the upstream: it is the gateway's file.
            assert not [r for r in fake.requests if r.parsed_path == "/v1/files"]

            status, _, created = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": stored["id"],
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )
            assert status == 200
            client_id = created["id"]
            assert client_id.startswith("bcl_")
            assert created["object"] == "batch"
            # The upstream already answered in_progress, so the client sees
            # its own word for "running".
            assert created["status"] == "in_progress"

            creates = [
                r for r in fake.requests if r.parsed_path == "/v1/messages/batches"
            ]
            assert len(creates) == 1
            sent = json.loads(creates[0].body)
            assert [r["custom_id"] for r in sent["requests"]] == ["a", "b"]
            assert sent["requests"][0]["params"]["model"] == "claude-up"

            status, _, again = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": stored["id"],
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )
            assert status == 200
            assert again["id"] == client_id
            assert (
                len(
                    [
                        r
                        for r in fake.requests
                        if r.parsed_path == "/v1/messages/batches"
                    ]
                )
                == 1
            ), "a duplicate create must not submit twice"

            status, _, polled = await served.json_request(
                "GET", f"/v1/batches/{client_id}"
            )
            assert status == 200
            assert polled["status"] == "completed"
            assert polled["request_counts"] == {
                "total": 2,
                "completed": 1,
                "failed": 1,
            }

            status, _, output = await served.request(
                "GET", f"/v1/files/{polled['output_file_id']}/content"
            )
            assert status == 200
            output_lines = [json.loads(line) for line in output.splitlines()]
            assert [line["custom_id"] for line in output_lines] == ["a"]
            message = output_lines[0]["response"]["body"]["choices"][0]["message"]
            assert message["role"] == "assistant"
            assert message["content"] == "one"

            status, _, errors = await served.request(
                "GET", f"/v1/files/{polled['error_file_id']}/content"
            )
            assert status == 200
            error_lines = [json.loads(line) for line in errors.splitlines()]
            assert [line["custom_id"] for line in error_lines] == ["b"]
            assert error_lines[0]["error"]["code"] == "invalid_request_error"


class TestAnthropicClientToOpenAIUpstream:
    @pytest.fixture()
    def config(self, upstream, tmp_path):
        _fake, url = upstream
        return config_for(
            (("OA", openai_provider(url)),),
            {"gpt-x": {"provider": "OA"}},
            tmp_path,
        )

    async def test_the_client_sees_anthropic_status_and_results(self, config, upstream):
        fake, _url = upstream
        payload = {
            "requests": [
                {
                    "custom_id": "a",
                    "params": {
                        "model": "gpt-x",
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "one"}],
                    },
                }
            ]
        }
        async with serve(config) as served:
            status, _, created = await served.json_request(
                "POST", "/v1/messages/batches", payload
            )
            assert status == 200
            client_id = created["id"]
            assert created["type"] == "message_batch"
            assert created["processing_status"] == "in_progress"
            assert created["results_url"].endswith(f"/{client_id}/results")

            uploads = [r for r in fake.requests if r.parsed_path == "/v1/files"]
            assert len(uploads) == 1
            assert b'"custom_id": "a"' in uploads[0].body
            creates = [r for r in fake.requests if r.parsed_path == "/v1/batches"]
            assert len(creates) == 1
            sent = json.loads(creates[0].body)
            assert sent["input_file_id"] == "file-1"
            assert sent["endpoint"] == "/v1/chat/completions"

            status, _, polled = await served.json_request(
                "GET", f"/v1/messages/batches/{client_id}"
            )
            assert status == 200
            assert polled["processing_status"] == "ended"
            # The upstream's OpenAI counts, in Anthropic's counter words.
            assert polled["request_counts"] == {"succeeded": 1, "errored": 0}

            status, _, results = await served.request(
                "GET", f"/v1/messages/batches/{client_id}/results"
            )
            assert status == 200
            lines = [json.loads(line) for line in results.splitlines()]
            assert lines[0]["custom_id"] == "a"
            assert lines[0]["result"]["type"] == "succeeded"


class TestOpenAIClientToGeminiUpstream:
    @pytest.fixture()
    def config(self, upstream, tmp_path):
        _fake, url = upstream
        return config_for(
            (("G", google_provider(url)),),
            {"gemini-x": {"provider": "G"}},
            tmp_path,
        )

    async def test_a_positional_upstream_keeps_the_clients_own_keys(
        self, config, upstream
    ):
        """The upstream answers "0"/"1"; the client's keys are "a"/"b"."""
        fake, _url = upstream
        lines = OPENAI_LINES.replace(b"claude-b", b"gemini-x")
        async with serve(config) as served:
            status, stored = await upload(served, lines)
            assert status == 200

            status, _, created = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": stored["id"],
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )
            assert status == 200
            client_id = created["id"]

            creates = [
                r
                for r in fake.requests
                if r.parsed_path.endswith(":batchGenerateContent")
            ]
            assert len(creates) == 1
            assert creates[0].parsed_path == (
                "/v1beta/models/gemini-x:batchGenerateContent"
            )

            status, _, polled = await served.json_request(
                "GET", f"/v1/batches/{client_id}"
            )
            assert status == 200
            assert polled["status"] == "completed"

            status, _, output = await served.request(
                "GET", f"/v1/files/{polled['output_file_id']}/content"
            )
            assert [json.loads(line)["custom_id"] for line in output.splitlines()] == [
                "a"
            ]
            status, _, errors = await served.request(
                "GET", f"/v1/files/{polled['error_file_id']}/content"
            )
            assert [json.loads(line)["custom_id"] for line in errors.splitlines()] == [
                "b"
            ]


class TestGeminiClientToAnthropicUpstream:
    @pytest.fixture()
    def config(self, upstream, tmp_path):
        _fake, url = upstream
        return config_for(
            (("AN", anthropic_provider(url)),),
            {"gemini-pro-x": {"provider": "AN"}},
            tmp_path,
        )

    async def test_the_client_sees_gemini_words_and_ordered_results(
        self, config, upstream
    ):
        fake, _url = upstream
        payload = {
            "batch": {
                "input_config": {
                    "requests": {
                        "requests": [
                            {"contents": [{"role": "user", "parts": [{"text": "one"}]}]}
                        ]
                    }
                }
            }
        }
        async with serve(config) as served:
            status, _, created = await served.json_request(
                "POST",
                "/v1beta/models/gemini-pro-x:batchGenerateContent",
                payload,
            )
            assert status == 200
            assert created["name"].startswith("batches/bcl_")
            assert created["state"] == "JOB_STATE_RUNNING"
            client_id = created["name"].split("/", 1)[1]

            creates = [
                r for r in fake.requests if r.parsed_path == "/v1/messages/batches"
            ]
            assert len(creates) == 1
            sent = json.loads(creates[0].body)
            # A Gemini item has no key of its own: its position is the key.
            assert sent["requests"][0]["custom_id"] == "0"

            status, _, polled = await served.json_request(
                "GET", f"/v1beta/batches/{client_id}"
            )
            assert status == 200
            assert polled["state"] == "JOB_STATE_SUCCEEDED"
            assert "inlinedResponses" in polled["dest"]


class TestAMalformedCreateIsTheClientsError:
    """A bad client body must be refused, never answered as a gateway fault."""

    @pytest.fixture()
    def config(self, upstream, tmp_path):
        _fake, url = upstream
        return config_for(
            (("AN", anthropic_provider(url)),),
            {"claude-b": {"provider": "AN", "upstream_model": "claude-up"}},
            tmp_path,
        )

    async def test_an_unknown_gateway_file_id_is_a_404(self, config):
        async with serve(config) as served:
            status, _, body = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": "bclf_unknown",
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )

        assert status == 404
        assert body["error"]["message"] == "no such file: bclf_unknown"
        assert body["error"]["type"] == "invalid_request_error"

    async def test_a_non_utf8_upload_is_a_400(self, config):
        async with serve(config) as served:
            status, stored = await upload(
                served, OPENAI_LINES + b"\xff\xfe not utf-8\n"
            )
            assert status == 200

            status, _, body = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": stored["id"],
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )

        assert status == 400
        assert "not valid UTF-8" in body["error"]["message"]

    async def test_a_malformed_gemini_container_is_a_400(self, config):
        async with serve(config) as served:
            status, _, body = await served.json_request(
                "POST",
                "/v1beta/models/gemini-x:batchGenerateContent",
                {"batch": {}},
            )

        assert status == 400
        assert "No configured provider" in body["error"]["message"]


class TestRestart:
    @pytest.fixture()
    def config(self, upstream, tmp_path):
        _fake, url = upstream
        return config_for(
            (("AN", anthropic_provider(url)),),
            {"claude-b": {"provider": "AN", "upstream_model": "claude-up"}},
            tmp_path,
        )

    async def test_a_new_app_reads_the_mapping_back_and_does_not_resubmit(
        self, config, upstream
    ):
        """The mapping outlives the process that wrote it."""
        fake, _url = upstream
        async with serve(config) as served:
            status, stored = await upload(served, OPENAI_LINES)
            assert status == 200
            status, _, created = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": stored["id"],
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )
            assert status == 200
            client_id = created["id"]
        creates = [r for r in fake.requests if r.parsed_path == "/v1/messages/batches"]
        assert len(creates) == 1

        async with serve(config) as served:
            status, _, polled = await served.json_request(
                "GET", f"/v1/batches/{client_id}"
            )
            assert status == 200, "a new app must find the row it did not write"
            assert polled["id"] == client_id
            assert polled["status"] == "completed"

            status, _, output = await served.request(
                "GET", f"/v1/files/{polled['output_file_id']}/content"
            )
            assert status == 200
            assert [json.loads(line)["custom_id"] for line in output.splitlines()] == [
                "a"
            ]

        assert (
            len([r for r in fake.requests if r.parsed_path == "/v1/messages/batches"])
            == 1
        ), "a poll after a restart must not resubmit the batch"

    async def test_a_submission_cut_off_by_a_crash_is_finished_not_resent(
        self, config, upstream, tmp_path
    ):
        """A row stuck in ``submitting`` is finished at the next startup."""
        import sqlite3

        fake, _url = upstream
        async with serve(config) as served:
            status, stored = await upload(served, OPENAI_LINES)
            assert status == 200
            status, _, created = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": stored["id"],
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )
            assert status == 200
            client_id = created["id"]

        # The crash happened between the mapping write and the recorded
        # submission: the row has no upstream id and is still "submitting".
        with sqlite3.connect(tmp_path / "gateway.db") as conn:
            conn.execute(
                "UPDATE batch_client_jobs SET state = 'submitting', "
                "upstream_id = NULL WHERE client_batch_id = ?",
                (client_id,),
            )
        creates_before = len(
            [r for r in fake.requests if r.parsed_path == "/v1/messages/batches"]
        )

        async with serve(config) as served:
            status, _, polled = await served.json_request(
                "GET", f"/v1/batches/{client_id}"
            )
            assert status == 200
            # Finished, in the client's own word, with no upstream job read.
            assert polled["status"] == "failed"

            status, _, again = await served.json_request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": stored["id"],
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
            )
            assert status == 200
            assert again["id"] == client_id, "an unknown outcome keeps the key"
            # No upstream job was read, so there is nothing to hand back.
            assert "output_file_id" not in polled

        assert (
            len([r for r in fake.requests if r.parsed_path == "/v1/messages/batches"])
            == creates_before
        ), "the cut-off submission must not be sent again"


def test_a_native_batch_on_a_process_lane_is_unsupported() -> None:
    """A lane has no vendor batch endpoint to dial.

    The shim still declares its native batch surface, so the format check
    alone would return a cross target; the transport guard is what refuses
    it.  Removing that guard would send the create to a placeholder host over
    the wrong transport.
    """
    from llm_rosetta_gateway.proxy.batch_cross import resolve_cross_target

    config = GatewayConfig(
        raw_config(
            ("AN", anthropic_provider("http://up")),
            models={"claude-b": {"provider": "AN", "upstream_model": "claude-up"}},
        )
    )
    on_http = resolve_cross_target(
        config, client_format="chat_completions", models=["claude-b"]
    )
    assert not isinstance(on_http, str), on_http

    info = config.providers["AN"]
    info.transport = "pigeon"
    info.transport_owner = "acme"

    assert (
        resolve_cross_target(
            config, client_format="chat_completions", models=["claude-b"]
        )
        == "unsupported"
    )
