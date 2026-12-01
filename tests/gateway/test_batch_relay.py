"""Same-dialect batch relay (#1509 B3).

The gateway forwards a client's batch call to an upstream that speaks the
client's own dialect — byte for byte, no codec and no job table.  These tests
drive the real app over a socket against a recording fake upstream, so what
they assert is the wire, not a handler's return value: the exact bytes a
multipart upload carried, the exact path and query a list call forwarded, the
exact error envelope a client of each family gets when no provider can serve
it.

Provider resolution is the one real decision here (a batch call carries no
model name), so its three outcomes — one candidate, none, several — each have
a test, as the design note approved on #1509 asks.  ``?provider=`` breaks a
tie and never reaches the upstream query string.  The fake upstream and the
in-process client live in :mod:`tests.gateway.batch_harness`, shared with the
SDK-driven tests.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from llm_rosetta_gateway.proxy import batch_relay
from llm_rosetta_gateway.proxy.batch_relay import resolve_batch_provider

from .batch_harness import (
    JSONL,
    anthropic_provider,
    gateway_config,
    google_provider,
    openai_provider,
    raw_config,
    serve,
)


# ---------------------------------------------------------------------------
# Provider resolution: zero, one, several (the approved design note)
# ---------------------------------------------------------------------------


def _name(outcome: Any) -> Any:
    if isinstance(outcome, batch_relay.ResolvedBatchProvider):
        return outcome.name
    return outcome


class TestProviderResolution:
    def test_no_candidate_is_unsupported(self):
        """A gateway with no native batch provider refuses by name."""
        config = gateway_config(("AN", {"type": "anthropic--messages", "api_key": "k"}))
        assert _name(resolve_batch_provider(config, "openai")) == "unsupported"

    def test_a_bare_base_type_has_no_native_surface(self):
        """``type: chat_completions`` names no shim, so it declares no batch."""
        config = gateway_config(
            (
                "OA",
                {
                    "type": "chat_completions",
                    "base_url": "http://x/v1",
                    "api_key": "k",
                },
            )
        )
        assert _name(resolve_batch_provider(config, "openai")) == "unsupported"

    def test_exactly_one_candidate_is_used_implicitly(self):
        config = gateway_config(
            ("OA", {"type": "openai--chat_completions", "api_key": "k"}),
            ("AN", {"type": "anthropic--messages", "api_key": "k"}),
        )
        assert _name(resolve_batch_provider(config, "openai")) == "OA"
        assert _name(resolve_batch_provider(config, "anthropic")) == "AN"

    def test_two_candidates_are_ambiguous(self):
        config = gateway_config(
            ("OA", {"type": "openai--chat_completions", "api_key": "k"}),
            ("OR", {"type": "openai--open_responses", "api_key": "k"}),
        )
        assert _name(resolve_batch_provider(config, "openai")) == "ambiguous"

    def test_explicit_provider_breaks_the_tie(self):
        config = gateway_config(
            ("OA", {"type": "openai--chat_completions", "api_key": "k"}),
            ("OR", {"type": "openai--open_responses", "api_key": "k"}),
        )
        resolved = resolve_batch_provider(config, "openai", explicit_provider="OR")
        assert _name(resolved) == "OR"

    def test_an_unknown_explicit_provider_is_refused(self):
        config = gateway_config(
            ("OA", {"type": "openai--chat_completions", "api_key": "k"})
        )
        assert (
            _name(resolve_batch_provider(config, "openai", explicit_provider="nope"))
            == "unknown_provider"
        )

    def test_an_explicit_provider_of_the_wrong_surface_is_refused(self):
        config = gateway_config(
            ("OA", {"type": "openai--chat_completions", "api_key": "k"}),
            ("AN", {"type": "anthropic--messages", "api_key": "k"}),
        )
        assert (
            _name(resolve_batch_provider(config, "anthropic", explicit_provider="OA"))
            == "unknown_provider"
        )

    def test_an_emulated_dialect_is_not_a_native_candidate(self, monkeypatch):
        """B3 relays native surfaces only; emulation is B5's job."""
        from llm_rosetta.contracts.shim import BatchDeclaration

        real = batch_relay.resolve_shim

        def _emulated(name: str) -> Any:
            shim = real(name)
            if shim is not None and shim.name == "openai--chat_completions":
                return dataclasses.replace(
                    shim, batch=BatchDeclaration(dialect="emulated")
                )
            return shim

        monkeypatch.setattr(batch_relay, "resolve_shim", _emulated)
        config = gateway_config(
            ("OA", {"type": "openai--chat_completions", "api_key": "k"})
        )
        assert _name(resolve_batch_provider(config, "openai")) == "unsupported"

    def test_a_configured_model_picks_its_provider_and_rename(self):
        config = gateway_config(
            ("G", {"type": "google--google_generate", "api_key": "k"}),
            models={"my-batch": {"provider": "G", "upstream_model": "gemini-2.5-pro"}},
        )
        resolved = resolve_batch_provider(config, "google", model="my-batch")
        assert isinstance(resolved, batch_relay.ResolvedBatchProvider)
        assert resolved.name == "G"
        assert resolved.upstream_model == "gemini-2.5-pro"


# ---------------------------------------------------------------------------
# OpenAI: Files + Batches
# ---------------------------------------------------------------------------


@pytest.fixture()
async def openai_served(batch_upstream):
    fake, url = batch_upstream
    async with serve(raw_config(("OA", openai_provider(url)))) as served:
        yield fake, served


class TestOpenAIFiles:
    @pytest.mark.asyncio
    async def test_a_multipart_upload_is_forwarded_byte_for_byte(self, openai_served):
        fake, served = openai_served
        body = (
            b"--BOUND\r\n"
            b'Content-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
            b"--BOUND\r\n"
            b'Content-Disposition: form-data; name="file"; filename="in.jsonl"\r\n'
            b"Content-Type: application/jsonl\r\n\r\n"
            b'{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions"}\n'
            b"--BOUND--\r\n"
        )
        status, headers, payload = await served.request(
            "POST",
            "/v1/files",
            body=body,
            content_type="multipart/form-data; boundary=BOUND",
        )

        assert status == 200
        assert headers["x-rosetta-conversion"] == "passthrough"
        seen = fake.requests[-1]
        assert seen.method == "POST"
        assert seen.parsed_path == "/v1/files"
        assert seen.body == body
        assert seen.headers["Content-Type"] == "multipart/form-data; boundary=BOUND"
        assert seen.headers["Authorization"] == "Bearer OA-key"
        assert json.loads(payload)["id"] == "file-1"

    @pytest.mark.asyncio
    async def test_file_metadata_and_delete_reach_the_file_id(self, openai_served):
        fake, served = openai_served
        status, _, payload = await served.json_request("GET", "/v1/files/file-1")
        assert (status, payload["id"]) == (200, "file-1")

        status, _, payload = await served.json_request("DELETE", "/v1/files/file-1")
        assert (status, payload["deleted"]) == (200, True)
        assert fake.requests[-1].method == "DELETE"

    @pytest.mark.asyncio
    async def test_file_content_is_streamed_back_unchanged(self, openai_served):
        _, served = openai_served
        status, headers, payload = await served.request(
            "GET", "/v1/files/file-1/content"
        )
        assert status == 200
        assert payload == JSONL
        assert headers["content-type"].startswith("application/jsonl")

    @pytest.mark.asyncio
    async def test_the_list_query_reaches_the_upstream(self, openai_served):
        fake, served = openai_served
        status, _, _ = await served.json_request(
            "GET", "/v1/files?purpose=batch&limit=5&provider=OA"
        )
        assert status == 200
        assert fake.requests[-1].path == "/v1/files?purpose=batch&limit=5"


class TestOpenAIBatches:
    @pytest.mark.asyncio
    async def test_create_forwards_the_exact_body(self, openai_served):
        fake, served = openai_served
        payload = {
            "input_file_id": "file-1",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        }
        status, headers, answer = await served.json_request(
            "POST", "/v1/batches", payload
        )
        assert (status, answer["id"]) == (200, "batch-1")
        assert headers["x-rosetta-conversion"] == "passthrough"
        assert fake.requests[-1].parsed_path == "/v1/batches"
        assert json.loads(fake.requests[-1].body) == payload

    @pytest.mark.asyncio
    async def test_retrieve_cancel_and_list(self, openai_served):
        fake, served = openai_served
        status, _, payload = await served.json_request("GET", "/v1/batches/batch-1")
        assert (status, payload["status"]) == (200, "completed")

        status, _, payload = await served.json_request(
            "POST", "/v1/batches/batch-1/cancel"
        )
        assert (status, payload["status"]) == (200, "cancelling")

        status, _, payload = await served.json_request(
            "GET", "/v1/batches?limit=2&after=batch-0&provider=OA"
        )
        assert status == 200
        assert fake.requests[-1].path == "/v1/batches?limit=2&after=batch-0"

    @pytest.mark.asyncio
    async def test_an_upstream_error_is_relayed_with_its_status(self, openai_served):
        _, served = openai_served
        status, _, payload = await served.json_request("GET", "/v1/batches/unknown")
        assert status == 404
        assert "no fake route" in payload["error"]["message"]


# ---------------------------------------------------------------------------
# Anthropic: Message Batches
# ---------------------------------------------------------------------------


class TestAnthropicBatches:
    @pytest.fixture()
    async def served_anthropic(self, batch_upstream):
        fake, url = batch_upstream
        async with serve(raw_config(("AN", anthropic_provider(url)))) as served:
            yield fake, served

    @pytest.mark.asyncio
    async def test_create_retrieve_cancel_results_list(self, served_anthropic):
        fake, served = served_anthropic
        payload = {
            "requests": [
                {"custom_id": "a", "params": {"model": "claude-x", "max_tokens": 8}}
            ]
        }
        status, _, answer = await served.json_request(
            "POST", "/v1/messages/batches", payload
        )
        assert (status, answer["id"]) == (200, "msgbatch_1")
        assert fake.requests[-1].parsed_path == "/v1/messages/batches"
        assert json.loads(fake.requests[-1].body) == payload

        status, _, answer = await served.json_request(
            "GET", "/v1/messages/batches/msgbatch_1"
        )
        assert answer["processing_status"] == "ended"

        status, _, answer = await served.json_request(
            "POST", "/v1/messages/batches/msgbatch_1/cancel"
        )
        assert answer["processing_status"] == "canceling"

        status, headers, raw = await served.request(
            "GET", "/v1/messages/batches/msgbatch_1/results"
        )
        assert (status, raw) == (200, JSONL)
        assert headers["content-type"].startswith("application/x-jsonl")

        status, _, answer = await served.json_request(
            "GET", "/v1/messages/batches?limit=1&provider=AN"
        )
        assert status == 200
        assert fake.requests[-1].path == "/v1/messages/batches?limit=1"


# ---------------------------------------------------------------------------
# Gemini: batchGenerateContent + job management
# ---------------------------------------------------------------------------


class TestGeminiBatches:
    @pytest.fixture()
    async def served_gemini(self, batch_upstream):
        fake, url = batch_upstream
        async with serve(raw_config(("G", google_provider(url)))) as served:
            yield fake, served

    @pytest.mark.asyncio
    async def test_create_carries_the_model_segment(self, served_gemini):
        fake, served = served_gemini
        payload = {"batch": {"inputConfig": {"requests": {"requests": []}}}}
        status, _, answer = await served.json_request(
            "POST",
            "/v1beta/models/gemini-2.5-flash:batchGenerateContent",
            payload,
        )
        assert (status, answer["name"]) == (200, "batches/op-1")
        seen = fake.requests[-1]
        assert seen.parsed_path == (
            "/v1beta/models/gemini-2.5-flash:batchGenerateContent"
        )
        assert json.loads(seen.body) == payload

    @pytest.mark.asyncio
    async def test_a_configured_rename_reaches_the_create_path(self, batch_upstream):
        fake, url = batch_upstream
        raw = raw_config(
            ("G", google_provider(url)),
            models={"my-batch": {"provider": "G", "upstream_model": "gemini-2.5-pro"}},
        )
        async with serve(raw) as served:
            status, _, _ = await served.json_request(
                "POST", "/v1beta/models/my-batch:batchGenerateContent", {}
            )
        assert status == 200
        assert fake.requests[-1].parsed_path == (
            "/v1beta/models/gemini-2.5-pro:batchGenerateContent"
        )

    @pytest.mark.asyncio
    async def test_get_cancel_and_list(self, served_gemini):
        fake, served = served_gemini
        status, _, answer = await served.json_request("GET", "/v1beta/batches/op-1")
        assert answer["metadata"]["state"] == "JOB_STATE_SUCCEEDED"

        status, _, answer = await served.json_request(
            "POST", "/v1beta/batches/op-1:cancel"
        )
        assert status == 200

        status, _, answer = await served.json_request(
            "GET", "/v1beta/batches?pageSize=1&provider=G"
        )
        assert status == 200
        assert fake.requests[-1].path == "/v1beta/batches?pageSize=1"


# ---------------------------------------------------------------------------
# Refusals: the wire-family envelope, never a bare 404
# ---------------------------------------------------------------------------


class TestRefusals:
    @pytest.mark.asyncio
    async def test_openai_unsupported_is_an_openai_error_body(self, batch_upstream):
        _, url = batch_upstream
        async with serve(raw_config(("AN", anthropic_provider(url)))) as served:
            status, _, payload = await served.json_request(
                "POST", "/v1/batches", {"input_file_id": "f"}
            )
        assert status == 400
        assert payload["error"]["type"] == "invalid_request_error"
        assert "native batch surface" in payload["error"]["message"]

    @pytest.mark.asyncio
    async def test_anthropic_unsupported_is_an_anthropic_error_body(
        self, batch_upstream
    ):
        _, url = batch_upstream
        async with serve(raw_config(("G", google_provider(url)))) as served:
            status, _, raw = await served.request(
                "POST",
                "/v1/messages/batches",
                body=b"{}",
                content_type="application/json",
            )
        assert status == 400
        payload = json.loads(raw)
        assert payload["type"] == "error"
        assert payload["error"]["type"] == "invalid_request_error"

    @pytest.mark.asyncio
    async def test_google_unsupported_is_a_google_error_envelope(self, batch_upstream):
        _, url = batch_upstream
        async with serve(raw_config(("OA", openai_provider(url)))) as served:
            status, _, raw = await served.request(
                "POST",
                "/v1beta/models/gemini-2.5-flash:batchGenerateContent",
                body=b"{}",
                content_type="application/json",
            )
        assert status == 400
        payload = json.loads(raw)
        assert payload["error"]["code"] == 400
        assert payload["error"]["status"] == "INVALID_ARGUMENT"

    @pytest.mark.asyncio
    async def test_ambiguous_names_the_query_parameter(self, batch_upstream):
        _, url = batch_upstream
        raw = raw_config(
            ("OA", openai_provider(url, "OA")),
            ("OR", openai_provider(url, "OR", "openai--open_responses")),
        )
        async with serve(raw) as served:
            status, _, payload = await served.json_request("POST", "/v1/batches", {})
        assert status == 400
        assert "?provider=<name>" in payload["error"]["message"]

    @pytest.mark.asyncio
    async def test_the_query_parameter_picks_between_two(self, batch_upstream):
        fake, url = batch_upstream
        raw = raw_config(
            ("OA", openai_provider(url, "OA")),
            ("OR", openai_provider(url, "OR", "openai--open_responses")),
        )
        async with serve(raw) as served:
            status, _, _ = await served.json_request(
                "POST", "/v1/batches?provider=OR", {"input_file_id": "f"}
            )
        assert status == 200
        assert fake.requests[-1].headers["Authorization"] == "Bearer OR-key"

    @pytest.mark.asyncio
    async def test_an_unknown_provider_is_refused(self, batch_upstream):
        _, url = batch_upstream
        async with serve(raw_config(("OA", openai_provider(url)))) as served:
            status, _, payload = await served.json_request(
                "POST", "/v1/batches?provider=nope", {}
            )
        assert status == 400
        assert "?provider=" in payload["error"]["message"]

    @pytest.mark.asyncio
    async def test_an_oversized_body_is_a_413(self, batch_upstream, monkeypatch):
        _, url = batch_upstream
        monkeypatch.setattr(
            "llm_rosetta_gateway.app.routes_batch.MAX_BATCH_BODY_BYTES", 32
        )
        async with serve(raw_config(("OA", openai_provider(url)))) as served:
            status, _, payload = await served.json_request(
                "POST", "/v1/batches", {"padding": "x" * 64}
            )
        assert status == 413
        assert "batch relay limit" in payload["error"]["message"]
