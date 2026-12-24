"""Tests for shim transform integration in the gateway proxy pipeline."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta_gateway.proxy import (
    ProviderMetadataStore,
    handle_non_streaming,
)
from llm_rosetta import ProviderType
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway.transport._base import UpstreamResponse
from llm_rosetta.contracts.shim import ProviderShim, SoftErrorPattern
from llm_rosetta.shims.provider_shim import register_shim
from llm_rosetta.testing import restore_registry, snapshot_registry
from llm_rosetta.contracts.transform import rename_field, strip_fields
from llm_rosetta_gateway.routing import SelectionContext


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_registry():
    """Restore the shim registry after each test."""
    snapshot = snapshot_registry()
    yield
    restore_registry(snapshot)


@pytest.fixture()
def volcengine_shim():
    """Register a volcengine-like shim with post_ir_transforms that strip fields."""
    shim = ProviderShim(
        name="volcengine--chat_completions",
        format="chat_completions",
        post_ir_transforms=(strip_fields("logprobs", "top_logprobs"),),
    )
    register_shim(shim)
    return shim


@pytest.fixture()
def shim_with_transforms():
    """Register a shim with both pre_ir_transforms and post_ir_transforms."""
    shim = ProviderShim(
        name="custom_provider",
        format="chat_completions",
        pre_ir_transforms=(rename_field("custom_id", "id"),),
        post_ir_transforms=(strip_fields("logprobs"),),
    )
    register_shim(shim)
    return shim


# ---------------------------------------------------------------------------
# Pipeline transform resolution (replaces _resolve_target_transforms tests)
# ---------------------------------------------------------------------------


def _sel_ctx(source_format: str = "chat_completions") -> SelectionContext:
    """A selection context for a handler call that bypasses routing.

    The handlers read the client identity and the converted request off the
    context; a test that calls one directly has neither, and the stages
    decline on both.
    """
    return SelectionContext("test-model", source_format)


class TestPipelineTransformResolution:
    def test_none_shim(self):
        p = ConversionPipeline("chat_completions", "chat_completions", None)
        assert p._target_pre_ir_transforms == ()
        assert p._target_post_ir_transforms == ()

    def test_unknown_shim(self):
        p = ConversionPipeline(
            "chat_completions", "chat_completions", "nonexistent-provider"
        )
        assert p._target_pre_ir_transforms == ()
        assert p._target_post_ir_transforms == ()

    def test_volcengine_shim(self, volcengine_shim):
        p = ConversionPipeline(
            "chat_completions", "chat_completions", "volcengine--chat_completions"
        )
        assert p._target_post_ir_transforms == volcengine_shim.post_ir_transforms
        assert p._target_pre_ir_transforms == ()

    def test_shim_with_both_transforms(self, shim_with_transforms):
        p = ConversionPipeline(
            "chat_completions", "chat_completions", "custom_provider"
        )
        assert p._target_pre_ir_transforms == shim_with_transforms.pre_ir_transforms
        assert p._target_post_ir_transforms == shim_with_transforms.post_ir_transforms


# ---------------------------------------------------------------------------
# Mock transport helpers
# ---------------------------------------------------------------------------


def _make_mock_transport(
    response_json: dict[str, Any],
    *,
    status_code: int = 200,
    captured_body: dict[str, Any] | None = None,
) -> MagicMock:
    """Create a mock transport that returns an UpstreamResponse."""

    async def mock_send(provider_info, url, body, *, extra_headers=None):
        if captured_body is not None:
            captured_body.update(body)
        return UpstreamResponse(
            status_code=status_code,
            body=response_json if status_code < 400 else None,
            raw_content=json.dumps(response_json).encode(),
        )

    transport = MagicMock()
    transport.send = AsyncMock(side_effect=mock_send)
    return transport


def _make_provider_info() -> MagicMock:
    """Create a mock ProviderInfo."""
    info = MagicMock()
    info.upstream_url.return_value = "https://api.example.com/v1/chat/completions"
    info.auth_headers.return_value = {"Authorization": "Bearer test"}
    info.proxy_url = None
    return info


def _make_route(
    model: str = "test-model",
    shim_name: str | None = None,
    source: ProviderType = "chat_completions",
    target: ProviderType = "chat_completions",
    soft_error_patterns: tuple = (),
) -> ResolvedRoute:
    """Create a ResolvedRoute for tests."""
    return ResolvedRoute(
        source_provider=source,
        target_provider=target,
        provider_name="test-provider",
        shim_name=shim_name,
        upstream_model=model,
        soft_error_patterns=soft_error_patterns,
    )


# ---------------------------------------------------------------------------
# handle_non_streaming — transform integration
# ---------------------------------------------------------------------------


class TestNonStreamingTransforms:
    def test_post_ir_transforms_strip_fields(self, volcengine_shim):
        """post_ir_transforms should strip fields from the target request body."""
        captured_body: dict[str, Any] = {}
        transport = _make_mock_transport(
            {
                "id": "resp-1",
                "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            },
            captured_body=captured_body,
        )

        async def run():
            await handle_non_streaming(
                _make_route(shim_name="volcengine--chat_completions"),
                _make_provider_info(),
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "logprobs": True,
                    "top_logprobs": 5,
                },
                selection=_sel_ctx(),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )

        asyncio.run(run())

        # logprobs and top_logprobs should have been stripped
        assert "logprobs" not in captured_body
        assert "top_logprobs" not in captured_body
        assert "model" in captured_body

    def test_no_shim_no_transforms(self):
        """Without a shim, no transforms should be applied."""
        captured_body: dict[str, Any] = {}
        transport = _make_mock_transport(
            {
                "id": "resp-1",
                "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            },
            captured_body=captured_body,
        )

        async def run():
            await handle_non_streaming(
                _make_route(model="gpt-4"),
                _make_provider_info(),
                {
                    "model": "gpt-4",
                    "messages": [{"role": "user", "content": "hello"}],
                    "logprobs": True,
                    "top_logprobs": 5,
                },
                selection=_sel_ctx(),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )

        asyncio.run(run())

        # Fields should NOT be stripped when no shim is configured
        assert "logprobs" in captured_body
        assert "top_logprobs" in captured_body

    def test_pre_ir_transforms_on_response(self, shim_with_transforms):
        """pre_ir_transforms should be applied to the upstream response."""
        transport = _make_mock_transport(
            {
                "custom_id": "resp-1",
                "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            },
        )

        async def run():
            response, profile = await handle_non_streaming(
                _make_route(model="regular-model", shim_name="custom_provider"),
                _make_provider_info(),
                {
                    "model": "regular-model",
                    "messages": [{"role": "user", "content": "hello"}],
                },
                selection=_sel_ctx(),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )
            return response, profile

        response, profile = asyncio.run(run())
        # The handler should complete without error
        assert response.status_code == 200
        # Profile should contain timing data
        assert "request_conversion_ms" in profile
        assert "upstream_ms" in profile


# ---------------------------------------------------------------------------
# handle_non_streaming — tool-name collision attribution (#907)
# ---------------------------------------------------------------------------


def _conflicting_tools() -> list[dict[str, Any]]:
    """Two chat-format tools sharing a name with different definitions."""
    return [
        {"type": "function", "function": {"name": "exec", "description": "one"}},
        {"type": "function", "function": {"name": "exec", "description": "two"}},
    ]


class TestToolCollisionHint:
    def _run(self, body: dict[str, Any], status_code: int):
        transport = _make_mock_transport(
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Tool names must be unique.",
                }
            },
            status_code=status_code,
        )

        async def run():
            response, _ = await handle_non_streaming(
                _make_route(),
                _make_provider_info(),
                body,
                selection=_sel_ctx(),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )
            return response

        return asyncio.run(run())

    def test_400_with_collisions_appends_hint(self):
        response = self._run(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _conflicting_tools(),
            },
            400,
        )
        assert response.status_code == 400
        message = json.loads(response.body)["error"]["message"]
        assert "[llm-rosetta]" in message
        assert "'exec'" in message

    def test_400_without_collisions_body_untouched(self):
        response = self._run(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "exec", "description": "one"},
                    }
                ],
            },
            400,
        )
        assert response.status_code == 400
        message = json.loads(response.body)["error"]["message"]
        assert message == "Tool names must be unique."

    def test_5xx_with_collisions_no_hint(self):
        response = self._run(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _conflicting_tools(),
            },
            500,
        )
        assert response.status_code == 500
        message = json.loads(response.body)["error"]["message"]
        assert "[llm-rosetta]" not in message

    @pytest.mark.parametrize("status_code", [401, 403, 404, 429])
    def test_non_request_body_4xx_no_hint(self, status_code):
        """Auth / not-found / rate-limit statuses carry no tool-name hint.

        The collision is incidental there, and a tool-name sentence would
        misdirect the client away from the actual cause.
        """
        from llm_rosetta_gateway.transport.provider_info import (
            ProviderInfo,
            openai_auth,
        )

        info = ProviderInfo(
            name="chat_completions",
            api_key="test",
            base_url="https://api.example.com/v1",
            auth_header_fn=openai_auth,
            url_template="{base_url}/chat/completions",
        )
        transport = _make_mock_transport(
            {"error": {"message": "nope"}}, status_code=status_code
        )

        async def run():
            response, _ = await handle_non_streaming(
                _make_route(),
                info,
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _conflicting_tools(),
                },
                selection=_sel_ctx(),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )
            return response

        response = asyncio.run(run())
        assert response.status_code == status_code
        assert "[llm-rosetta]" not in json.loads(response.body)["error"]["message"]


class TestToolSchemaAttribution:
    """An upstream schema rejection names the client's own tool (#1427).

    The client sends one body shape; the upstream rejects another.  What the
    client gets back must point at a declaration it can find in the request it
    wrote, while keeping the upstream's own words.
    """

    def _run(
        self,
        body: dict[str, Any],
        *,
        source: ProviderType,
        message: str,
        status_code: int = 400,
    ):
        transport = _make_mock_transport(
            {"error": {"type": "invalid_request_error", "message": message}},
            status_code=status_code,
        )

        async def run():
            response, _ = await handle_non_streaming(
                _make_route(source=source, target="chat_completions"),
                _make_provider_info(),
                body,
                selection=_sel_ctx(source),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )
            return response

        return asyncio.run(run())

    @staticmethod
    def _genai_body(names: list[str]) -> dict[str, Any]:
        return {
            "model": "test-model",
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": name,
                            "description": "d",
                            "parameters": {"type": "OBJECT", "properties": {}},
                        }
                        for name in names
                    ]
                }
            ],
        }

    def test_an_upstream_index_maps_to_the_clients_declaration(self):
        names = [f"tool{i}" for i in range(16)] + ["send_message"]
        response = self._run(
            self._genai_body(names),
            source="google_generate",
            message=(
                "Invalid 'tools[16].function.name': string does not match "
                "pattern '^[a-zA-Z0-9_-]+$'"
            ),
        )
        assert response.status_code == 400
        message = json.loads(response.body)["error"]["message"]
        # The upstream's own words are kept, verbatim, above the attribution.
        assert message.startswith("Invalid 'tools[16].function.name'")
        assert "the client's tool 'send_message'" in message
        assert "declaration #17" in message
        # The parenthetical must name the *client's* declaration: the
        # rejected-position clause repeats the same path either way.
        assert "(tools[0].functionDeclarations[16])" in message
        assert (
            "the rejected position in the request is "
            "tools[0].functionDeclarations[16].name" in message
        )

    def test_a_sanitized_name_reports_the_clients_spelling(self):
        """The wire carries the rewritten name; the hint carries the client's."""
        response = self._run(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "mcp/srv read", "parameters": {}},
                    }
                ],
            },
            source="chat_completions",
            message=(
                "Invalid 'tools[0].function.name': string does not match "
                "pattern '^[a-zA-Z0-9_-]+$'"
            ),
        )
        message = json.loads(response.body)["error"]["message"]
        assert "the client's tool 'mcp/srv read'" in message
        assert "declaration #1" in message

    def test_a_named_function_maps_to_the_clients_declaration(self):
        """OpenAI's validator names the function instead of indexing the list."""
        response = self._run(
            self._genai_body(["send_message"]),
            source="google_generate",
            message=(
                "Invalid schema for function 'send_message': "
                '"1" is not of type "integer"'
            ),
        )
        message = json.loads(response.body)["error"]["message"]
        assert "declaration #1" in message
        assert "tools[0].functionDeclarations[0].parameters" in message

    @pytest.mark.parametrize("status_code", [429, 500])
    def test_a_non_body_rejection_carries_no_schema_hint(self, status_code):
        """Only a request-body rejection can be about the tool list."""
        response = self._run(
            self._genai_body(["send_message"]),
            source="google_generate",
            message="Invalid schema for function 'send_message': bad",
            status_code=status_code,
        )
        assert response.status_code == status_code
        message = json.loads(response.body if response.body else b"{}")["error"][
            "message"
        ]
        assert "[llm-rosetta]" not in message

    def test_a_passthrough_route_gets_no_schema_hint(self):
        """Same format on both sides: the client already holds the path it wrote.

        ``pipeline.tool_name_map`` is a map even when nothing was converted, so
        the call site has to tell an empty one from a rename.
        """
        response = self._run(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "exec", "parameters": {}},
                    }
                ],
            },
            source="chat_completions",
            message="Invalid 'tools[0].function.name': bad",
        )
        assert response.status_code == 400
        message = json.loads(response.body)["error"]["message"]
        assert "[llm-rosetta]" not in message


class TestToolSchemaAttributionOnSoftError:
    """The soft-error path forwards the name map too (``_soft_error_response``).

    A shim pattern turns a 200 whose body carries an error into the status the
    client sees; the message is annotated on the same path as a real 4xx.
    """

    def test_a_soft_error_body_carries_the_schema_hint(self):
        pattern = SoftErrorPattern(
            pattern="is not of type",
            status_code=400,
            message="upstream reported a schema rejection in a 200 body",
        )
        transport = _make_mock_transport(
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": (
                        "Invalid 'tools[1].function.parameters.properties.count': "
                        "'1' is not of type 'integer'"
                    ),
                }
            },
            status_code=200,
        )

        async def run():
            response, _ = await handle_non_streaming(
                _make_route(
                    source="messages",
                    target="chat_completions",
                    soft_error_patterns=(pattern,),
                ),
                _make_provider_info(),
                {
                    "model": "test-model",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [
                        {"name": "one", "input_schema": {"type": "object"}},
                        {
                            "name": "send",
                            "input_schema": {
                                "type": "object",
                                "properties": {"count": {"type": "integer"}},
                            },
                        },
                    ],
                },
                selection=_sel_ctx("messages"),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )
            return response

        response = asyncio.run(run())
        assert response.status_code == 400
        message = json.loads(response.body)["error"]["message"]
        assert "the client's tool 'send'" in message
        assert "tools[1].input_schema.properties.count" in message


class _ErrorStream:
    """Minimal error ``UpstreamStream`` for the pre-stream 4xx path."""

    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self._text = text

    @property
    def is_error(self) -> bool:
        return self.status_code >= 400

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def read_error(self) -> str:
        return self._text

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def close(self) -> None:
        pass


def _make_stream_error_transport(status_code: int, text: str) -> MagicMock:
    transport = MagicMock()
    transport.send_streaming = AsyncMock(return_value=_ErrorStream(status_code, text))
    return transport


def _stream_body() -> dict[str, Any]:
    return {
        "model": "test-model",
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": _conflicting_tools(),
    }


class TestToolCollisionHintStreaming:
    """The pre-stream 4xx path returns a plain response, hint included (#907)."""

    def test_stream_400_with_collisions_appends_hint(self):
        from llm_rosetta_gateway.proxy import handle_streaming

        transport = _make_stream_error_transport(
            400, '{"error": {"message": "Tool names must be unique."}}'
        )

        async def run():
            response, _ = await handle_streaming(
                _make_route(),
                _make_provider_info(),
                _stream_body(),
                selection=_sel_ctx(),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
            )
            return response

        response = asyncio.run(run())
        assert response.status_code == 400
        message = json.loads(response.body)["error"]["message"]
        assert "[llm-rosetta]" in message
        assert "'exec'" in message


class TestToolCollisionDump:
    """The collision map is persisted through the upstream-error path (#907).

    The proxy passes the request-log id into ``dump_error``, so the dump insert
    needs the ``request_log`` parent row to already exist — it is written when
    the request finishes, after the error path.  That ordering is a
    pre-existing defect; this test pins the wiring by providing the parent row
    the way a corrected lifecycle would.
    """

    def test_collisions_recorded_in_error_dump(self, tmp_path):
        from llm_rosetta_gateway.observability.persistence import PersistenceManager

        async def run():
            pm = await PersistenceManager.create(str(tmp_path))
            entry_id = "entry-907"
            await pm._conn.execute(
                "INSERT INTO request_log "
                "(id, timestamp, model, source_provider, target_provider, "
                "is_stream, status_code, duration_ms) "
                "VALUES (?, ?, ?, ?, ?, 0, 400, 1.0)",
                (
                    entry_id,
                    "2026-01-01T00:00:00+00:00",
                    "test-model",
                    "chat_completions",
                    "chat_completions",
                ),
            )
            await pm._conn.commit()

            transport = _make_mock_transport(
                {"error": {"message": "Tool names must be unique."}},
                status_code=400,
            )
            await handle_non_streaming(
                _make_route(),
                _make_provider_info(),
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _conflicting_tools(),
                },
                selection=_sel_ctx(),
                transport=transport,
                metadata_store=ProviderMetadataStore(),
                persistence=pm,
                entry_id=entry_id,
            )
            entries, _ = await pm.query_error_dumps()
            await pm.close()
            return entries

        entries = asyncio.run(run())
        assert len(entries) == 1
        assert entries[0]["request_log_id"] == "entry-907"
        assert entries[0]["tool_name_collisions"] == '{"exec": 2}'


class TestStreamUsageModelName:
    """Streamed usage is grouped under the model the client asked for.

    app.py rewrites ``body["model"]`` to the upstream id before the streaming
    handler runs, so reading the model back out of the body names the usage
    after the upstream.  The same request's log row carries the client-facing
    name, and the two then disagree — one model, two rows in every per-model
    token view.
    """

    class _Stream:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    def test_usage_lands_under_the_reported_model(self):
        from llm_rosetta_gateway.proxy import _stream_event_generator
        from llm_rosetta_gateway.observability.metrics import MetricsCollector

        metrics = MetricsCollector()
        processor = MagicMock()
        processor.process_chunk.return_value = []
        processor.get_accumulated_usage.return_value = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
        log = MagicMock()
        log.update_profile = AsyncMock()
        log.finalize_stream = AsyncMock()

        async def run():
            generator = _stream_event_generator(
                source_provider="chat_completions",
                stream=self._Stream(),
                processor=processor,
                model="upstream-id",
                reported_model="client-alias",
                format_sse=lambda event: "",
                entry_id="entry-1",
                request_log=log,
                metrics=metrics,
            )
            async for _ in generator:
                pass

        asyncio.run(run())

        assert metrics.total_tokens == 15
        assert "client-alias" in metrics.by_model_tokens
        assert "upstream-id" not in metrics.by_model_tokens

    def test_reported_model_defaults_to_the_body_model(self):
        """A caller with no client name still reports the model it has, and
        the total is filled in from the parts when the upstream omits one."""
        from llm_rosetta_gateway.proxy import _stream_event_generator
        from llm_rosetta_gateway.observability.metrics import MetricsCollector

        metrics = MetricsCollector()
        processor = MagicMock()
        processor.process_chunk.return_value = []
        processor.get_accumulated_usage.return_value = {
            "prompt_tokens": 4,
            "completion_tokens": 3,
        }
        log = MagicMock()
        log.update_profile = AsyncMock()
        log.finalize_stream = AsyncMock()

        async def run():
            generator = _stream_event_generator(
                source_provider="chat_completions",
                stream=self._Stream(),
                processor=processor,
                model="only-name",
                format_sse=lambda event: "",
                entry_id="entry-1",
                request_log=log,
                metrics=metrics,
            )
            async for _ in generator:
                pass

        asyncio.run(run())

        assert metrics.by_model_tokens["only-name"]["total_tokens"] == 7
