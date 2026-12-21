"""Tests for soft-error detection (200-but-error responses).

Some upstream providers (e.g. Argo) return HTTP 200 with an error message
embedded in the response body.  The gateway should detect these via
shim-configured patterns and convert them to proper HTTP error responses.
"""

import json

import asyncio

import pytest

from llm_rosetta.contracts.shim import SoftErrorPattern
from llm_rosetta_gateway.proxy import _check_soft_errors, _stream_event_generator
from llm_rosetta.shims import load_providers_from_dir


# ---------------------------------------------------------------------------
# SoftErrorPattern unit tests
# ---------------------------------------------------------------------------

ARGO_PATTERN = SoftErrorPattern(
    pattern="AUTHENTICATION NOTICE FROM ARGO",
    status_code=403,
    message="ARGO authentication error",
)


class TestSoftErrorPattern:
    def test_compiled_property(self):
        assert ARGO_PATTERN.compiled.search("⚠️ AUTHENTICATION NOTICE FROM ARGO ⚠️")

    def test_compiled_case_insensitive(self):
        assert ARGO_PATTERN.compiled.search("authentication notice from argo")

    def test_compiled_no_match(self):
        assert ARGO_PATTERN.compiled.search("normal response text") is None

    def test_frozen(self):
        with pytest.raises((AttributeError, TypeError)):
            ARGO_PATTERN.pattern = "new"  # type: ignore[misc]  # ty: ignore[invalid-assignment]


# ---------------------------------------------------------------------------
# _check_soft_errors unit tests
# ---------------------------------------------------------------------------

ARGO_WARNING_BODY = {
    "content": [
        {
            "type": "text",
            "text": (
                "⚠️ **IMPORTANT AUTHENTICATION NOTICE FROM ARGO** ⚠️\n\n"
                "🚫 **ACCESS DENIED** 🚫\n\n"
                "The username 'testuser' is not authorized."
            ),
        }
    ],
    "model": "claude-opus-4-6",
    "role": "assistant",
    "stop_reason": "end_turn",
    "type": "message",
}

NORMAL_BODY = {
    "content": [{"type": "text", "text": "Hello! How can I help?"}],
    "model": "claude-opus-4-6",
    "role": "assistant",
    "stop_reason": "end_turn",
    "type": "message",
}

PATTERNS = (ARGO_PATTERN,)


class TestCheckSoftErrors:
    def test_match(self):
        result = _check_soft_errors(PATTERNS, ARGO_WARNING_BODY)
        assert result is ARGO_PATTERN

    def test_no_match(self):
        result = _check_soft_errors(PATTERNS, NORMAL_BODY)
        assert result is None

    def test_empty_patterns(self):
        result = _check_soft_errors((), ARGO_WARNING_BODY)
        assert result is None

    def test_string_body(self):
        result = _check_soft_errors(PATTERNS, "AUTHENTICATION NOTICE FROM ARGO: denied")
        assert result is ARGO_PATTERN

    def test_multiple_patterns_first_match_wins(self):
        p1 = SoftErrorPattern(pattern="FIRST", status_code=400, message="first")
        p2 = SoftErrorPattern(pattern="SECOND", status_code=500, message="second")
        body = {"text": "contains FIRST and SECOND"}
        result = _check_soft_errors((p1, p2), body)
        assert result is p1


# ---------------------------------------------------------------------------
# Streaming path tests
# ---------------------------------------------------------------------------

# OpenAI Chat format: Argo warning appears in a content delta chunk
ARGO_STREAM_CHUNK = {
    "choices": [
        {
            "delta": {
                "content": (
                    "⚠️ **IMPORTANT AUTHENTICATION NOTICE FROM ARGO** ⚠️\nACCESS DENIED"
                )
            },
            "index": 0,
        }
    ],
    "model": "gpt-4o",
}

NORMAL_STREAM_CHUNK = {
    "choices": [
        {
            "delta": {"content": "Hello! How can I help?"},
            "index": 0,
        }
    ],
    "model": "gpt-4o",
}

DONE_CHUNK = {
    "choices": [
        {
            "delta": {},
            "index": 0,
            "finish_reason": "stop",
        }
    ],
    "model": "gpt-4o",
}


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks
        self.status_code = 200
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        return False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


class _FakeProcessor:
    def process_chunk(self, chunk):
        if chunk is None:
            return []
        if "error" in chunk:
            return []
        return [{"type": "content", "data": chunk}]


def _format_sse(event):
    return f"data: {json.dumps(event)}\n\n"


async def _collect_stream(
    chunks, soft_error_patterns=(), source_provider="chat_completions"
):
    out = []
    async for piece in _stream_event_generator(
        source_provider=source_provider,
        stream=_FakeStream(chunks),
        processor=_FakeProcessor(),
        model="test-model",
        format_sse=_format_sse,
        soft_error_patterns=soft_error_patterns,
    ):
        out.append(piece)
    return out


class TestStreamSoftError:
    def test_soft_error_in_stream_breaks(self):
        events = asyncio.run(
            _collect_stream(
                [ARGO_STREAM_CHUNK, NORMAL_STREAM_CHUNK],
                soft_error_patterns=PATTERNS,
            )
        )
        texts = "".join(events)
        assert "ARGO authentication error" in texts
        assert "Hello! How can I help?" not in texts

    def test_normal_stream_passes_through(self):
        events = asyncio.run(
            _collect_stream(
                [NORMAL_STREAM_CHUNK, DONE_CHUNK],
                soft_error_patterns=PATTERNS,
            )
        )
        texts = "".join(events)
        assert "Hello! How can I help?" in texts
        assert "ARGO authentication error" not in texts

    def test_no_patterns_passes_through(self):
        events = asyncio.run(
            _collect_stream(
                [ARGO_STREAM_CHUNK],
                soft_error_patterns=(),
            )
        )
        texts = "".join(events)
        assert "ARGO authentication error" not in texts


# ---------------------------------------------------------------------------
# Shim YAML loading test
# ---------------------------------------------------------------------------


class TestShimSoftErrorPatternsLoading:
    def test_soft_error_patterns_load_from_yaml(self, tmp_path):
        from llm_rosetta.shims import get_shim, unregister_shim

        leaf = tmp_path / "acme"
        leaf.mkdir()
        (leaf / "provider.yaml").write_text(
            "name: acme--messages\n"
            "model_type: llm\n"
            "format: messages\n"
            "connection:\n"
            "  base_url: https://example.invalid\n"
            "soft_error_patterns:\n"
            "  - pattern: 'AUTHENTICATION NOTICE FROM ARGO'\n"
            "    status_code: 403\n"
            "    message: ARGO authentication error\n"
        )
        try:
            load_providers_from_dir(tmp_path)
            shim = get_shim("acme--messages")
            assert shim is not None
            assert len(shim.soft_error_patterns) > 0
            p = shim.soft_error_patterns[0]
            assert "AUTHENTICATION NOTICE FROM ARGO" in p.pattern
            assert p.status_code == 403
        finally:
            unregister_shim("acme--messages")


class TestShimErrorClassRulesLoading:
    def test_error_class_rules_load_from_yaml(self, tmp_path):
        from llm_rosetta.shims import get_shim, unregister_shim

        leaf = tmp_path / "acme"
        leaf.mkdir()
        (leaf / "provider.yaml").write_text(
            "name: acme--messages\n"
            "model_type: llm\n"
            "format: messages\n"
            "connection:\n"
            "  base_url: https://example.invalid\n"
            "error_class_rules:\n"
            "  - pattern: 'subscription is required'\n"
            "    class: credential\n"
            "  - pattern: 'model_not_allowed'\n"
            "    class: request\n"
        )
        try:
            load_providers_from_dir(tmp_path)
            shim = get_shim("acme--messages")
            assert shim is not None
            assert [r.error_class for r in shim.error_class_rules] == [
                "credential",
                "request",
            ]
            assert shim.error_class_rules[0].compiled.search(
                "AN ACTIVE SUBSCRIPTION IS REQUIRED"
            )
        finally:
            unregister_shim("acme--messages")

    def test_an_unknown_class_is_refused_at_load(self, tmp_path):
        leaf = tmp_path / "acme"
        leaf.mkdir()
        (leaf / "provider.yaml").write_text(
            "name: acme--messages\n"
            "model_type: llm\n"
            "format: messages\n"
            "connection:\n"
            "  base_url: https://example.invalid\n"
            "error_class_rules:\n"
            "  - pattern: 'x'\n"
            "    class: maybe\n"
        )
        with pytest.raises(ValueError, match="credential"):
            load_providers_from_dir(tmp_path)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("9", "9"),
        ("Tue, 08 Sep 2026 18:00:00 GMT", "Tue, 08 Sep 2026 18:00:00 GMT"),
        ("private diagnostic", None),
        ("1\r\nX-Injected: true", None),
    ],
)
def test_structured_error_renders_only_safe_fields(header, expected):
    from llm_rosetta.contracts.shim import InferenceError
    from llm_rosetta.contracts.routing import ResolvedRoute
    from llm_rosetta_gateway.proxy.errors import inference_error_response

    route = ResolvedRoute(
        "google_generate",
        "chat_completions",
        "local",
        inference_error=lambda body: (
            InferenceError(429, "rate limited") if body.get("refused") else None
        ),
    )
    assert inference_error_response(route, {"choices": []}) is None
    response = inference_error_response(
        route, {"refused": "private diagnostic"}, header
    )
    assert response is not None and response.status_code == 429
    assert response.headers.get("Retry-After") == expected
    error = json.loads(response.body)["error"]
    assert error == {
        "code": 429,
        "message": "rate limited",
        "status": "RESOURCE_EXHAUSTED",
    }
