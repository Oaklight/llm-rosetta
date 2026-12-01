"""The branches a documented fixture never exercises: a converter that
raises, an upstream failure status, and the shapes each codec treats as
malformed rather than half-building an item (#1509 B2).
"""

from __future__ import annotations

import json

import pytest

from llm_rosetta.batch import BatchReadError, batch_to_ir, batch_results_to_ir


class _RaisingConverter:
    """A converter stand-in whose read legs always raise."""

    def request_from_provider(self, body):
        raise RuntimeError("boom")

    def response_from_provider(self, body):
        raise RuntimeError("boom")


def _patched(monkeypatch: pytest.MonkeyPatch, format: str) -> None:
    import llm_rosetta.batch as batch_module

    monkeypatch.setattr(
        batch_module, "get_converter_for_provider", lambda _f: _RaisingConverter()
    )


class TestOpenaiFile:
    def test_a_converter_that_raises_is_an_invalid_request_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "chat_completions")
        line = json.dumps(
            {
                "custom_id": "r1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {},
            }
        )
        (result,) = list(batch_to_ir("chat_completions", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_request"
        assert "boom" in result.error["message"]

    def test_a_converter_that_raises_on_a_result_is_invalid_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "chat_completions")
        line = json.dumps(
            {
                "id": "x",
                "custom_id": "r1",
                "response": {"status_code": 200, "request_id": "y", "body": {}},
                "error": None,
            }
        )
        (result,) = list(batch_results_to_ir("chat_completions", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_response"

    @pytest.mark.parametrize(
        "status_code,retryable", [(400, False), (500, True), (503, True)]
    )
    def test_an_upstream_failure_status_is_an_error_result(
        self, status_code: int, retryable: bool
    ) -> None:
        line = json.dumps(
            {
                "id": "x",
                "custom_id": "r1",
                "response": {"status_code": status_code, "request_id": "y", "body": {}},
                "error": None,
            }
        )
        (result,) = list(batch_results_to_ir("chat_completions", [line]))
        assert not isinstance(result, BatchReadError)
        assert result["error"] is not None
        assert result["error"]["retryable"] is retryable

    def test_a_malformed_result_line_is_a_read_error(self) -> None:
        (result,) = list(batch_results_to_ir("chat_completions", ["not json {{"]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"
        assert result.error["retryable"] is False

    def test_a_result_line_missing_custom_id_is_a_read_error(self) -> None:
        line = json.dumps({"id": "x", "response": None, "error": None})
        (result,) = list(batch_results_to_ir("chat_completions", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_custom_id"


class TestAnthropicInline:
    def test_a_converter_that_raises_on_a_request_is_invalid_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "messages")
        container = {
            "requests": [{"custom_id": "c1", "params": {"model": "m", "messages": []}}]
        }
        (result,) = list(batch_to_ir("messages", container))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_request"

    def test_a_non_mapping_entry_is_malformed(self) -> None:
        (result,) = list(batch_to_ir("messages", {"requests": ["not-a-dict"]}))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"

    def test_a_result_missing_the_result_key_entirely(self) -> None:
        line = json.dumps({"custom_id": "c1"})
        (result,) = list(batch_results_to_ir("messages", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_result"

    def test_a_succeeded_result_with_no_message_is_missing_message(self) -> None:
        line = json.dumps({"custom_id": "c1", "result": {"type": "succeeded"}})
        (result,) = list(batch_results_to_ir("messages", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_message"

    def test_a_converter_that_raises_on_a_succeeded_message_is_invalid_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "messages")
        line = json.dumps(
            {
                "custom_id": "c1",
                "result": {"type": "succeeded", "message": {"id": "m1"}},
            }
        )
        (result,) = list(batch_results_to_ir("messages", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_response"

    def test_an_errored_result_with_no_error_object_defaults_sensibly(self) -> None:
        line = json.dumps(
            {"custom_id": "c1", "result": {"type": "errored", "error": None}}
        )
        (result,) = list(batch_results_to_ir("messages", [line]))
        assert not isinstance(result, BatchReadError)
        assert result["error"] is not None
        assert result["error"]["code"] == "error"

    def test_a_malformed_result_line_is_a_read_error(self) -> None:
        (result,) = list(batch_results_to_ir("messages", ["not json {{"]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"

    def test_a_result_line_missing_custom_id_is_a_read_error(self) -> None:
        line = json.dumps({"result": {"type": "canceled"}})
        (result,) = list(batch_results_to_ir("messages", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_custom_id"


class TestGeminiInline:
    def test_a_non_mapping_request_entry_is_malformed(self) -> None:
        (result,) = list(batch_to_ir("google_generate", ["not-a-dict"]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"
        assert result.client_ref == "0"

    def test_a_non_mapping_result_entry_is_malformed(self) -> None:
        (result,) = list(batch_results_to_ir("google_generate", ["not-a-dict"]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"

    def test_a_converter_that_raises_on_a_request_is_invalid_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "google_generate")
        rows = [{"request": {"contents": []}}]
        (result,) = list(batch_to_ir("google_generate", rows))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_request"

    def test_a_converter_that_raises_on_a_response_is_invalid_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "google_generate")
        rows = [{"response": {"candidates": []}}]
        (result,) = list(batch_results_to_ir("google_generate", rows))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_response"

    def test_the_result_wrapper_with_no_usable_key_raises(self) -> None:
        with pytest.raises(ValueError, match="inlined"):
            list(batch_results_to_ir("google_generate", {"nope": True}))


class TestGeminiFile:
    def test_a_malformed_request_line_is_a_read_error(self) -> None:
        (result,) = list(
            batch_to_ir("google_generate", ["not json {{"], dialect="gemini_file")
        )
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"

    def test_a_request_line_missing_key_is_a_read_error(self) -> None:
        line = json.dumps({"request": {"contents": []}})
        (result,) = list(batch_to_ir("google_generate", [line], dialect="gemini_file"))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_custom_id"

    def test_a_malformed_result_line_is_a_read_error(self) -> None:
        (result,) = list(
            batch_results_to_ir(
                "google_generate", ["not json {{"], dialect="gemini_file"
            )
        )
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"

    def test_a_result_line_missing_key_is_a_read_error(self) -> None:
        line = json.dumps({"response": {"candidates": []}})
        (result,) = list(
            batch_results_to_ir("google_generate", [line], dialect="gemini_file")
        )
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_custom_id"

    def test_a_converter_that_raises_on_a_request_is_invalid_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "google_generate")
        line = json.dumps({"key": "k1", "request": {"contents": []}})
        (result,) = list(batch_to_ir("google_generate", [line], dialect="gemini_file"))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_request"

    def test_a_converter_that_raises_on_a_response_is_invalid_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patched(monkeypatch, "google_generate")
        line = json.dumps({"key": "k1", "response": {"candidates": []}})
        (result,) = list(
            batch_results_to_ir("google_generate", [line], dialect="gemini_file")
        )
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "invalid_response"

    def test_a_result_with_neither_response_nor_error_is_unknown_shape(self) -> None:
        line = json.dumps({"key": "k1"})
        (result,) = list(
            batch_results_to_ir("google_generate", [line], dialect="gemini_file")
        )
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "unknown_result_shape"
