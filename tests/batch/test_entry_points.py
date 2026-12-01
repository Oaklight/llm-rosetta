"""The four public entry points themselves (#1509 B2): format and dialect
resolution, the unsupported-format refusal, and the line-by-line contract.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from llm_rosetta.batch import (
    UnsupportedBatchFormat,
    batch_results_to_ir,
    batch_spec_and_codec,
    batch_to_ir,
    ir_to_batch,
    ir_to_batch_results,
)


class TestUnsupportedFormat:
    def test_google_interactions_is_unsupported_by_this_format(self) -> None:
        with pytest.raises(UnsupportedBatchFormat, match="unsupported by this format"):
            list(batch_to_ir("google_interactions", []))

    def test_every_entry_point_refuses_it(self) -> None:
        for call in (
            lambda: list(batch_to_ir("google_interactions", [])),
            lambda: ir_to_batch("google_interactions", []),
            lambda: list(batch_results_to_ir("google_interactions", [])),
            lambda: ir_to_batch_results("google_interactions", []),
        ):
            with pytest.raises(UnsupportedBatchFormat):
                call()

    def test_an_unknown_format_name_is_unsupported_too(self) -> None:
        with pytest.raises(UnsupportedBatchFormat):
            list(batch_to_ir("not_a_real_format", []))


class TestDialectResolution:
    def test_the_default_dialect_is_the_catalogs_own(self) -> None:
        spec, codec = batch_spec_and_codec("messages")
        assert spec.dialect == "anthropic_inline"
        assert codec.__name__.endswith("anthropic_inline")

    def test_google_generates_file_variant_is_reachable_by_name(self) -> None:
        spec, codec = batch_spec_and_codec("google_generate", dialect="gemini_file")
        assert spec.dialect == "gemini_file"
        assert codec.__name__.endswith("gemini_file")

    def test_a_dialect_this_format_does_not_own_is_refused(self) -> None:
        with pytest.raises(ValueError, match="openai_file"):
            batch_spec_and_codec("messages", dialect="openai_file")


class TestReadFunctionsAreGenerators:
    def test_batch_to_ir_does_not_read_anything_until_iterated(self) -> None:
        calls = []

        def _poison() -> Iterator[str]:
            calls.append("read")
            yield '{"custom_id": "r1", "method": "POST", "url": "/v1/chat/completions", "body": {}}'

        result = batch_to_ir("chat_completions", _poison())
        assert calls == []  # building the generator reads nothing
        next(result)
        assert calls == ["read"]

    def test_batch_results_to_ir_is_the_same(self) -> None:
        calls = []

        def _poison() -> Iterator[str]:
            calls.append("read")
            yield '{"custom_id": "r1", "response": {"status_code": 200, "request_id": "x", "body": {}}, "error": null}'

        result = batch_results_to_ir("chat_completions", _poison())
        assert calls == []
        next(result)
        assert calls == ["read"]
