"""The ``gemini_file`` codec (#1509 B2), against the documented fixture.

Unlike ``gemini_inline``, this dialect's items carry their own ``key`` (just
like ``openai_file``'s ``custom_id``), so the "shuffling results never
changes anything" rule applies here, not the ordinal exception.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_rosetta.batch import (
    BatchReadError,
    batch_results_to_ir,
    batch_to_ir,
    ir_to_batch,
    ir_to_batch_results,
)

from _util import ok_items, ok_results

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "batch"
_FIXTURE: dict[str, Any] = json.loads(
    (_FIXTURES / "gemini_file.json").read_text(encoding="utf-8")
)


class TestRequestRoundTrip:
    def test_a_to_ir_to_a(self) -> None:
        lines = [json.dumps(line) for line in _FIXTURE["request_lines"]]
        items = ok_items(
            batch_to_ir("google_generate", lines, dialect="gemini_file", model="m")
        )
        assert [it["client_ref"] for it in items] == ["request-1", "request-2"]
        written = [
            json.loads(line)
            for line in ir_to_batch("google_generate", items, dialect="gemini_file")
        ]
        assert [line["key"] for line in written] == ["request-1", "request-2"]
        assert all("model" not in line["request"] for line in written)

    def test_a_line_missing_key_is_a_read_error(self) -> None:
        line = json.dumps({"request": {"contents": []}})
        (result,) = list(batch_to_ir("google_generate", [line], dialect="gemini_file"))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_custom_id"

    def test_a_line_missing_request_names_the_key(self) -> None:
        line = json.dumps({"key": "k1"})
        (result,) = list(batch_to_ir("google_generate", [line], dialect="gemini_file"))
        assert isinstance(result, BatchReadError)
        assert result.client_ref == "k1"
        assert result.error["code"] == "missing_request"

    def test_only_this_formats_own_dialects_are_reachable(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="gemini_file"):
            list(batch_to_ir("messages", [], dialect="gemini_file"))


class TestResultRoundTrip:
    def test_b_to_ir_to_a(self) -> None:
        lines = [json.dumps(line) for line in _FIXTURE["result_lines"]]
        results = ok_results(
            batch_results_to_ir("google_generate", lines, dialect="gemini_file")
        )
        assert [r["client_ref"] for r in results] == ["request-1", "request-2"]
        written = [
            json.loads(line)
            for line in ir_to_batch_results(
                "google_generate", results, dialect="gemini_file"
            )
        ]
        assert [line["key"] for line in written] == ["request-1", "request-2"]
        assert "response" in written[0] and "error" in written[1]

    def test_result_order_is_never_the_join_key(self) -> None:
        lines = [json.dumps(line) for line in _FIXTURE["result_lines"]]
        forward = {
            r["client_ref"]: r
            for r in ok_results(
                batch_results_to_ir("google_generate", lines, dialect="gemini_file")
            )
        }
        backward = {
            r["client_ref"]: r
            for r in ok_results(
                batch_results_to_ir(
                    "google_generate", list(reversed(lines)), dialect="gemini_file"
                )
            )
        }
        assert forward == backward

    def test_the_status_field_is_accepted_as_an_alternate_error_spelling(self) -> None:
        line = json.dumps({"key": "k1", "status": {"code": 400, "message": "bad"}})
        (result,) = ok_results(
            batch_results_to_ir("google_generate", [line], dialect="gemini_file")
        )
        assert result["error"] is not None
        assert result["error"]["message"] == "bad"
