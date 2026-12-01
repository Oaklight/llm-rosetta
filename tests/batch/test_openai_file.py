"""The ``openai_file`` codec, shared by ``chat_completions`` and ``open_responses``
(#1509 B2), against the documented fixtures.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from llm_rosetta.batch import (
    BatchReadError,
    batch_results_to_ir,
    batch_to_ir,
    ir_to_batch,
    ir_to_batch_results,
)

from _util import ok_items, ok_results

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "batch"


def _load(name: str) -> dict:
    return json.loads((_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


_CHAT = _load("chat_completions")
_RESP = _load("open_responses")


@pytest.mark.parametrize(
    "format,fixture",
    [("chat_completions", _CHAT), ("open_responses", _RESP)],
)
class TestRequestRoundTrip:
    def test_a_to_ir_to_a(self, format: str, fixture: dict) -> None:
        lines = [json.dumps(line) for line in fixture["request_lines"]]
        items = ok_items(batch_to_ir(format, lines))
        assert [it["client_ref"] for it in items] == [
            line["custom_id"] for line in fixture["request_lines"]
        ]
        written = [json.loads(line) for line in ir_to_batch(format, items)]
        assert [line["custom_id"] for line in written] == [
            line["custom_id"] for line in fixture["request_lines"]
        ]
        assert [line["url"] for line in written] == [
            line["url"] for line in fixture["request_lines"]
        ]

    def test_accepts_pre_parsed_dicts_as_well_as_text(
        self, format: str, fixture: dict
    ) -> None:
        from_text = list(batch_to_ir(format, [json.dumps(fixture["request_lines"][0])]))
        from_dict = list(batch_to_ir(format, [fixture["request_lines"][0]]))
        assert from_text == from_dict


@pytest.mark.parametrize(
    "format,fixture",
    [("chat_completions", _CHAT), ("open_responses", _RESP)],
)
class TestResultRoundTrip:
    def test_b_to_ir_to_a(self, format: str, fixture: dict) -> None:
        """Results of *this* format, read then written back by the same codec."""
        lines = [json.dumps(line) for line in fixture["result_lines"]]
        results = ok_results(batch_results_to_ir(format, lines))
        written = [json.loads(line) for line in ir_to_batch_results(format, results)]
        assert [line["custom_id"] for line in written] == [
            line["custom_id"] for line in fixture["result_lines"]
        ]
        # A successful line round-trips as a success, an errored one as an error.
        for original, out in zip(fixture["result_lines"], written, strict=True):
            assert (out["error"] is None) == (original["error"] is None)

    def test_result_order_is_never_the_join_key(
        self, format: str, fixture: dict
    ) -> None:
        lines = [json.dumps(line) for line in fixture["result_lines"]]
        shuffled = lines[:]
        random.Random(0).shuffle(shuffled)
        in_order = {
            r["client_ref"]: r for r in ok_results(batch_results_to_ir(format, lines))
        }
        out_of_order = {
            r["client_ref"]: r
            for r in ok_results(batch_results_to_ir(format, shuffled))
        }
        assert in_order == out_of_order


class TestMalformedLines:
    def test_a_line_that_is_not_json_is_a_read_error_not_a_crash(self) -> None:
        (result,) = list(batch_to_ir("chat_completions", ["not json {{"]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"

    def test_a_line_missing_custom_id_is_a_read_error(self) -> None:
        line = {"method": "POST", "url": "/v1/chat/completions", "body": {}}
        (result,) = list(batch_to_ir("chat_completions", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_custom_id"

    def test_a_line_missing_body_names_the_custom_id_it_still_has(self) -> None:
        line = {"custom_id": "r1", "method": "POST", "url": "/v1/chat/completions"}
        (result,) = list(batch_to_ir("chat_completions", [line]))
        assert isinstance(result, BatchReadError)
        assert result.client_ref == "r1"
        assert result.error["code"] == "missing_body"

    def test_a_result_line_with_neither_response_nor_error_is_a_read_error(
        self,
    ) -> None:
        line = {"id": "x", "custom_id": "r1", "response": None, "error": None}
        (result,) = list(batch_results_to_ir("chat_completions", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "unknown_result_shape"
        assert result.client_ref == "r1"

    def test_blank_lines_are_skipped_not_errors(self) -> None:
        line = json.dumps(_CHAT["request_lines"][0])
        items = list(batch_to_ir("chat_completions", ["", "   ", line]))
        assert len(items) == 1


def test_the_endpoint_defaults_to_the_catalog_one() -> None:
    items = ok_items(
        batch_to_ir("chat_completions", [json.dumps(_CHAT["request_lines"][0])])
    )
    (line,) = [json.loads(ln) for ln in ir_to_batch("chat_completions", items)]
    assert line["url"] == "/v1/chat/completions"


def test_the_endpoint_can_be_overridden() -> None:
    items = ok_items(
        batch_to_ir("chat_completions", [json.dumps(_CHAT["request_lines"][0])])
    )
    (line,) = [
        json.loads(ln)
        for ln in ir_to_batch(
            "chat_completions", items, endpoint="/v1/chat/completions/custom"
        )
    ]
    assert line["url"] == "/v1/chat/completions/custom"
