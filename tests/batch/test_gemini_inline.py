"""The ``gemini_inline`` codec (#1509 B2), against the documented fixture.

This is the one dialect whose result container carries no key: the ordinal
position is the join, so shuffling the result list does change the pairing —
that is the dialect's own design, pinned here rather than asserted away.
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
from llm_rosetta.ir.model import BatchItem

from _util import ok_items, ok_results

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "batch"
_FIXTURE: dict[str, Any] = json.loads(
    (_FIXTURES / "google_generate.json").read_text(encoding="utf-8")
)


class TestRequestRoundTrip:
    def test_a_to_ir_to_a(self) -> None:
        items = ok_items(
            batch_to_ir(
                "google_generate",
                _FIXTURE["request_container"],
                model="gemini-3.8-flash",
            )
        )
        assert [it["client_ref"] for it in items] == ["0", "1"]
        written = ir_to_batch("google_generate", items)
        rows = written["batch"]["input_config"]["requests"]["requests"]
        assert [row["metadata"]["key"] for row in rows] == ["0", "1"]
        assert [row["request"]["contents"][0]["parts"][0]["text"] for row in rows] == [
            entry["request"]["contents"][0]["parts"][0]["text"]
            for entry in _FIXTURE["request_container"]["batch"]["input_config"][
                "requests"
            ]["requests"]
        ]

    def test_the_model_is_injected_on_read_and_stripped_on_write(self) -> None:
        items = ok_items(
            batch_to_ir(
                "google_generate",
                _FIXTURE["request_container"],
                model="gemini-3.8-flash",
            )
        )
        assert items[0]["request"]["model"] == "gemini-3.8-flash"
        written = ir_to_batch("google_generate", items)
        row = written["batch"]["input_config"]["requests"]["requests"][0]
        assert "model" not in row["request"]

    def test_the_bare_items_array_is_accepted_too(self) -> None:
        rows = _FIXTURE["request_container"]["batch"]["input_config"]["requests"][
            "requests"
        ]
        items = list(batch_to_ir("google_generate", rows))
        assert len(items) == 2

    def test_a_container_with_no_requests_array_raises(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="requests"):
            list(batch_to_ir("google_generate", {"nope": True}))

    def test_a_bare_request_entry_is_read_directly(self) -> None:
        """The REST create may send a bare ``GenerateContentRequest``."""
        (item,) = ok_items(
            batch_to_ir("google_generate", [{"contents": []}], model="m")
        )
        assert item["client_ref"] == "0"
        assert item["request"]["model"] == "m"

    def test_a_non_object_entry_is_a_read_error(self) -> None:
        (result,) = list(batch_to_ir("google_generate", ["nope"]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "malformed_line"
        assert result.client_ref == "0"


class TestWriteOrderingIsTheJoinKey:
    def test_items_are_written_in_index_order_even_when_given_reversed(
        self,
    ) -> None:
        items = ok_items(
            batch_to_ir("google_generate", _FIXTURE["request_container"], model="m")
        )
        reversed_items = list(reversed(items))
        written = ir_to_batch("google_generate", reversed_items)
        rows = written["batch"]["input_config"]["requests"]["requests"]
        assert [row["metadata"]["key"] for row in rows] == ["0", "1"]

    def test_an_item_with_no_numeric_ref_keeps_the_given_order(self) -> None:
        items = [
            BatchItem(client_ref="alpha", request={"model": "m", "messages": []}),
            BatchItem(client_ref="beta", request={"model": "m", "messages": []}),
        ]
        written = ir_to_batch("google_generate", items)
        rows = written["batch"]["input_config"]["requests"]["requests"]
        assert [row["metadata"]["key"] for row in rows] == ["alpha", "beta"]


class TestResultRoundTrip:
    def test_b_to_ir_to_a(self) -> None:
        results = ok_results(
            batch_results_to_ir("google_generate", _FIXTURE["result_container"])
        )
        assert [r.get("response") is not None for r in results] == [True, False]
        assert [r.get("error") is not None for r in results] == [False, True]
        written = ir_to_batch_results("google_generate", results)
        assert len(written) == 2
        assert "response" in written[0] and "error" in written[1]

    def test_shuffling_the_result_list_does_change_the_pairing(self) -> None:
        """The documented exception to the "order never matters" rule."""
        forward = ok_results(
            batch_results_to_ir("google_generate", _FIXTURE["result_container"])
        )
        backward = ok_results(
            batch_results_to_ir(
                "google_generate", list(reversed(_FIXTURE["result_container"]))
            )
        )
        # Same index ("0"), different content: position 0 answers a different
        # entry depending on which end of the list it came from.
        assert forward[0]["client_ref"] == backward[0]["client_ref"] == "0"
        assert forward[0] != backward[0]

    def test_an_entry_with_neither_response_nor_error_is_a_read_error(self) -> None:
        (result,) = list(batch_results_to_ir("google_generate", [{}]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "unknown_result_shape"

    def test_the_wrapped_container_is_accepted_for_results_too(self) -> None:
        wrapped = {"inlinedResponses": _FIXTURE["result_container"]}
        results = list(batch_results_to_ir("google_generate", wrapped))
        assert len(results) == 2

    def test_the_snake_case_result_wrapper_is_accepted(self) -> None:
        wrapped = {"dest": {"inlined_responses": _FIXTURE["result_container"]}}
        results = list(batch_results_to_ir("google_generate", wrapped))
        assert len(results) == 2

    def test_the_operation_response_is_accepted(self) -> None:
        """A live retrieve nests the array in the Operation's response."""
        inner = _FIXTURE["result_container"]
        operation = {
            "name": "batches/1",
            "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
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
        }
        results = ok_results(batch_results_to_ir("google_generate", operation))

        assert len(results) == 2
        assert [r.get("error") is not None for r in results] == [False, True]
