"""The ``anthropic_inline`` codec (#1509 B2), against the documented fixture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.batch import (
    BatchReadError,
    batch_results_to_ir,
    batch_to_ir,
    ir_to_batch,
    ir_to_batch_results,
)
from llm_rosetta.ir.model import BatchItem, BatchResultItem

from _util import ok_items, ok_results

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "batch"
_FIXTURE: dict[str, Any] = json.loads(
    (_FIXTURES / "messages.json").read_text(encoding="utf-8")
)


class TestRequestRoundTrip:
    def test_a_to_ir_to_a(self) -> None:
        items = ok_items(batch_to_ir("messages", _FIXTURE["request_container"]))
        written = ir_to_batch("messages", items)
        assert written == {
            "requests": [
                {
                    "custom_id": "my-custom-id-1",
                    "params": {
                        "model": "claude-opus-5-5",
                        "max_tokens": 1024,
                        "messages": [
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": "Hello, world"}],
                            }
                        ],
                    },
                }
            ]
        }

    def test_the_whole_container_must_be_shaped_like_a_create_body(self) -> None:
        with pytest.raises(ValueError, match="requests"):
            list(batch_to_ir("messages", {"not_requests": []}))

    def test_an_entry_missing_custom_id_is_a_read_error(self) -> None:
        container = {
            "requests": [{"params": {"model": "m", "max_tokens": 1, "messages": []}}]
        }
        (result,) = list(batch_to_ir("messages", container))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_custom_id"

    def test_an_entry_missing_params_names_the_custom_id(self) -> None:
        container = {"requests": [{"custom_id": "c1"}]}
        (result,) = list(batch_to_ir("messages", container))
        assert isinstance(result, BatchReadError)
        assert result.client_ref == "c1"
        assert result.error["code"] == "missing_params"


class TestCustomIdValidation:
    @pytest.mark.parametrize("ref", ["my-custom-id-1", "a", "A_1-2", "x" * 64])
    def test_a_valid_ref_is_accepted(self, ref: str) -> None:
        item = BatchItem(client_ref=ref, request={"model": "m", "messages": []})
        written = ir_to_batch("messages", [item])
        assert written["requests"][0]["custom_id"] == ref

    @pytest.mark.parametrize("ref", ["has a space", "has/a/slash", "x" * 65, ""])
    def test_an_invalid_ref_is_refused_not_truncated(self, ref: str) -> None:
        item = BatchItem(client_ref=ref, request={"model": "m", "messages": []})
        with pytest.raises(ValueError, match="custom_id"):
            ir_to_batch("messages", [item])


class TestResultRoundTrip:
    def test_b_to_ir_to_a(self) -> None:
        lines = [json.dumps(line) for line in _FIXTURE["result_lines"]]
        results = ok_results(batch_results_to_ir("messages", lines))
        assert [r["client_ref"] for r in results] == [
            line["custom_id"] for line in _FIXTURE["result_lines"]
        ]
        written = [
            json.loads(line) for line in ir_to_batch_results("messages", results)
        ]
        assert [line["result"]["type"] for line in written] == [
            "succeeded",
            "errored",
            "canceled",
            "expired",
        ]

    def test_result_order_is_never_the_join_key(self) -> None:
        lines = [json.dumps(line) for line in _FIXTURE["result_lines"]]
        reversed_lines = list(reversed(lines))
        forward = {
            r["client_ref"]: r
            for r in ok_results(batch_results_to_ir("messages", lines))
        }
        backward = {
            r["client_ref"]: r
            for r in ok_results(batch_results_to_ir("messages", reversed_lines))
        }
        assert forward == backward

    def test_an_unrecognized_result_type_is_a_read_error(self) -> None:
        line = json.dumps({"custom_id": "c1", "result": {"type": "something_new"}})
        (result,) = list(batch_results_to_ir("messages", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "unknown_result_type"
        assert result.client_ref == "c1"

    def test_a_line_missing_result_is_a_read_error(self) -> None:
        line = json.dumps({"custom_id": "c1"})
        (result,) = list(batch_results_to_ir("messages", [line]))
        assert isinstance(result, BatchReadError)
        assert result.error["code"] == "missing_result"

    def test_errored_message_is_retryable_only_for_the_retryable_types(self) -> None:
        def _result_for(error_type: str) -> BatchResultItem:
            line = json.dumps(
                {
                    "custom_id": "c1",
                    "result": {
                        "type": "errored",
                        "error": {
                            "type": "error",
                            "error": {"type": error_type, "message": "x"},
                        },
                    },
                }
            )
            (result,) = ok_results(batch_results_to_ir("messages", [line]))
            return result

        def _retryable(error_type: str) -> bool | None:
            error = _result_for(error_type).get("error")
            return error["retryable"] if error is not None else None

        assert _retryable("rate_limit_error") is True
        assert _retryable("invalid_request_error") is False
