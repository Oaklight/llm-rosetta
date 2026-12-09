"""Unit tests for the emulated-batch pieces (#1509 B5).

The container shapes are read and written by core's codecs; what is tested
here is the small amount the gateway adds around them — the wire bodies it
runs, the usage it sums, the error it normalizes, the state its item counts
add up to, and the caps the config carries.
"""

from __future__ import annotations

import json

import pytest

from llm_rosetta.api import BatchReadError, batch_results_to_ir

from llm_rosetta_gateway.batch.items import (
    ITEM_CANCELED,
    ITEM_ERRORED,
    ITEM_EXPIRED,
    ITEM_PENDING,
    ITEM_RUNNING,
    ITEM_SUCCEEDED,
    EmulatedItem,
)
from llm_rosetta_gateway.config.parse import parse_emulated_batch
from llm_rosetta_gateway.proxy.batch_emulate import (
    item_error,
    item_usage,
    job_state,
    line_bodies,
    normalized_counts,
    result_container,
    retryable_status,
    wire_bodies,
)


class TestConfig:
    def test_absent_section_is_the_defaults(self):
        limits = parse_emulated_batch(None)
        assert limits.max_items == 500
        assert limits.max_bytes == 5_000_000
        assert limits.attempts == 3

    def test_declared_values_override(self):
        limits = parse_emulated_batch({"max_items": 5, "workers": 1})
        assert limits.max_items == 5
        assert limits.workers == 1
        assert limits.concurrency == 4

    @pytest.mark.parametrize(
        "raw",
        [
            [],
            {"unknown": 1},
            {"max_items": 0},
            {"max_items": "5"},
            {"attempts": True},
        ],
    )
    def test_a_malformed_section_is_refused(self, raw):
        with pytest.raises(ValueError):
            parse_emulated_batch(raw)


class TestWireBodies:
    def test_openai_lines_carry_their_body(self):
        text = (
            '{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", '
            '"body": {"model": "m", "messages": []}}\n'
            "\n"
        )
        assert line_bodies(text) == [{"model": "m", "messages": []}]

    def test_anthropic_inline_reads_params(self):
        container = {
            "requests": [
                {"custom_id": "a", "params": {"model": "m", "max_tokens": 5}},
                {"custom_id": "b", "params": {"model": "m"}},
            ]
        }
        bodies = wire_bodies("messages", container)
        assert [body.get("max_tokens") for body in bodies] == [5, None]

    @pytest.mark.parametrize("key", ["input_config", "inputConfig"])
    def test_gemini_inline_reads_bare_and_wrapped_entries(self, key):
        container = {
            "batch": {
                key: {
                    "requests": {
                        "requests": [
                            {"contents": [{"role": "user", "parts": []}]},
                            {"request": {"contents": []}},
                        ]
                    }
                }
            }
        }
        bodies = wire_bodies("google_generate", container)
        assert "contents" in bodies[0]
        assert bodies[1] == {"contents": []}

    def test_an_unreadable_container_is_refused(self):
        with pytest.raises(ValueError):
            wire_bodies("chat_completions", {})


class TestUsage:
    def test_chat_tokens(self):
        usage = item_usage(
            "chat_completions",
            {"usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
        )
        assert usage == {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}

    def test_messages_tokens_have_no_total_upstream(self):
        usage = item_usage(
            "messages", {"usage": {"input_tokens": 3, "output_tokens": 2}}
        )
        assert usage == {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}

    def test_a_messages_answers_cache_is_not_added_to_its_stored_total(self):
        """The stored total has always been the two halves; keep it so."""
        usage = item_usage(
            "messages",
            {
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "cache_read_input_tokens": 40,
                    "cache_creation_input_tokens": 5,
                }
            },
        )
        assert usage == {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}

    def test_responses_tokens_use_the_responses_names(self):
        usage = item_usage(
            "open_responses",
            {
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 3,
                    "total_tokens": 14,
                    "input_tokens_details": {"cached_tokens": 7},
                }
            },
        )
        assert usage == {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14}

    def test_gemini_metadata(self):
        usage = item_usage(
            "google_generate",
            {
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 5,
                }
            },
        )
        assert usage == {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5}

    def test_no_usage_is_none_not_zero(self):
        assert item_usage("chat_completions", {}) is None


class TestErrors:
    def test_the_client_envelope_is_passed_through(self):
        body = json.dumps(
            {"error": {"code": "invalid_request_error", "message": "bad"}}
        )
        assert item_error(400, body) == {
            "code": "invalid_request_error",
            "message": "bad",
        }

    def test_a_non_json_body_falls_back_to_the_status(self):
        error = item_error(502, "upstream exploded")
        assert error["code"] == "502"
        assert error["message"] == "upstream exploded"

    def test_retry_is_throttling_or_a_server_fault(self):
        assert retryable_status(429)
        assert retryable_status(500)
        assert retryable_status(503)
        assert not retryable_status(400)


class TestJobState:
    @pytest.mark.parametrize(
        "status,succeeded,failed,expected",
        [
            ("queued", 0, 0, "queued"),
            ("running", 1, 0, "running"),
            ("succeeded", 2, 0, "completed"),
            ("succeeded", 1, 1, "partially_completed"),
            ("succeeded", 0, 2, "failed"),
            ("cancelled", 0, 0, "cancelled"),
            ("failed", 1, 0, "failed"),
        ],
    )
    def test_status_and_counts(self, status, succeeded, failed, expected):
        counts = {
            "total": succeeded + failed,
            "succeeded": succeeded,
            "errored": failed,
        }
        assert job_state(status, counts) == expected

    def test_expired_items_are_the_dialects_own_word(self):
        counts = {
            "total": 2,
            "succeeded": 1,
            "errored": 0,
            "expired": 1,
            "canceled": 0,
        }
        assert job_state("succeeded", counts) == "partially_completed"
        assert job_state("succeeded", counts, expired=True) == "expired"
        assert (
            job_state("failed", {"total": 1, "expired": 1, "succeeded": 0}) == "expired"
        )

    def test_normalized_counts_use_the_ir_vocabulary(self):
        assert normalized_counts(
            {"total": 3, "pending": 1, "running": 1, "succeeded": 1, "canceled": 0}
        ) == {
            "total": 3,
            "succeeded": 1,
            "errored": 0,
            "cancelled": 0,
            "expired": 0,
            "processing": 2,
        }


def _item(index: int, state: str, **kw) -> EmulatedItem:
    return EmulatedItem(
        client_batch_id="bcl_x",
        item_index=index,
        client_ref=kw.pop("ref", str(index)),
        request={},
        state=state,
        attempts=1,
        response=kw.pop("response", None),
        error=kw.pop("error", None),
        usage=None,
    )


class TestResultContainer:
    """The gateway's container is read by core's own result codec."""

    def test_openai_success_and_canceled_items(self):
        container = result_container(
            "chat_completions",
            [
                _item(0, ITEM_SUCCEEDED, ref="a", response={"id": "x"}),
                _item(1, ITEM_CANCELED, ref="b"),
            ],
        )
        results = [
            entry
            for entry in batch_results_to_ir("chat_completions", container)
            if not hasattr(entry, "error")
        ]
        assert [entry["client_ref"] for entry in results] == ["a", "b"]  # type: ignore[typeddict-item]
        assert results[0].get("response") is not None
        error = results[1].get("error")
        assert isinstance(error, dict)
        assert error["code"] == "batch_cancelled"

    def test_messages_carries_each_dialects_own_result_type(self):
        container = result_container(
            "messages",
            [
                _item(0, ITEM_SUCCEEDED, ref="a", response={"id": "x"}),
                _item(1, ITEM_ERRORED, ref="b", error={"code": "e", "message": "m"}),
                _item(2, ITEM_EXPIRED, ref="c"),
            ],
        )
        assert [line["result"]["type"] for line in container] == [
            "succeeded",
            "errored",
            "expired",
        ]

    def test_gemini_is_positional_and_ordered(self):
        container = result_container(
            "google_generate",
            [
                _item(0, ITEM_SUCCEEDED, response={"candidates": []}),
                _item(1, ITEM_ERRORED, error={"code": "e", "message": "m"}),
            ],
        )
        assert "response" in container[0]
        assert container[1]["error"]["code"] == "e"
        results = list(batch_results_to_ir("google_generate", container))
        assert not [entry for entry in results if isinstance(entry, BatchReadError)]
        refs = [
            entry["client_ref"]
            for entry in results
            if not isinstance(entry, BatchReadError)
        ]
        assert refs == ["0", "1"]


class TestItemStates:
    def test_pending_is_not_terminal(self):
        assert not _item(0, ITEM_PENDING).terminal
        assert not _item(0, ITEM_RUNNING).terminal
        assert _item(0, ITEM_SUCCEEDED).terminal
        assert _item(0, ITEM_CANCELED).terminal
