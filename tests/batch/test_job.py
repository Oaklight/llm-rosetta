"""The job renderers: a normalized state and its counts, in a client dialect.

Two rules are pinned here (#1509 B4):

* a dialect is only given a state word it publishes — every rendered word is
  a key of that dialect's upstream ``state_map``;
* a partial completion renders as the dialect's terminal word, because none
  of the three dialogs publishes a partial state; the partiality lives in the
  counts and the per-item results.
"""

from __future__ import annotations

from typing import get_args

import pytest

from llm_rosetta.batch import (
    UnsupportedBatchFormat,
    job_from_provider,
    render_job_counts,
    render_job_state,
)
from llm_rosetta.batch.job import render_counts, render_state
from llm_rosetta.formats.batch import DIALECTS, batch_specs_for_dialect
from llm_rosetta.ir.model.batch import BatchJobState

#: The spec being pinned: normalized state → each dialect's published word.
#: Anthropic has two processing words only, so every terminal state is
#: ``ended`` and the detail travels in ``request_counts``.
EXPECTED: dict[str, dict[str, str]] = {
    "openai_file": {
        "validating": "validating",
        "queued": "validating",
        "running": "in_progress",
        "finalizing": "finalizing",
        "completed": "completed",
        "partially_completed": "completed",
        "cancelled": "cancelled",
        "expired": "expired",
        "failed": "failed",
    },
    "anthropic_inline": {
        "validating": "in_progress",
        "queued": "in_progress",
        "running": "in_progress",
        "finalizing": "in_progress",
        "completed": "ended",
        "partially_completed": "ended",
        "cancelled": "ended",
        "expired": "ended",
        "failed": "ended",
    },
    "gemini_inline": {
        "validating": "JOB_STATE_PENDING",
        "queued": "JOB_STATE_PENDING",
        "running": "JOB_STATE_RUNNING",
        "finalizing": "JOB_STATE_RUNNING",
        "completed": "JOB_STATE_SUCCEEDED",
        "partially_completed": "JOB_STATE_SUCCEEDED",
        "cancelled": "JOB_STATE_CANCELLED",
        "expired": "JOB_STATE_EXPIRED",
        "failed": "JOB_STATE_FAILED",
    },
}
EXPECTED["gemini_file"] = EXPECTED["gemini_inline"]

STATES = get_args(BatchJobState)


class TestRenderState:
    def test_every_dialect_is_covered_by_the_expected_table(self) -> None:
        assert set(EXPECTED) == set(DIALECTS)

    @pytest.mark.parametrize("dialect", sorted(EXPECTED))
    @pytest.mark.parametrize("state", STATES)
    def test_a_state_renders_the_pinned_word(self, dialect: str, state: str) -> None:
        assert render_state(dialect, state) == EXPECTED[dialect][state]

    @pytest.mark.parametrize("dialect", sorted(DIALECTS))
    @pytest.mark.parametrize("state", STATES)
    def test_a_rendered_word_is_one_the_vendor_sends(
        self, dialect: str, state: str
    ) -> None:
        """The rule: never invent a state word."""
        spec = batch_specs_for_dialect(dialect)[0]
        assert render_state(dialect, state) in spec.state_map

    @pytest.mark.parametrize("dialect", sorted(DIALECTS))
    def test_a_partial_completion_renders_as_the_terminal_word(
        self, dialect: str
    ) -> None:
        spec = batch_specs_for_dialect(dialect)[0]

        assert spec.state_map[render_state(dialect, "partially_completed")] == (
            "completed"
        )

    def test_anthropic_only_ever_renders_its_two_processing_words(self) -> None:
        assert {render_state("anthropic_inline", state) for state in STATES} == {
            "in_progress",
            "ended",
        }

    def test_an_unknown_state_names_itself(self) -> None:
        with pytest.raises(ValueError, match="bogus"):
            render_state("openai_file", "bogus")

    def test_an_unknown_dialect_names_itself(self) -> None:
        with pytest.raises(ValueError, match="emulated"):
            render_state("emulated", "running")


class TestRenderCounts:
    def test_openai_derives_its_three_keys(self) -> None:
        counts = {
            "total": 10,
            "processing": 1,
            "succeeded": 6,
            "errored": 2,
            "cancelled": 1,
            "expired": 0,
        }

        assert render_counts("openai_file", counts) == {
            "total": 10,
            "completed": 6,
            "failed": 3,
        }

    def test_openai_sums_the_total_when_only_item_counts_are_present(self) -> None:
        counts = {"succeeded": 2, "errored": 1}

        assert render_counts("openai_file", counts)["total"] == 3

    def test_openai_renders_only_what_is_reported(self) -> None:
        assert render_counts("openai_file", {}) == {}
        assert render_counts("openai_file", {"succeeded": 4}) == {
            "total": 4,
            "completed": 4,
        }

    def test_anthropic_renames_cancelled_to_canceled(self) -> None:
        counts = {
            "processing": 1,
            "succeeded": 2,
            "errored": 3,
            "cancelled": 4,
            "expired": 5,
        }

        assert render_counts("anthropic_inline", counts) == {
            "processing": 1,
            "succeeded": 2,
            "errored": 3,
            "canceled": 4,
            "expired": 5,
        }

    def test_anthropic_omits_what_was_not_reported(self) -> None:
        assert render_counts("anthropic_inline", {"succeeded": 2}) == {"succeeded": 2}

    @pytest.mark.parametrize("dialect", ["gemini_inline", "gemini_file"])
    def test_gemini_publishes_no_counters(self, dialect: str) -> None:
        assert render_counts(dialect, {"total": 3, "succeeded": 3}) == {}

    def test_an_unknown_dialect_names_itself(self) -> None:
        with pytest.raises(ValueError, match="emulated"):
            render_counts("emulated", {})


class TestEntryPoints:
    def test_the_state_is_rendered_in_the_formats_own_words(self) -> None:
        assert render_job_state("messages", "partially_completed") == "ended"
        assert (
            render_job_state("chat_completions", "partially_completed") == "completed"
        )

    def test_the_file_variant_is_reached_through_the_dialect(self) -> None:
        assert (
            render_job_state("google_generate", "expired", dialect="gemini_file")
            == "JOB_STATE_EXPIRED"
        )

    def test_a_format_without_a_batch_surface_is_refused(self) -> None:
        with pytest.raises(UnsupportedBatchFormat):
            render_job_state("google_interactions", "running")
        with pytest.raises(UnsupportedBatchFormat):
            render_job_counts("google_interactions", {"total": 1})

    def test_a_foreign_dialect_is_refused(self) -> None:
        with pytest.raises(ValueError, match="gemini_inline"):
            render_job_state("chat_completions", "running", dialect="gemini_inline")

    def test_the_counts_are_rendered_in_the_formats_own_keys(self) -> None:
        assert render_job_counts("google_generate", {"total": 2}) == {}
        assert render_job_counts(
            "chat_completions", {"succeeded": 1, "errored": 1}
        ) == {"total": 2, "completed": 1, "failed": 1}


class TestJobFromProvider:
    """The upstream reader: each dialect's job object → the IR envelope."""

    def test_an_openai_batch_object(self) -> None:
        job = job_from_provider(
            "chat_completions",
            {
                "id": "batch_abc",
                "status": "completed",
                "created_at": 1764000000,
                "expires_at": 1764086400,
                "request_counts": {"total": 10, "completed": 7, "failed": 3},
            },
        )

        assert job == {
            "id": "batch_abc",
            "state": "completed",
            "mode": "native",
            "counts": {"total": 10, "succeeded": 7, "errored": 3},
            "created_at": 1764000000,
            "expires_at": 1764086400,
        }

    def test_an_openai_object_without_counts_keeps_the_key_absent(self) -> None:
        job = job_from_provider(
            "open_responses", {"id": "batch_abc", "status": "validating"}
        )

        assert "counts" not in job
        assert job["state"] == "validating"

    def test_an_unknown_openai_status_is_refused(self) -> None:
        with pytest.raises(ValueError, match="paused"):
            job_from_provider(
                "chat_completions", {"id": "batch_abc", "status": "paused"}
            )

    def test_an_anthropic_message_batch(self) -> None:
        job = job_from_provider(
            "messages",
            {
                "id": "msgbatch_01",
                "processing_status": "ended",
                "created_at": "2026-12-01T09:00:00.123Z",
                "expires_at": "2026-12-02T09:00:00Z",
                "request_counts": {
                    "processing": 0,
                    "succeeded": 4,
                    "errored": 1,
                    "canceled": 2,
                    "expired": 0,
                },
            },
        )

        assert job["id"] == "msgbatch_01"
        assert job["state"] == "completed"
        assert job["counts"] == {
            "processing": 0,
            "succeeded": 4,
            "errored": 1,
            "cancelled": 2,
            "expired": 0,
        }
        assert job["created_at"] == 1796115600
        assert job["expires_at"] == 1796202000

    def test_an_anthropic_batch_still_running(self) -> None:
        job = job_from_provider(
            "messages", {"id": "msgbatch_01", "processing_status": "in_progress"}
        )

        assert job["state"] == "running"
        assert "counts" not in job

    @pytest.mark.parametrize("dialect", [None, "gemini_file"])
    def test_a_gemini_batch_job(self, dialect: str | None) -> None:
        job = job_from_provider(
            "google_generate",
            {
                "name": "batches/12345",
                "state": "JOB_STATE_SUCCEEDED",
                "createTime": "2026-12-01T09:00:00Z",
            },
            dialect=dialect,
        )

        assert job == {
            "id": "12345",
            "state": "completed",
            "mode": "native",
            "created_at": 1796115600,
        }

    @pytest.mark.parametrize("state_word", ["BATCH_STATE_RUNNING", "JOB_STATE_RUNNING"])
    def test_a_gemini_batch_state_alias_is_read(self, state_word: str) -> None:
        """REST says ``BATCH_STATE_*``; the SDK normalizes to ``JOB_STATE_*``."""
        job = job_from_provider(
            "google_generate",
            {"name": "batches/1", "state": state_word},
        )

        assert job["state"] == "running"

    @pytest.mark.parametrize("dialect", [None, "gemini_file"])
    def test_a_gemini_operation_wrapper_is_read(self, dialect: str | None) -> None:
        """A live create/retrieve answers an Operation, state under metadata."""
        job = job_from_provider(
            "google_generate",
            {
                "name": "batches/12345",
                "metadata": {
                    "@type": (
                        "type.googleapis.com/"
                        "google.ai.generativelanguage.v1main.GenerateContentBatch"
                    ),
                    "name": "batches/12345",
                    "state": "BATCH_STATE_SUCCEEDED",
                    "createTime": "2026-12-01T09:00:00Z",
                },
                "done": True,
                "response": {
                    "@type": (
                        "type.googleapis.com/"
                        "google.ai.generativelanguage.v1main"
                        ".GenerateContentBatchOutput"
                    )
                },
            },
            dialect=dialect,
        )

        assert job == {
            "id": "12345",
            "state": "completed",
            "mode": "native",
            "created_at": 1796115600,
        }

    def test_a_gemini_state_gemini_does_not_publish_is_refused(self) -> None:
        with pytest.raises(ValueError, match="JOB_STATE_PAUSED"):
            job_from_provider(
                "google_generate",
                {"name": "batches/1", "state": "JOB_STATE_PAUSED"},
            )

    def test_a_format_without_a_batch_surface_is_refused(self) -> None:
        with pytest.raises(UnsupportedBatchFormat):
            job_from_provider("google_interactions", {"id": "x", "status": "y"})

    def test_a_missing_id_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no id"):
            job_from_provider("chat_completions", {"status": "completed"})
        with pytest.raises(ValueError, match="no id"):
            job_from_provider("messages", {"processing_status": "ended"})
        with pytest.raises(ValueError, match="no name"):
            job_from_provider("google_generate", {"state": "JOB_STATE_RUNNING"})
