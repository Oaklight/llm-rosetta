"""The intrinsic catalogue: one row per (kind, format) wire binding."""

from __future__ import annotations

import pytest

from llm_rosetta.converters.base.tools.intrinsic_catalogue import (
    CATALOGUE,
    FORMATS,
    NATIVE_CARRIER,
    IntrinsicCatalogue,
    IntrinsicRow,
)


def test_every_row_names_a_known_format_and_kind():
    for fmt in FORMATS:
        for kind, row in CATALOGUE.rows(fmt).items():
            assert row.fmt == fmt
            assert row.kind == kind


def test_kind_of_reads_declarations_calls_and_results():
    assert CATALOGUE.kind_of("open_responses", "web_search_call") == "web_search"
    assert CATALOGUE.kind_of("messages", "bash_code_execution") == "code_execution"
    assert CATALOGUE.kind_of("google_generate", "codeExecution") == "code_execution"
    assert (
        CATALOGUE.kind_of("google_interactions", "code_execution_result")
        == "code_execution"
    )
    assert CATALOGUE.kind_of("messages", "not-a-tool") is None


@pytest.mark.parametrize(
    ("fmt", "kind"),
    [
        ("open_responses", "web_search"),
        ("open_responses", "code_interpreter"),
        ("open_responses", "image_generation"),
        ("messages", "web_search"),
        ("messages", "code_execution"),
        ("google_generate", "code_execution"),
        ("google_generate", "google_search"),
        ("google_generate", "url_context"),
        ("google_generate", "google_maps"),
        ("google_interactions", "file_search"),
    ],
)
def test_a_known_binding_resolves(fmt, kind):
    assert CATALOGUE.row(fmt, kind) is not None


def test_code_execution_translates_on_every_dialect_that_holds_it():
    for fmt in ("messages", "google_generate", "google_interactions"):
        row = CATALOGUE.row(fmt, "code_execution")
        assert row is not None
        assert row.cross_call and row.cross_result


def test_web_search_never_translates_history():
    # Measured 2026-12-01: OpenAI Responses needs the vendor's own reasoning
    # item beside the call, and Messages needs the call's paired result, whose
    # every entry requires ``encrypted_content``.  A foreign history has
    # neither, so neither side crosses.
    for fmt in ("open_responses", "messages"):
        row = CATALOGUE.row(fmt, "web_search")
        assert row is not None
        assert row.cross_call is False
        assert row.cross_result is False


def test_the_measured_cross_format_rows_match_their_probe():
    # Measured 2026-12-01 against the Interactions API (call-only history 200)
    # and api.anthropic.com (synthesized ``web_fetch_result`` pair 200).
    google_search = CATALOGUE.row("google_interactions", "google_search")
    assert google_search is not None
    assert google_search.cross_call and not google_search.cross_result
    google_maps = CATALOGUE.row("google_interactions", "google_maps")
    assert google_maps is not None
    assert google_maps.cross_call and not google_maps.cross_result
    url_context = CATALOGUE.row("google_interactions", "url_context")
    assert url_context is not None
    assert url_context.cross_call and url_context.cross_result
    web_fetch = CATALOGUE.row("messages", "web_fetch")
    assert web_fetch is not None
    assert web_fetch.cross_call and web_fetch.cross_result


def test_the_rejected_retrieval_declaration_has_no_row():
    # Measured 2026-12-01: the Interactions API rejects ``retrieval`` (it is
    # allowed only on the Gemini Enterprise Agent Platform), so no step exists
    # that a row could describe.
    assert CATALOGUE.row("google_interactions", "retrieval") is None
    assert "retrieval" not in CATALOGUE.rows("google_interactions")


def test_a_same_format_only_row_is_marked_both_ways():
    row = CATALOGUE.row("google_generate", "google_search")
    assert row is not None
    assert row.cross_call is False and row.cross_result is False


def test_web_search_has_no_separate_result_item_in_open_responses():
    row = CATALOGUE.row("open_responses", "web_search")
    assert row is not None
    assert row.result_on_call is True
    assert row.result_type is None


def test_messages_requires_a_paired_result():
    row = CATALOGUE.row("messages", "web_search")
    assert row is not None and row.requires_result is True


def test_renderable_follows_the_leg():
    # Response leg writes every call item natively.
    assert CATALOGUE.renderable("open_responses", "shell", leg="response")
    # History has no verified replay shape.
    assert not CATALOGUE.renderable("open_responses", "shell", leg="history")


def test_renderable_reads_a_history_requirement():
    assert not CATALOGUE.renderable(
        "open_responses", "code_interpreter", leg="history", fields={}
    )
    assert CATALOGUE.renderable(
        "open_responses",
        "code_interpreter",
        leg="history",
        fields={"container_id": "cnt_1"},
    )


def test_renderable_reads_the_complete_results_requirement():
    assert not CATALOGUE.renderable(
        "open_responses",
        "file_search",
        leg="history",
        fields={"queries": ["q"]},
    )
    assert CATALOGUE.renderable(
        "open_responses",
        "file_search",
        leg="history",
        fields={"queries": ["q"], "results": [{"filename": "a.txt"}]},
    )


def test_a_declaration_only_row_writes_no_call():
    assert not CATALOGUE.renderable("open_responses", "image_generation")
    assert not CATALOGUE.renderable("google_generate", "google_search")


@pytest.mark.parametrize("kind", ["url_context", "google_maps"])
def test_google_generate_context_rows_are_declaration_only(kind):
    row = CATALOGUE.row("google_generate", kind)
    assert row is not None
    assert row.declaration == {kind: {}}
    assert not row.cross_call and not row.cross_result
    assert not CATALOGUE.renderable("google_generate", kind)


def test_an_unknown_pair_is_not_renderable():
    assert not CATALOGUE.renderable("messages", "code_interpreter")


def test_extras_and_opaque_are_named_fields_never_a_generic_pocket():
    for fmt in FORMATS:
        for row in CATALOGUE.rows(fmt).values():
            assert NATIVE_CARRIER not in row.extras
            assert NATIVE_CARRIER not in row.opaque


def test_a_fixture_row_can_be_added_without_touching_the_global_table():
    local = IntrinsicCatalogue()
    local.add(IntrinsicRow(kind="k", fmt="messages", call_type="server_tool_use"))
    assert local.row("messages", "k") is not None
    assert CATALOGUE.row("messages", "k") is None
