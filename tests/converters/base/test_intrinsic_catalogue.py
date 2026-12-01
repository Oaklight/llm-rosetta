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
        ("google_interactions", "file_search"),
    ],
)
def test_a_known_binding_resolves(fmt, kind):
    assert CATALOGUE.row(fmt, kind) is not None


def test_code_execution_is_the_only_kind_that_translates_across_formats():
    for fmt in ("messages", "google_generate", "google_interactions"):
        row = CATALOGUE.row(fmt, "code_execution")
        assert row is not None
        assert row.cross_call and row.cross_result


def test_web_search_call_translates_but_its_result_does_not():
    for fmt in ("open_responses", "messages"):
        row = CATALOGUE.row(fmt, "web_search")
        assert row is not None
        assert row.cross_call is True
        assert row.cross_result is False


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
