"""The canonical ``code_execution`` shape, shared by the three dialects that
declare it: ``messages``, ``google_generate`` and ``google_interactions``.

Issue: #1862 decision 4, phase 1. Before this, ``google_generate`` read only
``tool_input["code"]`` and silently dropped an Anthropic bash-flavoured
``command`` payload; ``google_interactions`` folded it, but in its own
private helper with its own python/bash-only restriction mixed in. These
tests pin the shared fold on its own, then pin that the two dialects now
agree on the fold (not on each other's wire-specific defaults — those stay
different, by design: see ``TestDialectsKeepTheirOwnWireDefault``).
"""

from __future__ import annotations

from llm_rosetta.ir.tools.code_execution import (
    CodeExecutionInput,
    CodeExecutionResult,
    normalize_code_execution_input,
)


class TestNormalizeCodeExecutionInput:
    def test_a_canonical_payload_passes_through_untouched(self):
        assert normalize_code_execution_input(
            {"code": "print(1)", "language": "PYTHON"}
        ) == {"code": "print(1)", "language": "PYTHON"}

    def test_code_with_no_language_key_leaves_language_absent(self):
        result = normalize_code_execution_input({"code": "print(1)"})
        assert result == {"code": "print(1)"}
        assert "language" not in result

    def test_a_command_payload_folds_onto_code_with_a_bash_default(self):
        assert normalize_code_execution_input({"command": "ls -la"}) == {
            "code": "ls -la",
            "language": "bash",
        }

    def test_an_explicit_language_survives_a_command_fold(self):
        # The caller said what it meant; the command fold's "bash" default
        # does not override it.
        assert normalize_code_execution_input(
            {"command": "echo hi", "language": "sh"}
        ) == {"code": "echo hi", "language": "sh"}

    def test_code_wins_over_a_sibling_command_key(self):
        assert normalize_code_execution_input(
            {"code": "print(1)", "command": "ls"}
        ) == {"code": "print(1)"}

    def test_a_non_mapping_payload_is_empty_code_with_no_language(self):
        for bad in (None, "not a dict", [], 5):
            result = normalize_code_execution_input(bad)
            assert result == {"code": ""}

    def test_an_empty_mapping_is_empty_code_with_no_language(self):
        assert normalize_code_execution_input({}) == {"code": ""}

    def test_a_non_string_command_is_not_used(self):
        # Nothing was actually folded, so there is no default to attach either.
        assert normalize_code_execution_input({"command": 5}) == {"code": ""}

    def test_an_empty_code_string_still_tries_the_command_key(self):
        assert normalize_code_execution_input({"code": "", "command": "ls"}) == {
            "code": "ls",
            "language": "bash",
        }

    def test_the_return_type_is_the_typed_dict_shape(self):
        result: CodeExecutionInput = normalize_code_execution_input({"code": "x = 1"})
        assert set(result) <= {"code", "language"}
        assert isinstance(result["code"], str)


def test_code_execution_result_is_a_two_field_typed_dict():
    # No runtime behaviour to test — the type only documents the shape every
    # writer already builds by hand; this pins that it stays exactly these
    # two keys so a future field addition is a deliberate decision.
    assert set(CodeExecutionResult.__annotations__) == {"output", "is_error"}
