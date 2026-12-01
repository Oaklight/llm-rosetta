"""google_interactions' ``code_execution`` call writer now shares its
``command``/``code`` fold with ``google_generate`` (#1862 decision 4);
its own lowercase python/bash-only restriction is unchanged, since that is
this dialect's own wire constraint (verified live), not a property of the
shared shape.

These pin the behaviour exactly as it was before the refactor — a pure move
of the fold, not a behaviour change — plus one case (an explicit non-default
language surviving a ``command`` fold) the shared function newly supports
that the old private helper did not need to.
"""

from __future__ import annotations

from llm_rosetta.ir.model import ToolCallPart
from llm_rosetta.converters.llm.google_interactions.tool_ops import (
    GoogleInteractionsToolOps,
)


def _call(tool_input: dict) -> ToolCallPart:
    return ToolCallPart(
        type="tool_call",
        tool_call_id="c1",
        tool_name="code_execution",
        tool_input=tool_input,
        tool_type="intrinsic",
        intrinsic_kind="code_execution",
    )


def _arguments(tool_input: dict) -> dict:
    step = GoogleInteractionsToolOps.ir_intrinsic_call_to_p(_call(tool_input))
    assert step is not None
    return step["arguments"]


def test_a_canonical_payload_is_returned_unchanged_case_and_all():
    # The fast path: already {"code", "language"} keys only, no restriction
    # applied — matches the old private helper's short-circuit exactly.
    assert _arguments({"code": "print(1)", "language": "PYTHON"}) == {
        "code": "print(1)",
        "language": "PYTHON",
    }


def test_a_command_payload_folds_to_code_with_a_bash_default():
    assert _arguments({"command": "ls -la"}) == {"code": "ls -la", "language": "bash"}


def test_a_code_payload_with_no_language_takes_the_fast_path_unchanged():
    # {"code"} is a subset of the canonical {"code", "language"} keys, so this
    # takes the same short-circuit as the fully-canonical case above: no
    # language key is added.  Pre-existing behaviour, unchanged by the move.
    assert _arguments({"code": "print(1)"}) == {"code": "print(1)"}


def test_an_invalid_language_on_a_command_payload_falls_back_to_bash():
    assert _arguments({"command": "ls", "language": "ruby"}) == {
        "code": "ls",
        "language": "bash",
    }


def test_an_invalid_language_on_an_all_canonical_payload_is_not_restricted():
    # Same short-circuit: {"code", "language"} is canonical-shaped regardless
    # of the language *value*, so the python/bash restriction never runs here
    # — pre-existing (arguably surprising) behaviour, unchanged by the move.
    assert _arguments({"code": "print(1)", "language": "ruby"}) == {
        "code": "print(1)",
        "language": "ruby",
    }


def test_command_wins_language_restriction_is_lowercased():
    assert _arguments({"command": "ls", "language": "BASH"}) == {
        "code": "ls",
        "language": "bash",
    }
