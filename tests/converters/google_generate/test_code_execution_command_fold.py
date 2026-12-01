"""google_generate's ``code_execution`` call writer folds a ``command``
payload the way ``google_interactions`` already did (#1862 decision 4).

Before this, ``GoogleGenerateToolOps.ir_intrinsic_call_to_p`` read only
``tool_input["code"]``: a call read from Anthropic's bash-flavoured
``bash_code_execution`` server tool (``tool_input == {"command": "ls"}``) came
back as ``{"code": "", "language": "PYTHON"}`` — the text silently dropped.
"""

from __future__ import annotations

from llm_rosetta.ir.model import ToolCallPart
from llm_rosetta.converters.llm.google_generate.tool_ops import GoogleGenerateToolOps


def _call(tool_input: dict) -> ToolCallPart:
    return ToolCallPart(
        type="tool_call",
        tool_call_id="c1",
        tool_name="code_execution",
        tool_input=tool_input,
        tool_type="intrinsic",
        intrinsic_kind="code_execution",
    )


def test_a_command_payload_is_folded_instead_of_dropped():
    written = GoogleGenerateToolOps.ir_intrinsic_call_to_p(_call({"command": "ls -la"}))
    assert written == {"executableCode": {"code": "ls -la", "language": "bash"}}


def test_a_plain_code_payload_is_unchanged():
    written = GoogleGenerateToolOps.ir_intrinsic_call_to_p(
        _call({"code": "print(1)", "language": "PYTHON"})
    )
    assert written == {"executableCode": {"code": "print(1)", "language": "PYTHON"}}


def test_code_with_no_language_still_defaults_to_the_wire_enum_default():
    # The fold itself leaves ``language`` absent; this dialect's own default
    # ("PYTHON", its wire enum spelling) is applied on top, unchanged.
    written = GoogleGenerateToolOps.ir_intrinsic_call_to_p(_call({"code": "print(1)"}))
    assert written == {"executableCode": {"code": "print(1)", "language": "PYTHON"}}


def test_an_explicit_language_survives_a_command_fold():
    written = GoogleGenerateToolOps.ir_intrinsic_call_to_p(
        _call({"command": "echo hi", "language": "sh"})
    )
    assert written == {"executableCode": {"code": "echo hi", "language": "sh"}}
