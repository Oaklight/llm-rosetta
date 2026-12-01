"""The cross-format divergence the #1862 inventory found: given the same
Anthropic bash-flavoured ``{"command": ...}`` payload in the IR,
``google_generate`` and ``google_interactions`` used to disagree on whether
the code survived at all. They now agree on the fold; each still applies its
own wire-specific default/restriction on top, which is why they do not agree
on *everything*.
"""

from __future__ import annotations

from llm_rosetta.ir.model import ToolCallPart
from llm_rosetta.converters.llm.google_generate.tool_ops import GoogleGenerateToolOps
from llm_rosetta.converters.llm.google_interactions.tool_ops import (
    GoogleInteractionsToolOps,
)

_COMMAND_PAYLOAD = {"command": "ls -la"}


def _call(tool_input: dict) -> ToolCallPart:
    return ToolCallPart(
        type="tool_call",
        tool_call_id="c1",
        tool_name="code_execution",
        tool_input=tool_input,
        tool_type="intrinsic",
        intrinsic_kind="code_execution",
    )


def test_both_dialects_now_keep_the_code_text():
    gg = GoogleGenerateToolOps.ir_intrinsic_call_to_p(_call(_COMMAND_PAYLOAD))
    gi = GoogleInteractionsToolOps.ir_intrinsic_call_to_p(_call(_COMMAND_PAYLOAD))

    assert gg is not None and gi is not None
    assert gg["executableCode"]["code"] == "ls -la"
    assert gi["arguments"]["code"] == "ls -la"


def test_both_dialects_default_the_language_to_bash_for_a_command_payload():
    gg = GoogleGenerateToolOps.ir_intrinsic_call_to_p(_call(_COMMAND_PAYLOAD))
    gi = GoogleInteractionsToolOps.ir_intrinsic_call_to_p(_call(_COMMAND_PAYLOAD))

    assert gg is not None and gi is not None
    assert gg["executableCode"]["language"] == "bash"
    assert gi["arguments"]["language"] == "bash"


def test_the_dialects_keep_their_own_wire_casing_and_default_for_a_command_fold():
    # Google Generate's wire enum is uppercase and defaults ``executableCode``
    # to "PYTHON" regardless of the fold; Interactions' command fold defaults
    # to lowercase "bash". The shared fold does not paper over either — both
    # are wire facts of each format, not properties of the canonical shape.
    gg = GoogleGenerateToolOps.ir_intrinsic_call_to_p(_call({"code": "print(1)"}))
    gi = GoogleInteractionsToolOps.ir_intrinsic_call_to_p(_call(_COMMAND_PAYLOAD))

    assert gg is not None and gi is not None
    assert gg["executableCode"]["language"] == "PYTHON"
    assert gi["arguments"]["language"] == "bash"
