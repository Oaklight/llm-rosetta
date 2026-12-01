"""``messages`` already writes the one reference shape for ``code_execution``
(#1862 decision 4 phase 1): this pins that giving it the typed
``CodeExecutionResult`` read changed nothing about what goes on the wire — a
foreign dialect's plain-string result still becomes Anthropic's
``code_execution_result`` object, byte for byte.
"""

from __future__ import annotations

from llm_rosetta.ir.model import ToolResultPart
from llm_rosetta.converters.llm.messages.tool_ops import MessagesToolOps


def _result(result, is_error: bool = False) -> ToolResultPart:
    part = ToolResultPart(
        type="tool_result",
        tool_call_id="c1",
        result=result,
        tool_type="intrinsic",
        intrinsic_kind="code_execution",
    )
    if is_error:
        part["is_error"] = True
    return part


def test_a_plain_string_result_becomes_the_anthropic_result_object():
    block = MessagesToolOps.ir_server_tool_result_to_p(_result("3\n"))
    assert block is not None
    assert block["content"] == {
        "type": "code_execution_result",
        "stdout": "3\n",
        "stderr": "",
        "return_code": 0,
        "content": [],
    }


def test_a_non_string_non_dict_result_is_json_encoded_as_stdout():
    # A dict result takes the native-passthrough branch below instead (see the
    # next test); a list or other JSON-able value is the one case that is
    # actually coerced through ``json.dumps``.
    block = MessagesToolOps.ir_server_tool_result_to_p(_result([1, 2]))
    assert block is not None
    assert block["content"]["stdout"] == "[1, 2]"


def test_a_dict_result_takes_the_native_passthrough_branch_unchanged():
    # Any dict — not only a well-formed Anthropic object — skips the
    # string/JSON coercion entirely; this is existing behaviour, unchanged by
    # the typed read.
    native = {
        "type": "code_execution_result",
        "stdout": "x",
        "stderr": "",
        "return_code": 1,
    }
    block = MessagesToolOps.ir_server_tool_result_to_p(_result(native))
    assert block is not None
    assert block["content"] == native
