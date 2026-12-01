"""A ``code_execution`` call relayed Anthropic → Google Generate → Google
Interactions keeps its code text the whole way (#1862 decision 4).

Before the fix, the relay through ``google_generate`` silently dropped the
text of an Anthropic ``bash_code_execution`` call (``command``, not ``code``);
this is the practical scenario the shared fold exists for, read and written
with each dialect's own ``tool_ops`` the way the pipeline actually calls them.
"""

from __future__ import annotations

from llm_rosetta.converters.llm.messages.tool_ops import MessagesToolOps
from llm_rosetta.converters.llm.google_generate.tool_ops import GoogleGenerateToolOps
from llm_rosetta.converters.llm.google_interactions.tool_ops import (
    GoogleInteractionsToolOps,
)

_ANTHROPIC_BASH_CALL = {
    "type": "server_tool_use",
    "id": "srvtoolu_1",
    "name": "bash_code_execution",
    "input": {"command": "ls -la"},
}


def test_the_code_survives_the_whole_relay():
    ir_from_messages = MessagesToolOps.p_tool_call_to_ir(_ANTHROPIC_BASH_CALL)
    assert ir_from_messages["intrinsic_kind"] == "code_execution"
    assert ir_from_messages["tool_input"] == {"command": "ls -la"}

    gg_written = GoogleGenerateToolOps.ir_intrinsic_call_to_p(ir_from_messages)
    assert gg_written is not None
    assert gg_written == {"executableCode": {"code": "ls -la", "language": "bash"}}

    ir_from_gg = GoogleGenerateToolOps.p_intrinsic_call_to_ir(gg_written)
    assert ir_from_gg is not None
    assert ir_from_gg["tool_input"] == {"code": "ls -la", "language": "bash"}

    gi_written = GoogleInteractionsToolOps.ir_intrinsic_call_to_p(ir_from_gg)
    assert gi_written is not None
    assert gi_written["arguments"] == {"code": "ls -la", "language": "bash"}
