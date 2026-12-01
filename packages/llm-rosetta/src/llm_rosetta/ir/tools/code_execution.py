"""The canonical ``code_execution`` intrinsic shapes, shared across dialects.

``code_execution`` is the one intrinsic kind three dialects already agree on
at the wire level — ``messages`` (``code_execution_20250522``),
``google_generate`` and ``google_interactions`` all call with
``{"code": ..., "language": ...}`` and answer with plain output text — but the
convention lived only as parallel hand-written code in each dialect's
``tool_ops.py``, with no shared type and no shared fold for a foreign payload.
Anthropic's bash-flavoured server tool (``bash_code_execution``) carries
``command`` instead of ``code``; a call read from it and handed to a dialect
that only reads ``code`` silently dropped the text.  This module gives the
shape a name and the fold a single implementation.

``open_responses`` has no mapping for this kind and none is added here: it
declares no ``code_execution`` server tool at all (#1862 decision 4, phase 1).
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any, TypedDict

if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired


class CodeExecutionInput(TypedDict):
    """The canonical ``code_execution`` call payload.

    ``language`` is absent, not defaulted, when neither the payload nor the
    fold below named one — each dialect's writer applies its own default
    (Google Generate's wire enum defaults to ``"PYTHON"``, Interactions'
    defaults to lowercase ``"python"``/``"bash"``) on top of this value,
    because that default is a property of the wire format, not of the
    canonical shape.
    """

    code: str
    language: NotRequired[str]


class CodeExecutionResult(TypedDict):
    """The canonical ``code_execution`` result: output text and the error flag.

    ``is_error`` mirrors :class:`~llm_rosetta.ir.model.ToolResultPart`'s own
    top-level field — it is never nested in the wire result payload of any of
    the three dialects — bundled here so a caller reads one typed value
    instead of two separate IR reads.
    """

    output: str
    is_error: NotRequired[bool]


def normalize_code_execution_input(fields: Any) -> CodeExecutionInput:
    """Fold a ``code_execution`` call's ``tool_input`` into the canonical shape.

    A payload already shaped ``{"code": ..., "language": ...}`` — what every
    dialect that declares this kind writes — passes through with its values
    untouched, case and all.  A payload shaped like Anthropic's bash-flavoured
    server tool (``{"command": ...}``) folds its text onto ``code``, and
    ``language`` is set to ``"bash"`` only when the payload named no language
    of its own; an explicit language is kept even over a ``command`` payload,
    since the caller said what it meant.

    A kind check is not this function's job: the caller already knows it is
    handling ``code_execution`` (via ``intrinsic_kind_of``), and this fold is
    only valid for that kind's own key vocabulary.

    Args:
        fields: The call's ``tool_input`` (or any mapping shaped like it).
            A non-mapping value (missing tool_input, or one of another shape)
            reads as empty code with no language.

    Returns:
        ``{"code": ...}``, with ``language`` present only when the payload
        named one or the ``command`` fold supplied one.
    """
    if not isinstance(fields, Mapping):
        return {"code": ""}

    result: CodeExecutionInput
    code = fields.get("code")
    if isinstance(code, str) and code:
        result = {"code": code}
    else:
        command = fields.get("command")
        if isinstance(command, str) and command:
            result = {"code": command}
            if not fields.get("language"):
                result["language"] = "bash"
        else:
            # Neither key carried text: nothing to fold, so no default either.
            result = {"code": ""}

    language = fields.get("language")
    if isinstance(language, str) and language:
        result["language"] = language

    return result


__all__ = [
    "CodeExecutionInput",
    "CodeExecutionResult",
    "normalize_code_execution_input",
]
