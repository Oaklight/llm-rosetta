"""A function call's arguments: the parsed object and the raw text.

A function call's arguments arrive as a JSON string on Chat Completions and
Responses, and as an object on Messages and both Google formats.  The IR keeps
``tool_input`` as a dict whatever the source.  A string that is not a JSON
object (a stream cut mid-call, a model that wrote prose, a JSON array) cannot
be a dict, so the failure has one shape on every format:

* ``tool_input`` is ``{}``;
* the call part carries the text as ``raw_arguments``;
* a ``DOWNGRADED`` loss names the tool.

The loss never holds the text: it can carry user data or a secret, and a loss
reaches logs and error dumps.  An empty string is an empty object, not a
failure.

A writer for a string format sends ``raw_arguments`` back as it came, so a
same-family round trip loses nothing.  A writer for an object format has no
place for a string and writes the empty object (:func:`object_arguments`);
a client tool with no required parameter then runs with its defaults.
"""

from __future__ import annotations

import json
from typing import Any

from ...conversion_warnings import DOWNGRADED, report_loss


def parse_tool_arguments(value: Any, *, tool_name: str = "") -> tuple[dict, str | None]:
    """Read a call's arguments into ``(tool_input, raw_arguments)``.

    Args:
        value: The wire value: a JSON string, or an object some format
            already parsed.
        tool_name: The tool, named in the loss.

    Returns:
        The parsed object, and the original text when it could not be read as
        an object (``None`` when it could).
    """
    if isinstance(value, dict):
        return value, None
    if value is None or (isinstance(value, str) and not value.strip()):
        return {}, None
    if isinstance(value, str):
        raw = value
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            parsed = None
        else:
            if isinstance(parsed, dict):
                return parsed, None
    else:
        # Parsed by the wire format, but not an object (a list, a scalar).
        raw = json.dumps(value, default=str)
    report_loss(
        f"The arguments of tool call {tool_name!r} are not a JSON object; "
        "the call carries an empty object and keeps the text as raw_arguments",
        code=DOWNGRADED,
        subject=tool_name,
    )
    return {}, raw


def with_raw_arguments(part: Any, raw: str | None) -> Any:
    """Set ``raw_arguments`` on a call part when there is raw text."""
    if raw is not None:
        part["raw_arguments"] = raw
    return part


def arguments_text(ir_tool_call: Any) -> str:
    """The arguments string for a string format (Chat, Responses)."""
    raw = ir_tool_call.get("raw_arguments")
    if isinstance(raw, str):
        return raw
    tool_input = ir_tool_call.get("tool_input", ir_tool_call.get("arguments", {}))
    return json.dumps(tool_input) if isinstance(tool_input, dict) else str(tool_input)


def object_arguments(ir_tool_call: Any) -> Any:
    """The arguments object for an object format (Messages, Google).

    ``tool_input`` as it is.  When the call carries ``raw_arguments`` the text
    has no place on this wire, so the loss is recorded and the empty object is
    written.
    """
    tool_input = ir_tool_call.get("tool_input", ir_tool_call.get("arguments", {}))
    if ir_tool_call.get("raw_arguments") is not None:
        name = ir_tool_call.get("tool_name") or ir_tool_call.get("name") or ""
        report_loss(
            f"Tool call {name!r} has arguments that were not a JSON object; "
            "this format takes an object, so the call is written with an "
            "empty object",
            code=DOWNGRADED,
            subject=name,
        )
        return {}
    return tool_input
