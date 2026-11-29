"""The :class:`~llm_rosetta.ir.model.ToolSpec` of a tool definition.

A spec is read off the definition's existing fields, never stored: the
definition's ``type`` is the source, and its ``parameters``, custom
``metadata["format"]`` and ``metadata["_native"]`` are where the spec's body
lives today.  Reading it in one place lets a pass ask "how is this tool called"
without knowing which of the three homes holds the answer.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from ..model import ToolSpec

CUSTOM_TOOL_SYNTH_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": "Free-form text input for the tool.",
        },
    },
    "required": ["input"],
}
"""The JSON Schema a custom tool gets where only JSON arguments exist."""


def _grammar_body(fmt: Any) -> dict[str, Any] | None:
    """``{"syntax", "definition"}`` of a grammar ``format``, flat or nested."""
    if not isinstance(fmt, Mapping) or fmt.get("type") != "grammar":
        return None
    nested = fmt.get("grammar")
    source = nested if isinstance(nested, Mapping) else fmt
    body = {k: source[k] for k in ("syntax", "definition") if source.get(k) is not None}
    return body or None


def tool_spec_of(definition: Mapping[str, Any]) -> ToolSpec:
    """Return the :class:`ToolSpec` a tool definition declares.

    - ``custom`` with a grammar ``format`` is ``grammar`` (``syntax`` and
      ``definition``, whichever shape the format was stored in).
    - ``custom`` without one is ``json_schema`` over its ``parameters``, or the
      synthesized ``{"input": string}`` wrapper when it has none.
    - ``intrinsic`` and ``mcp`` are ``provider_config`` over the stored native
      payload (``{}`` when none was kept).
    - ``function`` is ``json_schema`` over ``parameters``.

    The body is a copy; the definition is not touched.
    """
    kind = definition.get("type")
    metadata = definition.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}

    if kind in ("intrinsic", "mcp"):
        native = metadata.get("_native")
        tool = native.get("tool") if isinstance(native, Mapping) else None
        return {
            "dialect": "provider_config",
            "body": copy.deepcopy(dict(tool)) if isinstance(tool, Mapping) else {},
        }

    if kind == "custom":
        grammar = _grammar_body(metadata.get("format"))
        if grammar is not None:
            return {"dialect": "grammar", "body": copy.deepcopy(grammar)}

    parameters = definition.get("parameters")
    if parameters:
        return {"dialect": "json_schema", "body": copy.deepcopy(dict(parameters))}
    if kind == "custom":
        return {
            "dialect": "json_schema",
            "body": copy.deepcopy(CUSTOM_TOOL_SYNTH_PARAMS),
        }
    return {"dialect": "json_schema", "body": {}}
