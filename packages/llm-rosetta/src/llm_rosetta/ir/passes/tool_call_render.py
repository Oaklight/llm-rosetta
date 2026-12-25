"""Render IR tool calls and results as model-family prompt markup (#2060).

This is the request-leg mirror of :mod:`llm_rosetta.ir.passes.tool_call_rescue`.
Some chat-template dialects have no structured tool-call field: the model
writes the call into its text, and a rescue pass reads it back on the response
leg.  When an upstream uses such a dialect, historical assistant tool calls
(and, where the dialect defines markup for them, their tool results) must be
written into the request prompt in the same dialect; otherwise the model sees
a shape it was not trained on.

The pass is opt-in per shim through ``tools.tool_call_renderer``.  It is
deliberately independent of the response-leg ``tools.tool_call_parser`` so a
shim that opted into response rescue is not silently changed on the request
leg.

The transformation is IR-level and copy-on-write: the input IR is never
mutated, and fields that are not rewritten (the tool definitions, the system
instruction, non-tool text, provider metadata) are left exactly as they were.
Historical tool calls are rendered by the dialect renderer after the target
tool-name pass, so the markup names the same tools the request declares.

Dialects and round-trip contract
--------------------------------

Every dialect renders the same declared tools it rescues on the response leg:

- ``hermes``: one ``<tool_call>`` line per call, JSON
  ``{"name": ..., "arguments": {...}}``.  Exact for all JSON argument types.
- ``mistral``: one ``[TOOL_CALLS][...]`` line holding a JSON array of calls.
  Exact for all JSON argument types.
- ``llama3_json``: one ``<|python_tag|>`` JSON line per call.  Exact for all
  JSON argument types.
- ``qwen3_xml``: one ``<tool_call>`` block holding ``<function=NAME>`` and
  ``<parameter=KEY>`` entries.  Parameter values are text-only (the rescue
  parser returns strings), so non-string argument values are stringified and
  are recovered as strings; values containing ``</parameter>`` cannot be
  recovered by the line-isolated parser.
- ``kimi_k2``: one ``<|tool_calls_section_begin|>`` section with one
  ``functions.NAME:INDEX`` line per call.  Exact for all JSON argument types.
- ``xml_invoke``: one ``<function_calls>`` block with ``<invoke name=...>`` and
  ``<parameter name=...>`` entries.  Same text-only limitation as
  ``qwen3_xml``.
- ``json_fence``: one ```` ```json ```` fenced object per call.  Exact for all
  JSON argument types.

Tool results are rendered where the dialect's markup requires a textual result
container: Hermes and Qwen3 XML use ``<tool_response>``, Mistral uses
``[TOOL_RESULTS]``, Kimi K2 uses a ``## Return of NAME`` user turn, and
``xml_invoke`` uses ``<function_results>``.  Llama 3 and JSON-fence templates
consume the ordinary ``role: "tool"`` message (Llama 3's template maps it to
its ``ipython`` header), so their tool results are left untouched.  Rendered
tool results become ``user`` messages at the position of the tool result.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = ["TOOL_CALL_DIALECTS", "render_tool_calls"]

#: The dialect ids this pass accepts, matching ``tools.tool_call_renderer``.
TOOL_CALL_DIALECTS: tuple[str, ...] = (
    "hermes",
    "mistral",
    "llama3_json",
    "qwen3_xml",
    "kimi_k2",
    "xml_invoke",
    "json_fence",
)


def _call_parts(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return a call's name and argument object, normalising missing fields."""
    name = call.get("tool_name")
    if not isinstance(name, str):
        name = "" if name is None else str(name)
    arguments = call.get("tool_input")
    if not isinstance(arguments, dict):
        arguments = {}
    return name, arguments


def _json(value: Any, *, escape: tuple[str, ...] = ()) -> str:
    """Serialise *value* deterministically, optionally escaping marker chars.

    Escaping a character as a JSON unicode escape keeps the value identical
    after ``json.loads`` while preventing a string argument from closing the
    surrounding dialect marker early.
    """
    text = json.dumps(value, ensure_ascii=False)
    for char in escape:
        text = text.replace(char, f"\\u{ord(char):04x}")
    return text


def _text_value(value: Any) -> str:
    """The text form of one XML-dialect parameter value.

    The XML rescue parses parameter values as text, so only strings round-trip
    exactly.  Other JSON values are rendered as their JSON spelling, which is
    the most faithful deterministic representation the markup can carry.
    """
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    return _json(value)


def _result_text(result: Any) -> str:
    """Render a tool result value as prompt text deterministically."""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        pieces: list[str] = []
        for block in result:
            if isinstance(block, str):
                pieces.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                pieces.append(text if isinstance(text, str) else str(text))
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                pieces.append(block["text"])
            else:
                pieces.append(
                    json.dumps(block, ensure_ascii=False, sort_keys=True, default=str)
                )
        return "\n".join(pieces)
    if result is None:
        return ""
    if isinstance(result, (dict, int, float, bool)):
        return json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)
    return str(result)


# ---------------------------------------------------------------------------
# Dialect renderers
# ---------------------------------------------------------------------------


def _render_hermes_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        "<tool_call>"
        + _json({"name": name, "arguments": arguments}, escape=("<",))
        + "</tool_call>"
        for name, arguments in calls
    ]
    return "\n".join(lines)


def _render_mistral_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
    payload = [{"name": name, "arguments": arguments} for name, arguments in calls]
    return "[TOOL_CALLS]" + _json(payload)


def _render_llama3_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        "<|python_tag|>" + _json({"name": name, "arguments": arguments})
        for name, arguments in calls
    ]
    return "\n".join(lines)


def _render_qwen3_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
    lines = ["<tool_call>"]
    for name, arguments in calls:
        lines.append(f"<function={name}>")
        for key, value in arguments.items():
            lines.append(f"<parameter={key}>")
            lines.append(_text_value(value))
            lines.append("</parameter>")
        lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def _render_kimi_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
    lines = ["<|tool_calls_section_begin|>"]
    for index, (name, arguments) in enumerate(calls):
        payload = _json(arguments, escape=("<",))
        lines.append(
            f"<|tool_call_begin|>functions.{name}:{index}"
            f"<|tool_call_argument_begin|>{payload}<|tool_call_end|>"
        )
    lines.append("<|tool_calls_section_end|>")
    return "\n".join(lines)


def _render_xml_invoke_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
    lines = ["<function_calls>"]
    for name, arguments in calls:
        lines.append(f'<invoke name="{name}">')
        for key, value in arguments.items():
            lines.append(f'<parameter name="{key}">')
            lines.append(_text_value(value))
            lines.append("</parameter>")
        lines.append("</invoke>")
    lines.append("</function_calls>")
    return "\n".join(lines)


def _render_json_fence_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
    blocks = [
        "```json\n"
        + _json({"name": name, "arguments": arguments}, escape=("`",))
        + "\n```"
        for name, arguments in calls
    ]
    return "\n".join(blocks)


def _response_result(result: Any, tool_name: str | None, tool_call_id: str) -> str:
    return "<tool_response>\n" + _result_text(result) + "\n</tool_response>"


def _mistral_result(result: Any, tool_name: str | None, tool_call_id: str) -> str:
    body: dict[str, Any] = {
        "content": _result_text(result),
        "tool_call_id": tool_call_id,
    }
    if tool_name:
        body["name"] = tool_name
    return (
        "[TOOL_RESULTS]"
        + json.dumps(body, ensure_ascii=False, sort_keys=True)
        + "[/TOOL_RESULTS]"
    )


def _kimi_result(result: Any, tool_name: str | None, tool_call_id: str) -> str:
    label = tool_name or tool_call_id
    return "## Return of " + label + "\n" + _result_text(result)


def _xml_invoke_result(result: Any, tool_name: str | None, tool_call_id: str) -> str:
    label = tool_name or tool_call_id
    return (
        "<function_results>\n"
        "<result>\n"
        f"<tool_name>{label}</tool_name>\n"
        "<output>\n" + _result_text(result) + "\n</output>\n"
        "</result>\n"
        "</function_results>"
    )


@dataclass(frozen=True)
class _DialectRenderer:
    """How one dialect renders calls and, optionally, their results."""

    render_calls: Callable[[list[tuple[str, dict[str, Any]]]], str]
    render_result: Callable[[Any, str | None, str], str] | None = None


_RENDERERS: dict[str, _DialectRenderer] = {
    "hermes": _DialectRenderer(_render_hermes_calls, _response_result),
    "mistral": _DialectRenderer(_render_mistral_calls, _mistral_result),
    "llama3_json": _DialectRenderer(_render_llama3_calls),
    "qwen3_xml": _DialectRenderer(_render_qwen3_calls, _response_result),
    "kimi_k2": _DialectRenderer(_render_kimi_calls, _kimi_result),
    "xml_invoke": _DialectRenderer(_render_xml_invoke_calls, _xml_invoke_result),
    "json_fence": _DialectRenderer(_render_json_fence_calls),
}


# ---------------------------------------------------------------------------
# IR rewrite
# ---------------------------------------------------------------------------


def _is_part(part: Any, kind: str) -> bool:
    return isinstance(part, dict) and part.get("type") == kind


def _append_block_to_assistant(message: dict[str, Any], block: str) -> dict[str, Any]:
    """Return an assistant message with its tool-call block appended as text.

    The block is attached to the last text part (rather than a new part) so a
    converter that joins text parts with a space cannot insert a space before
    a line-isolated marker.
    """
    content = message.get("content")
    parts = content if isinstance(content, list) else []
    kept = [part for part in parts if not _is_part(part, "tool_call")]
    last_text: int | None = None
    for index, part in enumerate(kept):
        if _is_part(part, "text"):
            last_text = index
    if last_text is None:
        kept.append({"type": "text", "text": block})
    else:
        part = kept[last_text]
        text = part.get("text")
        text = text if isinstance(text, str) else ""
        if not text:
            # Empty last text part: if earlier text exists, the target writer
            # may join the parts with a space.  A leading newline keeps the
            # marker line-isolated whichever way it joins.
            has_earlier_text = any(
                _is_part(earlier, "text") and bool(earlier.get("text"))
                for earlier in kept[:last_text]
            )
            separator = "\n" if has_earlier_text else ""
        else:
            separator = "" if text.endswith("\n") else "\n"
        kept[last_text] = {**part, "text": text + separator + block}
    return {**message, "content": kept}


def _result_message(text: str, source: dict[str, Any]) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "user",
        "content": [{"type": "text", "text": text}],
    }
    if "metadata" in source:
        message["metadata"] = source["metadata"]
    return message


def _tool_result_label(
    part: dict[str, Any], call_names: dict[str, str]
) -> tuple[str, str]:
    raw_id = part.get("tool_call_id")
    call_id = (
        raw_id if isinstance(raw_id, str) else ("" if raw_id is None else str(raw_id))
    )
    name = call_names.get(call_id) if call_id else None
    return call_id, name if isinstance(name, str) else ""


def _render_assistant_message(
    message: dict[str, Any],
    renderer: _DialectRenderer,
    call_names: dict[str, str],
) -> dict[str, Any] | None:
    """Rewrite one assistant message's tool calls, or return ``None``."""
    content = message.get("content")
    parts = content if isinstance(content, list) else []
    calls: list[tuple[str, dict[str, Any]]] = []
    for part in parts:
        if not _is_part(part, "tool_call"):
            continue
        name, arguments = _call_parts(part)
        calls.append((name, arguments))
        call_id = part.get("tool_call_id")
        if isinstance(call_id, str) and call_id:
            call_names[call_id] = name
    if not calls:
        return None
    return _append_block_to_assistant(message, renderer.render_calls(calls))


def _render_tool_message(
    message: dict[str, Any],
    renderer: _DialectRenderer,
    call_names: dict[str, str],
) -> list[dict[str, Any]] | None:
    """Rewrite a tool-role message into rendered result messages, or ``None``."""
    if renderer.render_result is None:
        return None
    content = message.get("content")
    parts = content if isinstance(content, list) else []
    results = [part for part in parts if _is_part(part, "tool_result")]
    if not results:
        return None
    out: list[dict[str, Any]] = []
    for part in results:
        call_id, name = _tool_result_label(part, call_names)
        rendered = renderer.render_result(part.get("result"), name or None, call_id)
        out.append(_result_message(rendered, message))
    return out


def _render_user_tool_results(
    message: dict[str, Any],
    renderer: _DialectRenderer,
    call_names: dict[str, str],
) -> dict[str, Any] | None:
    """Rewrite inline tool-result parts in a user message, or return ``None``."""
    if renderer.render_result is None:
        return None
    content = message.get("content")
    parts = content if isinstance(content, list) else []
    if not any(_is_part(part, "tool_result") for part in parts):
        return None
    rewritten: list[Any] = []
    for part in parts:
        if _is_part(part, "tool_result"):
            call_id, name = _tool_result_label(part, call_names)
            rewritten.append(
                {
                    "type": "text",
                    "text": renderer.render_result(
                        part.get("result"), name or None, call_id
                    ),
                }
            )
        else:
            rewritten.append(part)
    return {**message, "content": rewritten}


def render_tool_calls(ir_request: dict[str, Any], dialect: str) -> dict[str, Any]:
    """Render a request's historical tool calls and results in *dialect*.

    The input request is not mutated.  A new request mapping is returned when
    anything changes; if there is nothing to render, the original mapping is
    returned untouched.

    Args:
        ir_request: The IR request, after target tool-name mapping.
        dialect: One of :data:`TOOL_CALL_DIALECTS`.

    Returns:
        The request with assistant tool calls (and dialect-required tool
        results) rendered as text markup.

    Raises:
        ValueError: If *dialect* is not a known renderer dialect.
    """
    renderer = _RENDERERS.get(dialect)
    if renderer is None:
        raise ValueError(
            f"unknown tool-call renderer dialect {dialect!r}; expected one of "
            + ", ".join(repr(name) for name in TOOL_CALL_DIALECTS)
        )

    messages = ir_request.get("messages")
    if not isinstance(messages, list):
        return ir_request

    call_names: dict[str, str] = {}
    out: list[Any] = []
    changed = False
    for message in messages:
        if not isinstance(message, dict):
            out.append(message)
            continue
        role = message.get("role")
        if role == "assistant":
            rendered_assistant = _render_assistant_message(
                message, renderer, call_names
            )
            if rendered_assistant is None:
                out.append(message)
            else:
                out.append(rendered_assistant)
                changed = True
            continue
        if role == "tool":
            rendered_results = _render_tool_message(message, renderer, call_names)
            if rendered_results is None:
                out.append(message)
            else:
                out.extend(rendered_results)
                changed = True
            continue
        if role == "user":
            rendered_user = _render_user_tool_results(message, renderer, call_names)
            if rendered_user is None:
                out.append(message)
            else:
                out.append(rendered_user)
                changed = True
            continue
        out.append(message)

    if not changed:
        return ir_request
    result = dict(ir_request)
    result["messages"] = out
    return result
