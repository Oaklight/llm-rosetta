"""
LLM-Rosetta - OpenAI Decisions Converter

OpenAI Decisions API (`POST /v1/decisions`, model ``gpt-6-luna``) 的
decision 转换器 / Decision converter for OpenAI's Decisions API.

Maps the IR to OpenAI's wire format:

- ``state``  → ``input``  (string, or user messages with ``input_text`` /
  ``input_image`` parts; a structured record is JSON-stringified)
- ``questions`` (a map) → ``questions`` (an **array** with ``name``)
- ``assertion`` → ``predicate`` (no criteria field; the IR entries are carried
  in a marked, reversible JSON envelope inside ``instructions``)
- ``choice``    → ``choices: [{value, description}]``
- ``score``     → ``levels: [{label, description}]``
- answers (an array keyed by ``name``) → IR answers, incl. ``refusal``
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.converters.base.decision_converter import BaseDecisionConverter
from llm_rosetta.converters.base.helpers.extensions import wire_extensions
from llm_rosetta.formats.wire_types import (
    OPENAI_DECISIONS_IR_TO_WIRE_TYPE as _IR_TO_WIRE_TYPE,
    OPENAI_DECISIONS_WIRE_TO_IR_TYPE as _WIRE_TO_IR_TYPE,
)
from llm_rosetta.ir.model.decision import (
    DecisionUsageInfo,
    IRDecisionRequest,
    IRDecisionResponse,
)

_MARK = "<<<rosetta:assertion>>>"
"""Marks the reversible JSON envelope for a predicate's folded criteria."""

_WIRE_ASSERTION = _IR_TO_WIRE_TYPE["assertion"]


def _image_data_url(part: dict[str, Any]) -> str:
    if "image_url" in part:
        return part["image_url"]
    data = part.get("image_data", {})
    media = data.get("media_type", "image/jpeg")
    return f"data:{media};base64,{data.get('data', '')}"


class OpenAIDecisionsConverter(BaseDecisionConverter):
    """Converter for OpenAI's Decisions API."""

    _CONVERTER_TAG = "openai_decisions"

    # ==================== Request conversion ====================

    def _do_request_to_provider(
        self,
        ir_request: IRDecisionRequest,
        *,
        context: ConversionContext,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "model": ir_request["model"],
            "input": _state_to_input(ir_request["state"], context.warnings),
            "questions": [
                _question_to_wire(name, q, context.warnings)
                for name, q in ir_request["questions"].items()
            ],
        }
        if "provider_extensions" in ir_request:
            result.update(wire_extensions(ir_request, self._CONVERTER_TAG))
        return result

    def _do_request_from_provider(
        self,
        provider_request: dict[str, Any],
        *,
        context: ConversionContext,
    ) -> IRDecisionRequest:
        questions: dict[str, Any] = {}
        for i, q in enumerate(provider_request.get("questions", [])):
            if not isinstance(q, dict):
                context.warnings.append(
                    f"Dropping unsupported question entry: {type(q).__name__}"
                )
                continue
            name = q.get("name") or f"q{i}"
            questions[name] = _question_from_wire(q)
        return {
            "model": provider_request["model"],
            "state": _state_from_input(provider_request.get("input"), context.warnings),
            "questions": questions,
        }

    # ==================== Response conversion ====================

    def _do_response_from_provider(
        self,
        provider_response: dict[str, Any],
        *,
        context: ConversionContext,
    ) -> IRDecisionResponse:
        answers: dict[str, Any] = {}
        for i, a in enumerate(provider_response.get("answers", [])):
            if not isinstance(a, dict):
                context.warnings.append(
                    f"Dropping unsupported answer entry: {type(a).__name__}"
                )
                continue
            name = a.get("name") or f"q{i}"
            answers[name] = _answer_from_wire(a)
        result: IRDecisionResponse = {
            "object": "decision",
            "model": provider_response["model"],
            "answers": answers,
        }
        p_usage = provider_response.get("usage")
        if p_usage:
            result["usage"] = self._build_p_usage_to_ir(p_usage)
        return result

    def _do_response_to_provider(
        self,
        ir_response: IRDecisionResponse,
        *,
        context: ConversionContext,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "model": ir_response["model"],
            "answers": [
                _answer_to_wire(name, a) for name, a in ir_response["answers"].items()
            ],
        }
        if "usage" in ir_response:
            result["usage"] = self._build_ir_usage_to_p(ir_response["usage"])
        return result

    # ==================== Usage conversion ====================

    @staticmethod
    def _build_p_usage_to_ir(p_usage: dict[str, Any]) -> DecisionUsageInfo:
        usage: DecisionUsageInfo = {}
        if "input_tokens" in p_usage:
            usage["input_tokens"] = p_usage["input_tokens"]
        if "output_tokens" in p_usage:
            usage["output_tokens"] = p_usage["output_tokens"]
        return usage

    @staticmethod
    def _build_ir_usage_to_p(ir_usage: DecisionUsageInfo) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if "input_tokens" in ir_usage:
            result["input_tokens"] = ir_usage["input_tokens"]
        if "output_tokens" in ir_usage:
            result["output_tokens"] = ir_usage["output_tokens"]
        return result


# ============================================================================
# State <-> input
# ============================================================================


def _image_to_input(part: dict[str, Any]) -> dict[str, Any]:
    obj: dict[str, Any] = {"type": "input_image", "image_url": _image_data_url(part)}
    if part.get("detail") is not None:
        obj["detail"] = part["detail"]
    return obj


def _state_to_input(state: Any, warnings: list[str]) -> Any:
    """IR state → OpenAI ``input`` (string or user-message array).

    A structured record is JSON-stringified (OpenAI ``input`` rejects a bare
    object).  This direction is lossy: ``_state_from_input`` cannot tell a
    JSON-encoded record back from a plain string, and an ``ImagePart`` given as
    ``image_data`` is normalized to a data-URL ``image_url`` (not restored as
    ``image_data``).  Parts other than text/image are dropped with a warning.
    """
    if isinstance(state, str):
        return state
    if isinstance(state, list):
        parts: list[dict[str, Any]] = []
        for part in state:
            if not isinstance(part, dict):
                warnings.append(
                    f"Dropping unsupported state part: {type(part).__name__}"
                )
            elif part.get("type") == "image":
                parts.append(_image_to_input(part))
            elif part.get("type") == "text":
                parts.append({"type": "input_text", "text": part.get("text", "")})
            else:
                warnings.append(
                    f"Dropping unsupported state part type {part.get('type')!r}"
                )
        return [{"role": "user", "content": parts}]
    # structured record: JSON-stringified (OpenAI input rejects a bare object)
    return json.dumps(state, ensure_ascii=False)


def _state_from_input(input_value: Any, warnings: list[str]) -> Any:
    """OpenAI ``input`` → IR state.

    A string comes back as-is — a JSON-encoded record from ``_state_to_input``
    is *not* decoded back to a dict, since the wire cannot tell them apart.
    Content parts other than ``input_text``/``input_image`` are dropped with a
    warning.
    """
    if isinstance(input_value, str):
        return input_value
    if isinstance(input_value, list):
        parts: list[dict[str, Any]] = []
        for msg in input_value:
            if not isinstance(msg, dict):
                warnings.append(
                    f"Dropping unsupported input message: {type(msg).__name__}"
                )
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts.append({"type": "text", "text": content})
            elif isinstance(content, list):
                for p in content:
                    if not isinstance(p, dict):
                        warnings.append(
                            f"Dropping unsupported input part: {type(p).__name__}"
                        )
                    elif p.get("type") == "input_text":
                        parts.append({"type": "text", "text": p.get("text", "")})
                    elif p.get("type") == "input_image":
                        img: dict[str, Any] = {
                            "type": "image",
                            "image_url": p.get("image_url", ""),
                        }
                        if p.get("detail") is not None:
                            img["detail"] = p["detail"]
                        parts.append(img)
                    else:
                        warnings.append(
                            f"Dropping unsupported input part type {p.get('type')!r}"
                        )
        return parts
    return input_value


# ============================================================================
# Question <-> wire
# ============================================================================


def _encode_assertion(q: Mapping[str, Any], warnings: list[str]) -> str:
    """Fold an assertion's entries into a reversible marked JSON envelope."""
    instructions = q["instructions"]
    criteria = q.get("criteria")
    if criteria is None and isinstance(instructions, str) and _MARK not in instructions:
        return instructions
    warnings.append(
        "Folded assertion criteria into a marked JSON envelope in `instructions` "
        "(OpenAI predicate has no criteria field; not natural language for the vendor)"
    )
    return _MARK + json.dumps(
        {"instructions": instructions, "criteria": criteria}, ensure_ascii=False
    )


def _decode_assertion(text: str) -> dict[str, Any]:
    if isinstance(text, str) and text.startswith(_MARK):
        try:
            payload = json.loads(text[len(_MARK) :])
        except (ValueError, TypeError):
            payload = None
        if isinstance(payload, dict) and "instructions" in payload:
            result: dict[str, Any] = {
                "type": "assertion",
                "instructions": payload["instructions"],
            }
            if payload.get("criteria") is not None:
                result["criteria"] = payload["criteria"]
            return result
    return {"type": "assertion", "instructions": text}


def _with_desc(key: str, value: Any, description: Any) -> dict[str, Any]:
    """Build an OpenAI option object, omitting a null description."""
    option: dict[str, Any] = {key: value}
    if description is not None:
        option["description"] = description
    return option


def _question_to_wire(
    name: str, q: Mapping[str, Any], warnings: list[str]
) -> dict[str, Any]:
    ir_type = q["type"]
    wire: dict[str, Any] = {
        "type": _IR_TO_WIRE_TYPE.get(ir_type, ir_type),
        "name": name,
        "instructions": q.get("instructions"),
    }
    if ir_type == "assertion":
        wire["instructions"] = _encode_assertion(q, warnings)
    elif ir_type == "choice":
        wire["choices"] = [
            _with_desc("value", e["label"], e.get("description")) for e in q["criteria"]
        ]
    elif ir_type == "score":
        wire["levels"] = [
            _with_desc("label", str(e["label"]), e.get("description"))
            for e in q["criteria"]
        ]
    return wire


def _entry(label: Any, description: Any) -> dict[str, Any]:
    """Build an IR entry, omitting a null description."""
    entry: dict[str, Any] = {"label": label}
    if description is not None:
        entry["description"] = description
    return entry


def _question_from_wire(q: dict[str, Any]) -> dict[str, Any]:
    wire_type = q.get("type", "")
    ir_type = _WIRE_TO_IR_TYPE.get(wire_type, wire_type)
    if ir_type == "assertion":
        return _decode_assertion(q["instructions"])
    result: dict[str, Any] = {"type": ir_type, "instructions": q["instructions"]}
    if ir_type == "choice":
        result["criteria"] = [
            _entry(c["value"], c.get("description")) for c in q.get("choices", [])
        ]
    elif ir_type == "score":
        result["criteria"] = [
            _entry(lv["label"], lv.get("description")) for lv in q.get("levels", [])
        ]
    return result


# ============================================================================
# Answer <-> wire
# ============================================================================


def _answer_from_wire(a: dict[str, Any]) -> dict[str, Any]:
    wire_type = a.get("type", "")
    if wire_type == "refusal":
        result: dict[str, Any] = {"type": "refusal"}
        if a.get("reason"):
            result["reason"] = a["reason"]
        return result
    if wire_type == _WIRE_ASSERTION:
        result = {"type": "assertion", "probability": a["probability"]}
        _maybe_set(result, a, "unknown_probability")
        return result
    if wire_type == "choice":
        result = {
            "type": "choice",
            "choice": a["choice"],
            "probabilities": {
                str(p["value"]): p["probability"] for p in a.get("probabilities", [])
            },
        }
        _maybe_set(result, a, "confidence")
        _maybe_set(result, a, "unknown_probability")
        return result
    if wire_type == "score":
        # Order by the wire ordinal so the IR insertion order matches the
        # ordinal position (the response leg carries no question to consult).
        levels = sorted(a.get("probabilities", []), key=lambda p: p.get("value", 0))
        result = {
            "type": "score",
            "score": a["score"],
            "probabilities": {p["label"]: p["probability"] for p in levels},
        }
        _maybe_set(result, a, "confidence")
        _maybe_set(result, a, "unknown_probability")
        return result
    raise ValueError(f"Unknown OpenAI Decisions answer type: {wire_type!r}")


def _answer_to_wire(name: str, a: Mapping[str, Any]) -> dict[str, Any]:
    ir_type = a.get("type", "")
    if ir_type == "assertion":
        result: dict[str, Any] = {
            "type": _WIRE_ASSERTION,
            "name": name,
            "probability": a["probability"],
        }
        _maybe_set(result, a, "unknown_probability")
        return result
    if ir_type == "choice":
        result = {
            "type": "choice",
            "name": name,
            "choice": a["choice"],
            "probabilities": [
                {"value": k, "probability": v} for k, v in a["probabilities"].items()
            ],
        }
        _maybe_set(result, a, "confidence")
        _maybe_set(result, a, "unknown_probability")
        return result
    if ir_type == "score":
        # `value` is the 0-based ordinal placeholder (OpenAI score levels are
        # 0-indexed); the IR answer carries no per-level ordinal to restore.
        result = {
            "type": "score",
            "name": name,
            "score": a["score"],
            "probabilities": [
                {"value": i, "label": k, "probability": v}
                for i, (k, v) in enumerate(a["probabilities"].items())
            ],
        }
        _maybe_set(result, a, "confidence")
        _maybe_set(result, a, "unknown_probability")
        return result
    if ir_type == "refusal":
        result: dict[str, Any] = {"type": "refusal", "name": name}
        if a.get("reason"):
            result["reason"] = a["reason"]
        return result
    raise ValueError(f"Unknown decision answer type: {ir_type!r}")


def _maybe_set(target: dict[str, Any], source: Mapping[str, Any], key: str) -> None:
    if source.get(key) is not None:
        target[key] = source[key]
