"""The wire vocabularies have one home, and detection reads it (#2032).

``formats`` is the foundation the converters import, so a vocabulary the
detectors match on cannot live in a converter.  It lives in
:mod:`llm_rosetta.formats.wire_types`; the converters and
:mod:`llm_rosetta.formats.detect` read the same object.

The frozen ``_OLD_*`` sets and :func:`_old_detect` are the pre-#2032 literals
and predicates.  They are a migration oracle, not a second implementation:
the fixture corpus test proves the derived vocabularies return the same
answer as the literals did over every request body in ``tests/fixtures``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.formats import wire_types
from llm_rosetta.formats.detect import detect_format

FIXTURES = Path(__file__).parent / "fixtures"

#: Fixtures that exercise a vocabulary the refactor widened.  They are kept
#: out of the old-vs-new equivalence corpus on purpose: the old literals did
#: not know these types, and the point of the directory is that the derived
#: vocabularies now do.
WIDENED_FIXTURES = FIXTURES / "widened"

# ---------------------------------------------------------------------------
# The pre-#2032 literals, frozen
# ---------------------------------------------------------------------------

_OLD_RESPONSES_ITEM_TYPES = frozenset(
    {
        "message",
        "function_call",
        "function_call_output",
        "mcp_call",
        "mcp_call_output",
        "reasoning",
        "system_event",
        "input_text",
        "output_text",
    }
)
_OLD_ANTHROPIC_CONTENT_TYPES = frozenset(
    {"image", "tool_use", "tool_result", "thinking", "document"}
)
_OLD_INTERACTIONS_STEP_TYPES = frozenset(
    {"user_input", "model_output", "thought", "function_call", "function_result"}
)
_OLD_DECISION_QUESTION_TYPES = frozenset({"noul", "choice", "score"})


def _old_is_decision(body: dict[str, Any]) -> bool:
    if "state" not in body or "questions" not in body:
        return False
    questions = body["questions"]
    if not isinstance(questions, dict) or not questions:
        return False
    first_q = next(iter(questions.values()))
    return (
        isinstance(first_q, dict)
        and first_q.get("type") in _OLD_DECISION_QUESTION_TYPES
    )


def _old_is_google_generate(body: dict[str, Any]) -> bool:
    contents = body.get("contents")
    return (
        isinstance(contents, list)
        and bool(contents)
        and isinstance(contents[0], dict)
        and "parts" in contents[0]
    )


def _old_is_open_responses(body: dict[str, Any]) -> bool:
    items = body.get("input") or body.get("output")
    return (
        isinstance(items, list)
        and bool(items)
        and isinstance(items[0], dict)
        and items[0].get("type") in _OLD_RESPONSES_ITEM_TYPES
    )


def _old_is_google_interactions(body: dict[str, Any]) -> bool:
    inp = body.get("input")
    if inp is None:
        return False
    if isinstance(inp, str):
        return "contents" not in body and "messages" not in body
    if isinstance(inp, list) and inp and isinstance(inp[0], dict):
        ftype = inp[0].get("type", "")
        if ftype in _OLD_INTERACTIONS_STEP_TYPES:
            return True
        if ftype in ("text", "image", "audio", "document", "video"):
            return "contents" not in body and "messages" not in body
    return False


def _old_is_messages(body: dict[str, Any]) -> bool:
    if "system" in body and isinstance(body["system"], (str, list)):
        return True
    if "anthropic_version" in body or "max_tokens_to_sample" in body:
        return True
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    first_message = messages[0]
    if not isinstance(first_message, dict):
        return False
    content = first_message.get("content")
    if not isinstance(content, list) or not content:
        return False
    return any(
        isinstance(part, dict) and part.get("type") in _OLD_ANTHROPIC_CONTENT_TYPES
        for part in content
    )


#: ``(priority, name, predicate)``, the pre-#2032 detection order.
_OLD_DETECTORS = (
    (10, "decision", _old_is_decision),
    (20, "google_generate", _old_is_google_generate),
    (30, "open_responses", _old_is_open_responses),
    (40, "google_interactions", _old_is_google_interactions),
    (50, "messages", _old_is_messages),
    (60, "chat_completions", lambda body: "messages" in body),
)


def _old_detect(body: dict[str, Any]) -> str | None:
    for _, name, predicate in _OLD_DETECTORS:
        if predicate(body):
            return name
    return None


# ---------------------------------------------------------------------------
# The corpus
# ---------------------------------------------------------------------------


def _iter_json(value: Any):
    """Yield every dict (nested included) from a parsed JSON value."""
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _iter_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_json(child)


def _fixture_bodies() -> list[tuple[str, dict[str, Any]]]:
    """Every request-shaped body in ``tests/fixtures``, widened ones aside."""
    bodies: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(FIXTURES.rglob("*.json")):
        if WIDENED_FIXTURES in path.parents:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for body in _iter_json(data):
            if any(key in body for key in ("input", "output", "contents", "messages")):
                bodies.append((str(path.relative_to(FIXTURES)), body))
    return bodies


def test_the_fixture_corpus_is_not_empty():
    assert _fixture_bodies()


def test_detection_is_unchanged_on_the_fixture_corpus():
    """The derived vocabulary answers as the literals did on every fixture."""
    differences = [
        (where, _old_detect(body), detect_format(body))
        for where, body in _fixture_bodies()
        if _old_detect(body) != detect_format(body)
    ]
    assert differences == []


_WIDENED_FIXTURE_CASES = {
    "anthropic_server_tool_use.json": "messages",
    "interactions_google_search_call.json": "google_interactions",
}


@pytest.mark.parametrize(
    ("fixture_name", "expected"),
    sorted(_WIDENED_FIXTURE_CASES.items()),
)
def test_a_widened_type_is_why_the_fixture_detects(fixture_name: str, expected: str):
    """Real-shaped bodies prove the widened types reach the right format."""
    body = json.loads((WIDENED_FIXTURES / fixture_name).read_text(encoding="utf-8"))
    assert detect_format(body) == expected
    # The type was outside the frozen literal set: this is a deliberate gain,
    # not a body the old detector already classified correctly.
    assert _old_detect(body) != expected


def _response_body(item_type: str) -> dict[str, Any]:
    return {"input": [{"type": item_type}]}


def _anthropic_body(block_type: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": [{"type": block_type}]}]}


def _interactions_body(step_type: str) -> dict[str, Any]:
    return {"input": [{"type": step_type}]}


def _decision_body(question_type: str) -> dict[str, Any]:
    return {
        "state": "x",
        "questions": {"q": {"type": question_type, "instructions": "i"}},
    }


def _interactions_detection(step_type: str) -> str | None:
    """The format a bare step-list body is attributed to, or ``None``.

    ``function_call`` is also a Responses item type and Responses is detected
    first; it keeps that attribution.  A type shared by both dialects is left
    out of both detection sets, so neither format may claim it.
    """
    if step_type in wire_types.DETECTION_SHARED_WIRE_TYPES:
        return None
    if step_type in wire_types.RESPONSES_DETECTABLE_ITEM_TYPES:
        return "open_responses"
    return "google_interactions"


#: A regression corpus: every vocabulary member and the format it identifies.
_DETECTION_CASES = [
    *(
        (f"responses:{item_type}", _response_body(item_type), "open_responses")
        for item_type in sorted(wire_types.RESPONSES_DETECTABLE_ITEM_TYPES)
    ),
    (
        "responses:shared-file-search-call-is-not-attributable",
        _response_body("file_search_call"),
        None,
    ),
    *(
        (f"anthropic:{block_type}", _anthropic_body(block_type), "messages")
        for block_type in sorted(wire_types.ANTHROPIC_DETECTABLE_CONTENT_TYPES)
    ),
    (
        "anthropic:text-only-is-not-attributable",
        _anthropic_body("text"),
        "chat_completions",
    ),
    *(
        (
            f"interactions:{step_type}",
            _interactions_body(step_type),
            _interactions_detection(step_type),
        )
        for step_type in sorted(wire_types.INTERACTIONS_STEP_TYPES)
    ),
    *(
        (f"decision:{question_type}", _decision_body(question_type), "decision")
        for question_type in sorted(wire_types.DECISION_QUESTION_TYPES)
    ),
    (
        "chat:plain-messages",
        {"messages": [{"role": "user", "content": "Hi"}]},
        "chat_completions",
    ),
    ("unknown:item", {"input": [{"type": "not_a_wire_type"}]}, None),
    ("unknown:body", {"foo": 1}, None),
]


@pytest.mark.parametrize(
    ("body", "expected"),
    [(body, expected) for _, body, expected in _DETECTION_CASES],
    ids=[case_id for case_id, _, _ in _DETECTION_CASES],
)
def test_detection_regression_corpus(body: dict[str, Any], expected: str | None):
    assert detect_format(body) == expected


# ---------------------------------------------------------------------------
# One source, consumed by the converters
# ---------------------------------------------------------------------------


def test_the_derived_vocabularies_contain_the_old_literals():
    """The move may widen a vocabulary; it may not lose a member."""
    assert _OLD_RESPONSES_ITEM_TYPES <= wire_types.RESPONSES_ITEM_TYPES
    assert _OLD_ANTHROPIC_CONTENT_TYPES <= wire_types.ANTHROPIC_DETECTABLE_CONTENT_TYPES
    assert _OLD_INTERACTIONS_STEP_TYPES <= wire_types.INTERACTIONS_STEP_TYPES
    assert _OLD_DECISION_QUESTION_TYPES <= wire_types.DECISION_QUESTION_TYPES


def test_the_converters_read_the_shared_vocabulary():
    """Each converter uses the same object detection uses, not a copy."""
    from llm_rosetta.converters.decisions import openai as openai_decisions
    from llm_rosetta.converters.decisions import systemone
    from llm_rosetta.converters.llm.google_interactions import mcp_steps
    from llm_rosetta.converters.llm.messages import mcp_blocks
    from llm_rosetta.converters.llm.open_responses.message_ops import (
        OpenResponsesMessageOps,
    )

    assert (
        OpenResponsesMessageOps._TOOL_CALL_TYPES is wire_types.RESPONSES_TOOL_CALL_TYPES
    )
    assert (
        OpenResponsesMessageOps._TOOL_RESULT_TYPES
        is wire_types.RESPONSES_TOOL_RESULT_TYPES
    )
    assert (
        OpenResponsesMessageOps._OPAQUE_ITEM_TYPES
        is wire_types.RESPONSES_OPAQUE_ITEM_TYPES
    )
    assert mcp_blocks.BLOCK_TYPES is wire_types.ANTHROPIC_MCP_BLOCK_TYPES
    assert mcp_steps.STEP_TYPES is wire_types.INTERACTIONS_MCP_STEP_TYPES
    assert systemone._IR_TO_WIRE_TYPE is wire_types.SYSTEMONE_IR_TO_WIRE_TYPE
    assert (
        openai_decisions._IR_TO_WIRE_TYPE is wire_types.OPENAI_DECISIONS_IR_TO_WIRE_TYPE
    )


def test_the_mcp_item_category_matches_the_reader_table():
    """The dispatch set derives from ``READERS``; the category is pinned to it.

    A member without a reader would make the membership test pass and the
    dispatch raise ``KeyError``, so the two must name the same set.
    """
    from llm_rosetta.converters.llm.open_responses import mcp_items

    assert set(mcp_items.READERS) == wire_types.RESPONSES_MCP_ITEM_TYPES
    assert mcp_items.ITEM_TYPES == frozenset(mcp_items.READERS)


def test_the_interaction_server_vocabulary_matches_the_converter_catalogue():
    """The catalogue owns the rows; the foundation set mirrors its projection."""
    from llm_rosetta.converters.llm.google_interactions.tool_ops import (
        SERVER_CALL_TYPES,
        SERVER_RESULT_TYPES,
    )

    assert wire_types.INTERACTIONS_SERVER_CALL_STEP_TYPES == frozenset(
        SERVER_CALL_TYPES
    )
    assert wire_types.INTERACTIONS_SERVER_RESULT_STEP_TYPES == frozenset(
        SERVER_RESULT_TYPES
    )


def test_the_detection_vocabularies_share_only_the_legacy_type():
    """A shared wire spelling cannot be attributed; only ``function_call`` is.

    ``function_call`` predates the split and Responses has always claimed it,
    so detection keeps that answer.  Any other overlap means a shared type was
    added to a detection set by mistake.
    """
    assert (
        wire_types.RESPONSES_DETECTABLE_ITEM_TYPES
        & wire_types.INTERACTIONS_DETECTABLE_STEP_TYPES
        == frozenset({"function_call"})
    )
