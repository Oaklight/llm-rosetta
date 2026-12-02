"""Which 403 spellings name the account, and which the request.

The status alone cannot tell the two apart: a provider refusing a key that
cannot pay and a provider refusing an operation that key may not perform both
answer ``403``.  The body carries the vendor's own word for it, so this module
is a table of those words — ``pattern`` plus ``class``, matched against the
JSON-serialized error body.  Each row keeps the day it was captured and the
raw body it was captured from beside it; a spelling that was not captured is
deliberately absent, and an unlisted body stays undecided.

Data, not branches: every vendor difference is one more row, and this module
is small enough to move verbatim into the gateway's error-code catalogue.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from llm_rosetta.api import ErrorClassRule

#: Statuses whose meaning the body decides.  The status says "refused"; only
#: the vendor's own word in the body says whose state caused it.
BODY_DECIDED_STATUSES = frozenset({403})


@dataclass(frozen=True)
class CapturedRule:
    """One measured 403 spelling and the evidence it came from.

    Attributes:
        rule: The pattern and the class it assigns.
        captured: The day the raw body below was captured (ISO 8601).
        sample: The raw error body, verbatim.
    """

    rule: ErrorClassRule
    captured: str
    sample: str


#: The built-in fallback, tried after the shim's own rules.
CATALOGUE: tuple[CapturedRule, ...] = (
    CapturedRule(
        rule=ErrorClassRule(
            pattern="An active OpenCode Go subscription is required",
            error_class="credential",
        ),
        captured="2026-12-01",
        sample=(
            '{"error": {"type": "permission_error", "message": "An active '
            'OpenCode Go subscription is required to use OpenCode Go models."}}'
        ),
    ),
    CapturedRule(
        rule=ErrorClassRule(
            pattern="insufficient permissions for this operation",
            error_class="credential",
        ),
        captured="2026-12-01",
        sample=(
            '{"error": "You have insufficient permissions for this operation. '
            'Missing scopes: api.management.read."}'
        ),
    ),
    CapturedRule(
        rule=ErrorClassRule(
            pattern=r'"reason"\s*:\s*"USER_PROJECT_DENIED"',
            error_class="credential",
        ),
        captured="2026-12-01",
        sample=(
            '{"error": {"code": 403, "message": "Caller does not have required '
            'permission to use project x.", "status": "PERMISSION_DENIED", '
            '"details": [{"@type": '
            '"type.googleapis.com/google.rpc.ErrorInfo", "reason": '
            '"USER_PROJECT_DENIED"}]}}'
        ),
    ),
    CapturedRule(
        rule=ErrorClassRule(
            pattern=r'"reason"\s*:\s*"CONSUMER_INVALID"',
            error_class="credential",
        ),
        captured="2026-12-01",
        sample=(
            '{"error": {"code": 403, "message": "Permission denied on resource '
            'project p.", "status": "PERMISSION_DENIED", "details": [{"@type": '
            '"type.googleapis.com/google.rpc.ErrorInfo", "reason": '
            '"CONSUMER_INVALID"}]}}'
        ),
    ),
)


def serialized_error_body(error_text: str) -> str:
    """The body in the form the rules match: JSON when it parses, else text."""
    try:
        return json.dumps(json.loads(error_text))
    except (TypeError, ValueError):
        return error_text


def match_error_class(
    status_code: int,
    error_text: str,
    declared: tuple[ErrorClassRule, ...] = (),
) -> ErrorClassRule | None:
    """Return the first rule that speaks for the body, or ``None``.

    The shim's own rules are tried first, so a vendor-specific spelling wins
    over the built-in fallback; the fallback then covers vendors whose shim
    has not declared the rule yet.

    Args:
        status_code: The upstream's HTTP status.  A status outside
            :data:`BODY_DECIDED_STATUSES` never reaches the rules.
        error_text: The upstream's error body, as text.
        declared: Rules the shim declared next to its ``soft_error_patterns``.

    Returns:
        The matching rule, or ``None`` when the status is not body-decided
        or the body is not a captured spelling — the caller must then keep
        the upstream's answer.
    """
    if status_code not in BODY_DECIDED_STATUSES:
        return None
    rules = (*declared, *(row.rule for row in CATALOGUE))
    if not rules:
        return None
    text = serialized_error_body(error_text)
    for rule in rules:
        if rule.compiled.search(text):
            return rule
    return None
