"""Measured error spellings: a body's code or text, mapped to a class.

A status alone cannot always say what is at fault — a 403 may mean "this
model is not enabled for your key" or "this account has no subscription" —
so the body decides.  This module holds that measured knowledge as data, in
two shapes:

* :data:`CATALOGUE` — ``(vendor family, machine-readable code) -> class``.
  The lookup treats every family the same way, and a family with no row is
  simply unlisted.  It is empty today: no code-carrying capture has been
  taken since the table was introduced.
* :data:`BODY_RULES` — ``pattern -> class``, matched against the
  JSON-serialized error body.  This is the shape for a vendor whose refusal
  carries no code unique to its cause (an OpenCode Go ``permission_error``
  reads like any other permission error), and it is how a ``403`` is
  classified today (#1951).

Rules for both tables:

* A row exists only because a capture was taken.  It carries the date and the
  raw body, so a later reader can check the claim instead of trusting it.
* No class is inferred from a status or a vendor's reputation.  Do not add a
  row from documentation alone.
* An unlisted code or body is ``unknown``, which means pass through unchanged.
  That is the safe default: a wrong guess demotes a healthy account.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_rosetta.api import ErrorClassRule

from .classes import ErrorClass


@dataclass(frozen=True)
class CatalogueRow:
    """One measured spelling and the class it demonstrated.

    Attributes:
        family: The vendor or wire format the capture came from, as the shim
            or format names it (``"opencode_go"``, ``"chat_completions"``).
        code: The machine-readable code the body carries — the value
            :func:`error_codes.matching.extract_error_code` reads.
        error_class: The class the capture demonstrated.
        captured: The capture date, ISO 8601 (``YYYY-MM-DD``).
        body: The raw error body, verbatim, as the capture recorded it.
        note: What the capture showed beyond the code, when something did.
    """

    family: str
    code: str
    error_class: ErrorClass
    captured: str
    body: str
    note: str = ""


#: Every measured ``(family, code)`` row.  Rows are keyed below; the tuple
#: keeps the ordering a reader sees, which is the order they were measured.
CATALOGUE: tuple[CatalogueRow, ...] = ()

_ROWS: dict[tuple[str, str], CatalogueRow] = {
    (row.family, row.code): row for row in CATALOGUE
}


@dataclass(frozen=True)
class CapturedRule:
    """One measured body spelling, the class it assigns, and its evidence.

    Attributes:
        rule: The pattern and the class it assigns.
        captured: The day the raw body below was captured (ISO 8601).
        sample: The raw error body, verbatim.
    """

    rule: ErrorClassRule
    captured: str
    sample: str


#: The built-in body rules, tried after the shim's own ``error_class_rules``.
#: Each row is one measured capture; the sample is what the pattern must match.
BODY_RULES: tuple[CapturedRule, ...] = (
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


def row(family: str, code: str) -> CatalogueRow | None:
    """Return the measured row for *family*'s *code*, or ``None``.

    Args:
        family: The vendor or wire format, as :class:`CatalogueRow` spells it.
        code: The body's machine-readable code.

    Returns:
        The measured row when one exists, else ``None``.
    """
    return _ROWS.get((family, code))


def lookup(family: str, code: str | None) -> ErrorClass:
    """Return the class *family*'s *code* was measured to carry.

    Args:
        family: The vendor or wire format.
        code: The body's machine-readable code, or ``None`` when the body
            named none.

    Returns:
        The measured class, or ``ErrorClass.UNKNOWN`` when the pair is not in
        the table — which means the caller passes the upstream's answer
        through unchanged.
    """
    if code is None:
        return ErrorClass.UNKNOWN
    found = _ROWS.get((family, code))
    return found.error_class if found is not None else ErrorClass.UNKNOWN


__all__ = [
    "BODY_RULES",
    "CATALOGUE",
    "CapturedRule",
    "CatalogueRow",
    "lookup",
    "row",
]
