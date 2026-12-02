"""Measured error codes: ``(vendor family, error code) -> class``.

A status alone cannot always say what is at fault — a 403 may mean "this
model is not enabled for your key" or "this account has no subscription" —
so the body decides.  The body spellings are vendor data, not gateway logic:
each row below is one measured capture, mapped to the class it demonstrated.
A row is never a branch on a vendor name; the lookup treats every family the
same way, and a family with no row is simply unlisted.

Rules for this table:

* A row exists only because a capture was taken.  It carries the date and the
  raw body, so a later reader can check the claim instead of trusting it.
* No class is inferred from a status or a vendor's reputation.  Do not add a
  row from documentation alone.
* An unlisted code is ``unknown``, which means pass through unchanged.  That
  is the safe default: a wrong guess demotes a healthy account.

#1951 (403 body classification) adds the first rows: its measured OpenCode
capture is the worked example the row shape is built around.
"""

from __future__ import annotations

from dataclasses import dataclass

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


#: Every measured row.  Rows are keyed by ``(family, code)`` below; the tuple
#: keeps the ordering a reader sees, which is the order they were measured.
CATALOGUE: tuple[CatalogueRow, ...] = ()

_ROWS: dict[tuple[str, str], CatalogueRow] = {
    (row.family, row.code): row for row in CATALOGUE
}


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


__all__ = ["CATALOGUE", "CatalogueRow", "lookup", "row"]
