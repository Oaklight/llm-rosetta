"""The action class of an upstream status.

One question — "what should the route do about this upstream answer?" — used
to be answered by four set literals in ``proxy/errors.py``.  The sets live
here as a table, so a status has one class and one written reason, and the
proxy's decision reads the class instead of testing membership in a literal it
also defined.

The classes are *actions*, not HTTP semantics:

* ``credential`` — the serving account cannot pay for this request.  Demote
  the credential and let another account or provider serve.
* ``transient`` — the provider could not serve *now*.  Fail over; the
  ``capacity`` statuses also count against the lane's cross-request ladder.
* ``request`` — the upstream rejected the body.  Return it, attributing the
  client's own tool list when that is a plausible cause.
* ``gateway`` — the gateway's own fault.  No upstream status carries it: a
  failure this gateway synthesized already knows what it is, and how it is
  worded belongs to :mod:`error_codes.envelopes`.
* ``unknown`` — no class claims it, so the answer passes through unchanged.
  A measured body rule (:mod:`error_codes.catalogue`) may claim it instead.

Every status in the table carries the reason it is there.  A status that is
not listed is ``unknown``; the ``unknown`` rows below are listed because they
look like health signals and are deliberately not treated as any.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ErrorClass(str, Enum):
    """What an upstream status (or a body's error code) means for the route."""

    #: The serving account cannot pay for this request.
    CREDENTIAL = "credential"
    #: The provider could not serve *now*; another may.
    TRANSIENT = "transient"
    #: The upstream rejected the request body itself.
    REQUEST = "request"
    #: The gateway's own fault; no upstream status carries it.
    GATEWAY = "gateway"
    #: No class claims it, so the answer passes through unchanged.
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class StatusRule:
    """One status's class, and why it is that class.

    Attributes:
        status: The HTTP status the row describes.
        error_class: What the route does about it.
        reason: Why the status is in the table, or why it is deliberately
            ``unknown``.  Every row has one.
        capacity: Whether the status counts against the lane's cross-request
            ladder (the provider is down, not merely unlucky).  Only
            ``transient`` rows can be capacity rows.
    """

    status: int
    error_class: ErrorClass
    reason: str
    capacity: bool = False


#: The status table, in status order.  Derived sets below are read off it, so
#: a new status is one row here and nothing else.
STATUS_RULES: tuple[StatusRule, ...] = (
    StatusRule(
        400,
        ErrorClass.REQUEST,
        "the upstream rejected the body; the client's own tool list may be "
        "the cause the hint names",
    ),
    StatusRule(
        401,
        ErrorClass.UNKNOWN,
        "the 401 auth path owns it — refresh, then a session-policy answer, "
        "else pass through; a class here would route around that path",
    ),
    StatusRule(
        402,
        ErrorClass.CREDENTIAL,
        "the serving account cannot pay; a quota probe may explain it and "
        "demote the key",
    ),
    StatusRule(
        403,
        ErrorClass.UNKNOWN,
        "a 403's body decides whether the account or the request is at "
        "fault (#1951); until a measured body rule matches, pass through",
    ),
    StatusRule(
        408,
        ErrorClass.TRANSIENT,
        "a timeout the upstream reported instead of dropping the connection",
    ),
    StatusRule(
        422,
        ErrorClass.REQUEST,
        "the upstream rejected the body; the tool-schema hint attaches here",
    ),
    StatusRule(
        429,
        ErrorClass.CREDENTIAL,
        "the serving account is rate limited; every lane of the provider "
        "shares the key",
    ),
    StatusRule(
        500,
        ErrorClass.TRANSIENT,
        "may be request-specific: fail over for this request, but one must "
        "not take the provider out of rotation on its own",
    ),
    StatusRule(
        501,
        ErrorClass.UNKNOWN,
        "the endpoint is missing or unimplemented: a configuration fault, not capacity",
    ),
    StatusRule(
        502,
        ErrorClass.TRANSIENT,
        "a bad upstream response may be request-specific; same rule as 500",
    ),
    StatusRule(
        503,
        ErrorClass.TRANSIENT,
        "the provider is down",
        capacity=True,
    ),
    StatusRule(
        504,
        ErrorClass.TRANSIENT,
        "an upstream gateway timeout may be request-specific; same rule as 500",
    ),
    StatusRule(
        505,
        ErrorClass.UNKNOWN,
        "HTTP-version negotiation failed: a configuration fault, not capacity",
    ),
    StatusRule(
        506,
        ErrorClass.UNKNOWN,
        "variant negotiation is misconfigured: a configuration fault, not capacity",
    ),
    StatusRule(
        507,
        ErrorClass.UNKNOWN,
        "the upstream is out of storage: a configuration fault, not capacity",
    ),
    StatusRule(
        510,
        ErrorClass.UNKNOWN,
        "extension negotiation failed: a configuration fault, not capacity",
    ),
    StatusRule(
        511,
        ErrorClass.UNKNOWN,
        "network authentication is required: a configuration fault, not capacity",
    ),
    StatusRule(
        520,
        ErrorClass.TRANSIENT,
        "a Cloudflare origin error a proxied vendor surfaces unchanged",
        capacity=True,
    ),
    StatusRule(
        521,
        ErrorClass.TRANSIENT,
        "a Cloudflare origin error a proxied vendor surfaces unchanged",
        capacity=True,
    ),
    StatusRule(
        522,
        ErrorClass.TRANSIENT,
        "a Cloudflare origin error a proxied vendor surfaces unchanged",
        capacity=True,
    ),
    StatusRule(
        523,
        ErrorClass.TRANSIENT,
        "a Cloudflare origin error a proxied vendor surfaces unchanged",
        capacity=True,
    ),
    StatusRule(
        524,
        ErrorClass.TRANSIENT,
        "a Cloudflare origin error a proxied vendor surfaces unchanged",
        capacity=True,
    ),
    StatusRule(
        529,
        ErrorClass.TRANSIENT,
        'Anthropic\'s "overloaded": the provider is at capacity',
        capacity=True,
    ),
)

_BY_STATUS: dict[int, StatusRule] = {rule.status: rule for rule in STATUS_RULES}

_UNLISTED_REASON = (
    "no class claims this status; pass the upstream's answer through unchanged"
)


def status_rule(status: int) -> StatusRule:
    """Return the row for *status*, or an ``unknown`` row when unlisted.

    Args:
        status: The upstream HTTP status.

    Returns:
        The table row, or an ``unknown`` rule that carries *status* as its
        ``status`` and :data:`_UNLISTED_REASON` as its reason.
    """
    rule = _BY_STATUS.get(status)
    if rule is not None:
        return rule
    return StatusRule(status, ErrorClass.UNKNOWN, _UNLISTED_REASON)


def error_class(status: int) -> ErrorClass:
    """Return the action class of *status* (``unknown`` when unlisted)."""
    return status_rule(status).error_class


#: Statuses that mean "not now" rather than "not this request".  The same
#: body may succeed elsewhere, and none says the credential is invalid, so no
#: key is demoted.
TRANSIENT_STATUSES = frozenset(
    rule.status for rule in STATUS_RULES if rule.error_class is ErrorClass.TRANSIENT
)

#: The transient statuses that mean the provider is down, not the request.
#: These count toward the cross-request ladder that blocks a persistently
#: failing provider; 500/502/504 may be request-specific and stay out of it.
CAPACITY_STATUSES = frozenset(rule.status for rule in STATUS_RULES if rule.capacity)

#: Statuses that mean the serving account cannot pay for this request.
REFUSAL_STATUSES = frozenset(
    rule.status for rule in STATUS_RULES if rule.error_class is ErrorClass.CREDENTIAL
)

#: Statuses that reject the request body rather than the request's right to
#: make it.  The tool hints attach only here: a tool list is incidental to an
#: auth, not-found or rate-limit status.
BODY_REJECTION_STATUSES = frozenset(
    rule.status for rule in STATUS_RULES if rule.error_class is ErrorClass.REQUEST
)

#: Statuses whose meaning the body decides.  The status says "refused"; only
#: the vendor's own word in the body says whether the account or the request
#: caused it, so a body rule (:mod:`error_codes.catalogue`) may reassign the
#: class.  Until one matches, the row's own class stands.
BODY_DECIDED_STATUSES = frozenset({403})


__all__ = [
    "BODY_DECIDED_STATUSES",
    "BODY_REJECTION_STATUSES",
    "CAPACITY_STATUSES",
    "ErrorClass",
    "REFUSAL_STATUSES",
    "STATUS_RULES",
    "StatusRule",
    "TRANSIENT_STATUSES",
    "error_class",
    "status_rule",
]
