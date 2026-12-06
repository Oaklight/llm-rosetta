"""The ``resource.request`` envelope the bridge consumes.

The server is the authority for envelope validation.  The bridge still parses
each request defensively for two reasons: it runs against older servers in a
mixed-version fleet, and it must decide whether a malformed message is worth a
reply or should be skipped.  The rules here mirror
``mansio.operations.validation`` so a request that reaches the bridge is the
subset of requests the bridge can answer.

Only the standard library is imported: the bridge core must stay importable
when ``mansio-client`` is not installed, so a deployment without the optional
dependency can still load this module and report the install hint cleanly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

KIND_REQUEST = "resource.request"
SCHEMA_VERSION = 1
RESOURCES = frozenset({"tool", "board", "hpc"})
REQUEST_STATUSES = frozenset({"requested", "cancel"})

JOB_ID_MAX_CHARS = 128
CORRELATION_MAX_CHARS = 128
BOUNDED_STRING_MAX_BYTES = 8192

_JOB_ID_RE = re.compile(rf"^[A-Za-z0-9._-]{{1,{JOB_ID_MAX_CHARS}}}\Z")
_MESSAGE_ID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z"
)
_USER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class EnvelopeError(ValueError):
    """A message is not a request the bridge can act on."""


@dataclass(frozen=True, slots=True)
class RequestEnvelope:
    """One parsed ``resource.request``."""

    message_id: str
    channel: str
    sender: str
    requester: str
    job_id: str
    resource: str
    status: str
    reply_to: str | None
    params: dict[str, Any] | None
    params_ref: str | None
    correlation: str | None
    deadline_at: str | None


def _bounded_string(field: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EnvelopeError(f"{field} must be a non-empty string")
    if len(value.encode("utf-8")) > BOUNDED_STRING_MAX_BYTES:
        raise EnvelopeError(
            f"{field} exceeds the {BOUNDED_STRING_MAX_BYTES}-byte limit"
        )
    return value


def _directed_dm(value: object, *, hub_user: str, requester: str) -> str:
    """Validate the ``dm:<hub>:<requester>:<session>`` participant rule."""
    if not isinstance(value, str):
        raise EnvelopeError("reply_to must be a directed DM channel")
    parts = value.split(":")
    if len(parts) != 4 or parts[0] != "dm":
        raise EnvelopeError("reply_to must be a directed DM channel")
    _, first, second, session = parts
    if not _USER_ID_RE.fullmatch(first) or not _USER_ID_RE.fullmatch(second):
        raise EnvelopeError("reply_to must name two valid users")
    if _SESSION_ID_RE.fullmatch(session) is None:
        raise EnvelopeError("reply_to must name a valid session")
    if first != hub_user:
        raise EnvelopeError(
            f"reply_to targets hub {first!r}, not this bridge ({hub_user!r})"
        )
    if second != requester:
        raise EnvelopeError("reply_to must target the requester")
    return value


def _require_metadata(message: Any) -> dict[str, Any]:
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict):
        raise EnvelopeError("message has no metadata object")
    if metadata.get("kind") != KIND_REQUEST:
        raise EnvelopeError(f"metadata.kind is not {KIND_REQUEST!r}")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise EnvelopeError(f"metadata.schema_version must be {SCHEMA_VERSION}")
    return metadata


def _require_message_id(message: Any) -> str:
    message_id = getattr(message, "id", None)
    if not isinstance(message_id, str) or _MESSAGE_ID_RE.fullmatch(message_id) is None:
        raise EnvelopeError("message id must be a UUID")
    return message_id


def _require_sender_and_requester(
    message: Any, metadata: dict[str, Any]
) -> tuple[str, str]:
    sender = getattr(message, "sender", None)
    if not isinstance(sender, str) or _USER_ID_RE.fullmatch(sender) is None:
        raise EnvelopeError("sender must be a valid user id")
    requester = metadata.get("requester")
    if requester != sender:
        raise EnvelopeError("metadata.requester must equal the sender on a request")
    return sender, sender


def _require_job_fields(metadata: dict[str, Any]) -> tuple[str, str, str]:
    job_id = metadata.get("job_id")
    if not isinstance(job_id, str) or _JOB_ID_RE.fullmatch(job_id) is None:
        raise EnvelopeError(
            f"metadata.job_id must be 1-{JOB_ID_MAX_CHARS} characters of [A-Za-z0-9._-]"
        )
    resource = metadata.get("resource")
    if resource not in RESOURCES:
        raise EnvelopeError(
            f"metadata.resource must be one of: {', '.join(sorted(RESOURCES))}"
        )
    status = metadata.get("status")
    if status not in REQUEST_STATUSES:
        raise EnvelopeError(
            f"metadata.status must be one of: {', '.join(sorted(REQUEST_STATUSES))}"
        )
    return job_id, str(resource), str(status)


def _require_params(
    metadata: dict[str, Any], status: str
) -> tuple[dict[str, Any] | None, str | None]:
    params = metadata.get("params")
    params_ref = metadata.get("params_ref")
    if status == "cancel":
        if params is not None or params_ref is not None:
            raise EnvelopeError("a cancel request forbids params and params_ref")
        return None, None
    if params is None and params_ref is None:
        raise EnvelopeError("a requested resource requires params or params_ref")
    if params is not None and params_ref is not None:
        raise EnvelopeError("params and params_ref are mutually exclusive")
    if params is not None and not isinstance(params, dict):
        raise EnvelopeError("params must be a JSON object")
    if params_ref is not None:
        params_ref = _bounded_string("params_ref", params_ref)
    return (params if isinstance(params, dict) else None), (
        params_ref if isinstance(params_ref, str) else None
    )


def _require_reply_to(
    metadata: dict[str, Any], *, status: str, hub_user: str, requester: str
) -> str | None:
    raw_reply = metadata.get("reply_to")
    if raw_reply is None:
        if status == "requested":
            raise EnvelopeError("a requested resource requires reply_to")
        return None
    return _directed_dm(raw_reply, hub_user=hub_user, requester=requester)


def _require_correlation(metadata: dict[str, Any]) -> str | None:
    correlation = metadata.get("correlation")
    if correlation is None:
        return None
    if not isinstance(correlation, str) or not correlation.strip():
        raise EnvelopeError("correlation must be a non-empty string")
    if len(correlation) > CORRELATION_MAX_CHARS:
        raise EnvelopeError(
            f"correlation exceeds the {CORRELATION_MAX_CHARS}-character limit"
        )
    return correlation


def _require_channel(message: Any) -> str:
    channel = getattr(message, "channel", None)
    if not isinstance(channel, str) or not channel:
        raise EnvelopeError("message has no channel")
    return channel


def parse_request(message: Any, *, hub_user: str) -> RequestEnvelope:
    """Parse one message, or raise :class:`EnvelopeError`.

    Args:
        message: A message object with ``id``, ``channel``, ``sender`` and
            ``metadata`` attributes (the shape ``mansio_client`` returns).
        hub_user: This bridge's own user id.  A request whose ``reply_to``
            names another hub is refused instead of being answered to a DM
            the bridge does not own.

    Returns:
        The parsed envelope.

    Raises:
        EnvelopeError: If the message is not a valid ``resource.request`` or
            its participant rule would make the reply unreachable.
    """
    metadata = _require_metadata(message)
    message_id = _require_message_id(message)
    sender, requester = _require_sender_and_requester(message, metadata)
    job_id, resource, status = _require_job_fields(metadata)
    params, params_ref = _require_params(metadata, status)
    reply_to = _require_reply_to(
        metadata, status=status, hub_user=hub_user, requester=requester
    )
    correlation = _require_correlation(metadata)
    channel = _require_channel(message)
    deadline_at = None
    if params is not None:
        raw_deadline = params.get("deadline_at")
        if isinstance(raw_deadline, str) and raw_deadline.strip():
            deadline_at = raw_deadline

    return RequestEnvelope(
        message_id=message_id,
        channel=channel,
        sender=sender,
        requester=requester,
        job_id=job_id,
        resource=resource,
        status=status,
        reply_to=reply_to,
        params=params,
        params_ref=params_ref,
        correlation=correlation,
        deadline_at=deadline_at,
    )
