"""Envelope parsing: the bridge's defensive mirror of the server rules."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_rosetta_gateway.resource_bridge.envelope import EnvelopeError, parse_request

_MESSAGE_ID = "01a00000-0000-7000-8000-000000000001"
_REPLY = "dm:hub-1:requester-1:requester-sess"


def _message(**overrides):
    metadata = {
        "kind": "resource.request",
        "schema_version": 1,
        "job_id": "job-1",
        "requester": "requester-1",
        "resource": "tool",
        "status": "requested",
        "reply_to": _REPLY,
        "params": {"x": 1},
    }
    metadata.update(overrides.pop("metadata", {}))
    values = {
        "id": _MESSAGE_ID,
        "channel": "resources",
        "sender": "requester-1",
        "metadata": metadata,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_request_is_parsed() -> None:
    envelope = parse_request(_message(), hub_user="hub-1")

    assert envelope.message_id == _MESSAGE_ID
    assert envelope.requester == "requester-1"
    assert envelope.job_id == "job-1"
    assert envelope.resource == "tool"
    assert envelope.status == "requested"
    assert envelope.reply_to == _REPLY
    assert envelope.params == {"x": 1}
    assert envelope.params_ref is None
    assert envelope.deadline_at is None


def test_params_ref_and_deadline_are_carried() -> None:
    envelope = parse_request(
        _message(
            metadata={
                "params": None,
                "params_ref": "artifact:params",
            }
        ),
        hub_user="hub-1",
    )

    assert envelope.params is None
    assert envelope.params_ref == "artifact:params"


def test_deadline_is_read_from_params() -> None:
    envelope = parse_request(
        _message(metadata={"params": {"deadline_at": "2026-12-05T00:00:00Z"}}),
        hub_user="hub-1",
    )

    assert envelope.deadline_at == "2026-12-05T00:00:00Z"


def test_cancel_may_omit_reply_to() -> None:
    envelope = parse_request(
        _message(metadata={"status": "cancel", "reply_to": None, "params": None}),
        hub_user="hub-1",
    )

    assert envelope.status == "cancel"
    assert envelope.reply_to is None


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"kind": "resource.result"}, "kind"),
        ({"schema_version": 2}, "schema_version"),
        ({"requester": "someone-else"}, "requester"),
        ({"job_id": "bad id"}, "job_id"),
        ({"resource": "gpu"}, "resource"),
        ({"status": "running"}, "status"),
        ({"params": None}, "params"),
        ({"reply_to": "dm:other-hub:requester-1:requester-sess"}, "not this bridge"),
        ({"reply_to": None}, "reply_to"),
        ({"status": "cancel", "params": {"x": 1}}, "forbids params"),
    ],
)
def test_invalid_requests_are_rejected(overrides, fragment) -> None:
    with pytest.raises(EnvelopeError, match=fragment):
        parse_request(_message(metadata=overrides), hub_user="hub-1")


def test_sender_must_match_requester() -> None:
    with pytest.raises(EnvelopeError, match="sender"):
        parse_request(_message(sender="requester-2"), hub_user="hub-1")
