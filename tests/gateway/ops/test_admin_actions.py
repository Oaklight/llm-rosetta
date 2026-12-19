"""The ops envelope for admin actions that used to change state silently."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta_gateway.observability.ops_log import (
    ALL_EVENT_TYPES,
    EVENT_ADMIN_LOGIN_FAILED,
    EVENT_CAPTURE_CHANGE,
    EVENT_CREDENTIAL_ACCESS,
    EVENT_CREDENTIAL_CHANGE,
    EVENT_JOB_ACTION,
    EVENT_PROFILING_CHANGE,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    SOURCE_ADMIN,
    SOURCE_AUTH,
)
from llm_rosetta_gateway.ops import (
    OpsAdminLoginFailed,
    OpsCaptureChange,
    OpsCredentialAccess,
    OpsCredentialChange,
    OpsCredentialFailure,
    OpsJobAction,
    OpsProfilingChange,
    OpsContext,
)


def _ctx() -> OpsContext:
    log = MagicMock()
    log.add = AsyncMock()
    return OpsContext(ops_log=log)


@pytest.mark.parametrize(
    ("cls", "event", "source", "severity", "kwargs", "details"),
    [
        (
            OpsCredentialChange,
            EVENT_CREDENTIAL_CHANGE,
            SOURCE_AUTH,
            SEVERITY_INFO,
            {"provider": "a", "action": "installed"},
            {"provider": "a", "action": "installed"},
        ),
        (
            OpsCredentialFailure,
            EVENT_CREDENTIAL_CHANGE,
            SOURCE_AUTH,
            SEVERITY_WARNING,
            {"provider": "a", "action": "refresh_failed"},
            {"provider": "a", "action": "refresh_failed"},
        ),
        (
            OpsCredentialAccess,
            EVENT_CREDENTIAL_ACCESS,
            SOURCE_AUTH,
            SEVERITY_WARNING,
            {"provider": "a", "action": "revealed"},
            {"provider": "a", "action": "revealed"},
        ),
        (
            OpsCaptureChange,
            EVENT_CAPTURE_CHANGE,
            SOURCE_ADMIN,
            SEVERITY_INFO,
            {"action": "enabled", "requests": 3},
            {"action": "enabled", "requests": 3},
        ),
        (
            OpsProfilingChange,
            EVENT_PROFILING_CHANGE,
            SOURCE_ADMIN,
            SEVERITY_INFO,
            {"action": "disabled"},
            {"action": "disabled"},
        ),
        (
            OpsJobAction,
            EVENT_JOB_ACTION,
            SOURCE_ADMIN,
            SEVERITY_INFO,
            {"job_id": "j1", "action": "retried"},
            {"job_id": "j1", "action": "retried"},
        ),
        (
            OpsAdminLoginFailed,
            EVENT_ADMIN_LOGIN_FAILED,
            SOURCE_AUTH,
            SEVERITY_WARNING,
            {"reason": "bad_password"},
            {"reason": "bad_password"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_each_admin_action_has_a_registered_event_and_a_safe_row(
    cls, event, source, severity, kwargs, details
):
    assert event in ALL_EVENT_TYPES
    assert cls.event_type == event
    assert cls.source == source
    assert cls.severity == severity
    ctx = _ctx()

    await cls(ctx, **kwargs).execute()

    entry = ctx.ops_log.add.call_args[0][0]
    assert entry.event_type == event
    assert entry.source == source
    assert entry.severity == severity
    assert entry.details == details
    assert "SECRET" not in json.dumps(entry.to_dict())
