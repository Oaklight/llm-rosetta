"""The config edit audit records field paths, never the values written."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta_gateway.observability.ops_log import (
    ALL_EVENT_TYPES,
    EVENT_CONFIG_CHANGE,
    SEVERITY_INFO,
    SOURCE_CONFIG,
)
from llm_rosetta_gateway.ops import OpsConfigChange, OpsContext
from llm_rosetta_gateway.ops.config import describe_config_change


def _ctx() -> OpsContext:
    ops_log = MagicMock()
    ops_log.add = AsyncMock()
    return OpsContext(ops_log=ops_log)


def test_the_event_is_registered_and_the_class_exported():
    assert EVENT_CONFIG_CHANGE in ALL_EVENT_TYPES
    assert OpsConfigChange.event_type == EVENT_CONFIG_CHANGE
    assert OpsConfigChange.severity == SEVERITY_INFO
    assert OpsConfigChange.source == SOURCE_CONFIG


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (
            {"providers": {"a": {"base_url": "one"}}},
            {"providers": {"a": {"base_url": "two"}}},
            ("provider", "updated", ["providers.a.base_url"]),
        ),
        (
            {"providers": {"a": {"base_url": "one"}}},
            {"providers": {}},
            ("provider", "removed", ["providers.a"]),
        ),
        (
            {"providers": {}},
            {"providers": {"b": {"base_url": "two"}}},
            ("provider", "added", ["providers.b"]),
        ),
        (
            {"models": {"m": {"enabled": True}}},
            {"models": {"m": {"enabled": False}}},
            ("model", "updated", ["models.m.enabled"]),
        ),
        (
            {"server": {"port": 1}},
            {"server": {"port": 2, "admin_password": "hunter2"}},
            ("server", "updated", ["server.admin_password", "server.port"]),
        ),
        (
            {"providers": {"a": {"api_key": "secret-a"}}},
            {"providers": {"a": {"api_key": "secret-b"}}},
            ("provider", "updated", ["providers.a.api_key"]),
        ),
        (
            {"providers": {"a": {"credential": {"api_key": "secret-a"}}}},
            {"providers": {"a": {"credential": {"api_key": "secret-b"}}}},
            ("provider", "updated", ["providers.a.credential"]),
        ),
        ({"providers": {}}, {"providers": {}}, ("config", "saved", [])),
    ],
)
def test_the_diff_names_paths_but_not_values(before, after, expected):
    assert describe_config_change(before, after) == expected


@pytest.mark.asyncio
async def test_the_op_records_entity_action_and_fields():
    ctx = _ctx()

    await OpsConfigChange(
        ctx,
        entity="provider",
        action="updated",
        changed_fields=["providers.a.base_url", "providers.a.credential"],
    ).execute()

    entry = ctx.ops_log.add.call_args[0][0]
    assert entry.event_type == EVENT_CONFIG_CHANGE
    assert entry.severity == SEVERITY_INFO
    assert entry.source == SOURCE_CONFIG
    assert "provider" in entry.message
    assert "updated" in entry.message
    assert "providers.a.base_url" in entry.message
    assert entry.details == {
        "entity": "provider",
        "action": "updated",
        "changed_fields": ["providers.a.base_url", "providers.a.credential"],
    }
    assert "secret" not in json.dumps(entry.to_dict())
