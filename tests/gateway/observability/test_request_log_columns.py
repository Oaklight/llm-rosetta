"""The request-log columns are spelled once.

``_LOG_COLUMNS`` drives the ``INSERT``, the ``SELECT`` and the row-to-dict
read; ``RequestLogEntry`` is the write-side record.  These tests fail when the
table, the list and the record stop agreeing, and pin the per-column rules the
single mapping keeps (what is required, what is coerced, what a read omits).
"""

from __future__ import annotations

import sqlite3
from dataclasses import fields
from typing import Any

import pytest

from llm_rosetta.contracts.usage import DEFAULT_MODEL_TYPE
from llm_rosetta_gateway.observability import PersistenceManager, RequestLogEntry
from llm_rosetta_gateway.observability import request_log as entry_log
from llm_rosetta_gateway.observability.persistence import request_log as columns


@pytest.fixture()
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), backup=False)
    yield manager
    await manager.close()


def _entry(**extra) -> RequestLogEntry:
    base: dict[str, Any] = dict(
        id="e1",
        timestamp="2026-01-01T00:00:00+00:00",
        model="m",
        source_provider="s",
        target_provider="t",
        is_stream=False,
        status_code=200,
        duration_ms=1.0,
    )
    base.update(extra)
    return RequestLogEntry(**base)


class TestOneList:
    async def test_the_table_has_exactly_the_listed_columns(self, tmp_path, pm):
        con = sqlite3.connect(str(pm.db_path))
        try:
            table = [r[1] for r in con.execute("PRAGMA table_info(request_log)")]
        finally:
            con.close()
        assert set(table) == set(columns._LOG_COLUMNS)
        assert len(columns._LOG_COLUMNS) == len(set(columns._LOG_COLUMNS))

    def test_the_record_has_exactly_the_listed_fields(self):
        assert {f.name for f in fields(RequestLogEntry)} == set(columns._LOG_COLUMNS)

    def test_the_rule_sets_name_real_columns(self):
        assert columns._REQUIRED_COLUMNS <= set(columns._LOG_COLUMNS)
        assert columns._OMIT_WHEN_NULL <= set(columns._LOG_COLUMNS)
        assert entry_log._ALWAYS_PRESENT <= {f.name for f in fields(RequestLogEntry)}

    def test_what_the_write_side_always_emits_is_what_an_insert_requires(self):
        """``to_dict`` and the INSERT must agree on which keys always exist."""
        assert entry_log._ALWAYS_PRESENT == columns._REQUIRED_COLUMNS | {"model_type"}

    def test_every_column_has_been_given_a_rule(self):
        """A new column must be classified here, not by default.

        Required keys, columns a read omits when NULL, and the columns that
        stay optional on write and come back as ``None``: adding a column to
        the list without choosing one of these fails this test.
        """
        optional_and_kept_on_read = {
            "profile",
            "model_type",
            "target_provider_name",
            "user_agent",
        }
        classified = (
            columns._REQUIRED_COLUMNS
            | columns._OMIT_WHEN_NULL
            | optional_and_kept_on_read
        )
        assert classified == set(columns._LOG_COLUMNS)


class TestInsertValues:
    def test_a_complete_entry_maps_each_column_to_its_field(self):
        entry = _entry(
            error_detail="x",
            api_key_label="k",
            target_provider_name="p",
            client_ip="1.1.1.1",
            profile={"a": 1},
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
            cache_read_tokens=4,
            cache_creation_tokens=5,
            reasoning_tokens=6,
            api_key_bucket="b",
            model_type="rerank",
            request_id="r",
            ttft_ms=7.5,
            user_agent="ua",
            conversation_id="c",
            upstream_model="um",
            peer_ip="9.9.9.9",
            forwarded_for="f",
        )

        row = dict(zip(columns._LOG_COLUMNS, columns._insert_row(entry.to_dict())))

        for f in fields(RequestLogEntry):
            value = getattr(entry, f.name)
            if f.name == "is_stream":
                assert row[f.name] == 0
            elif f.name == "profile":
                assert row[f.name] == '{"a": 1}'
            else:
                assert row[f.name] == value, f.name

    def test_the_rules_each_special_column_keeps(self):
        row = dict(
            zip(
                columns._LOG_COLUMNS,
                columns._insert_row(
                    {
                        **_entry(is_stream=True).to_dict(),
                        "model_type": None,
                        "profile": {},
                    }
                ),
            )
        )
        assert row["is_stream"] == 1
        assert row["profile"] is None  # an empty profile is no profile
        assert row["model_type"] == DEFAULT_MODEL_TYPE  # never NULL
        assert row["ttft_ms"] is None and row["peer_ip"] is None

    @pytest.mark.parametrize("missing", sorted(columns._REQUIRED_COLUMNS))
    def test_a_missing_required_column_is_an_error_not_a_null(self, missing):
        data = _entry().to_dict()
        del data[missing]
        with pytest.raises(KeyError):
            columns._insert_row(data)


class TestToDict:
    def test_a_bare_entry_carries_only_the_always_present_fields(self):
        assert set(_entry().to_dict()) == {
            "id",
            "timestamp",
            "model",
            "source_provider",
            "target_provider",
            "is_stream",
            "status_code",
            "duration_ms",
            "model_type",
        }

    def test_a_falsy_measurement_is_kept_and_none_is_dropped(self):
        d = _entry(input_tokens=0, ttft_ms=0.0, error_detail="").to_dict()
        assert d["input_tokens"] == 0
        assert d["ttft_ms"] == 0.0
        assert d["error_detail"] == ""
        assert "output_tokens" not in d

    def test_a_false_stream_flag_and_a_zero_status_stay(self):
        d = _entry(is_stream=False, status_code=0).to_dict()
        assert d["is_stream"] is False
        assert d["status_code"] == 0


class TestRead:
    async def test_a_null_optional_is_omitted_but_two_stay_none(self, pm):
        await pm.insert_log_entries([_entry().to_dict()])

        got = await pm.get_log_entry("e1")

        assert got is not None
        for omitted in columns._OMIT_WHEN_NULL:
            assert omitted not in got, omitted
        # Read back as None, as they always were: the write side drops them
        # but the read side does not.
        assert got["target_provider_name"] is None
        assert got["user_agent"] is None
        assert got["is_stream"] is False
        assert got["model_type"] == DEFAULT_MODEL_TYPE

    async def test_every_field_round_trips(self, pm):
        entry = _entry(
            error_detail="x",
            api_key_label="k",
            target_provider_name="p",
            client_ip="1.1.1.1",
            profile={"a": 1},
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
            cache_read_tokens=4,
            cache_creation_tokens=5,
            reasoning_tokens=6,
            api_key_bucket="b",
            model_type="rerank",
            request_id="r",
            ttft_ms=7.5,
            user_agent="ua",
            conversation_id="c",
            upstream_model="um",
            peer_ip="9.9.9.9",
            forwarded_for="f",
        )
        await pm.insert_log_entries([entry.to_dict()])

        got = await pm.get_log_entry("e1")

        assert got is not None
        got.pop("_offset")  # the read adds a paging cursor
        assert got == entry.to_dict()
