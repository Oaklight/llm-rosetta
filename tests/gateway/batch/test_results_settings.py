"""The ``batch`` config section: result storage and its purge (#2000)."""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.config.parse import parse_batch_settings


class TestDefaults:
    def test_absent_section_keeps_the_current_data_dir(self):
        settings = parse_batch_settings(None)

        assert settings.results.dir is None
        assert settings.results.ttl_days == 30
        assert settings.results.ttl_days_by_dialect == {
            "openai_file": 30,
            "anthropic_inline": 29,
            "gemini_inline": 1,
            "gemini_file": 1,
        }
        assert settings.results.max_bytes == 16 * 1024 * 1024
        assert settings.cleanup.enabled is True
        assert settings.cleanup.interval_hours == 6

    def test_the_default_retention_follows_the_vendor(self):
        settings = parse_batch_settings(None)

        assert settings.results.ttl_for("openai_file") == 30
        assert settings.results.ttl_for("anthropic_inline") == 29
        assert settings.results.ttl_for("gemini_inline") == 1
        assert settings.results.ttl_for("gemini_file") == 1
        assert settings.results.ttl_for("unknown_dialect") == 30

    def test_an_explicit_global_retention_replaces_the_vendor_defaults(self):
        settings = parse_batch_settings({"results": {"ttl_days": 7}})

        assert settings.results.ttl_for("openai_file") == 7
        assert settings.results.ttl_for("gemini_inline") == 7

    def test_an_empty_section_is_the_defaults(self):
        assert parse_batch_settings({}) == parse_batch_settings(None)


class TestParsedValues:
    def test_every_field_is_read(self):
        settings = parse_batch_settings(
            {
                "results": {
                    "dir": "/var/lib/rosetta/batch",
                    "ttl_days": 7,
                    "ttl_days_by_dialect": {"openai_file": 30, "gemini_inline": 1},
                    "max_bytes": 1024,
                },
                "cleanup": {"enabled": False, "interval_hours": 12},
            }
        )

        assert settings.results.dir == "/var/lib/rosetta/batch"
        assert settings.results.ttl_days == 7
        assert settings.results.ttl_days_by_dialect == {
            "openai_file": 30,
            "gemini_inline": 1,
        }
        assert settings.results.max_bytes == 1024
        assert settings.cleanup.enabled is False
        assert settings.cleanup.interval_hours == 12

    def test_ttl_for_falls_back_to_the_default(self):
        settings = parse_batch_settings(
            {"results": {"ttl_days": 7, "ttl_days_by_dialect": {"openai_file": 30}}}
        )

        assert settings.results.ttl_for("openai_file") == 30
        assert settings.results.ttl_for("unknown_dialect") == 7


class TestRefusedSections:
    @pytest.mark.parametrize(
        "raw, message",
        [
            ([], "batch must be a mapping"),
            ({"nope": 1}, "unknown key"),
            ({"results": []}, "batch.results must be a mapping"),
            ({"results": {"dir": ""}}, "non-empty string"),
            ({"results": {"ttl_days": 0}}, "positive integer"),
            ({"results": {"ttl_days": "7"}}, "positive integer"),
            ({"results": {"ttl_days": True}}, "positive integer"),
            ({"results": {"max_bytes": 0}}, "positive integer"),
            (
                {"results": {"ttl_days_by_dialect": []}},
                "must be a mapping",
            ),
            (
                {"results": {"ttl_days_by_dialect": {"openai_file": 0}}},
                "positive integer",
            ),
            (
                {"results": {"nope": 1}},
                "unknown key",
            ),
            ({"cleanup": []}, "batch.cleanup must be a mapping"),
            ({"cleanup": {"enabled": "yes"}}, "true or false"),
            ({"cleanup": {"interval_hours": 0}}, "positive integer"),
            ({"cleanup": {"nope": 1}}, "unknown key"),
        ],
    )
    def test_a_bad_section_is_refused(self, raw, message):
        with pytest.raises(ValueError, match=message):
            parse_batch_settings(raw)


class TestGatewayConfig:
    def test_the_section_reaches_the_served_config(self):
        config = GatewayConfig(
            {
                "providers": {},
                "models": {},
                "server": {},
                "batch": {"results": {"ttl_days": 3, "max_bytes": 2048}},
            }
        )

        assert config.batch.results.ttl_days == 3
        assert config.batch.results.max_bytes == 2048

    def test_a_bad_section_fails_the_load(self):
        with pytest.raises(ValueError, match="batch.results"):
            GatewayConfig(
                {
                    "providers": {},
                    "models": {},
                    "server": {},
                    "batch": {"results": {"ttl_days": 0}},
                }
            )
