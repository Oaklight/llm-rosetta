"""A quiet warning sink reports what it recorded once it starts logging (#1862)."""

from __future__ import annotations

import pytest

from llm_rosetta.conversion_warnings import WarningSink


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "Conversion warning" in r.msg]


class TestStartLogging:
    def test_a_quiet_sink_logs_nothing_while_it_records(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sink = WarningSink(log=False)
        with caplog.at_level("WARNING", logger="llm_rosetta"):
            sink.append("lost a field")
        assert _messages(caplog) == []
        assert len(sink) == 1

    def test_it_logs_what_it_recorded_and_then_what_follows(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sink = WarningSink(log=False)
        sink.append("first loss")
        with caplog.at_level("WARNING", logger="llm_rosetta"):
            sink.start_logging()
            sink.append("second loss")
        assert [m.rsplit(": ", 1)[-1] for m in _messages(caplog)] == [
            "first loss",
            "second loss",
        ]

    def test_a_sink_that_already_logs_does_not_log_twice(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sink = WarningSink()
        with caplog.at_level("WARNING", logger="llm_rosetta"):
            sink.append("one loss")
            sink.start_logging()
        assert len(_messages(caplog)) == 1
