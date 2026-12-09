"""The refusal owns its status ladder, so both route families answer alike."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from llm_rosetta_gateway.transport.provider_readiness import ProviderNotReady


def _now() -> datetime:
    return datetime.now(timezone.utc)


def test_a_capability_mismatch_is_400_and_carries_no_retry_after() -> None:
    exc = ProviderNotReady("m", unsupported=("tools",))
    assert exc.http_status() == 400
    assert exc.retry_after_header() is None


def test_a_failed_initialization_is_502_and_carries_no_retry_after() -> None:
    exc = ProviderNotReady("m", failed=True)
    assert exc.http_status() == 502
    assert exc.retry_after_header() is None


def test_startup_is_503_and_asks_for_a_short_retry() -> None:
    exc = ProviderNotReady("m")
    assert exc.http_status() == 503
    assert exc.retry_after_header() == "5"


def test_a_known_end_reports_its_own_seconds() -> None:
    now = _now()
    exc = ProviderNotReady("m", blocked_until=now + timedelta(seconds=60), now=now)
    assert exc.http_status() == 503
    assert exc.retry_after_header() == str(exc.retry_after)


def test_a_failed_state_with_a_known_end_keeps_the_retry_after() -> None:
    """The status and the header answer different questions.

    A failure is reported as 502, while a block that names its end still
    supplies the number of seconds to wait.
    """
    now = _now()
    exc = ProviderNotReady(
        "m", failed=True, blocked_until=now + timedelta(seconds=60), now=now
    )
    assert exc.http_status() == 502
    assert exc.retry_after_header() == str(exc.retry_after)


def test_a_spent_allowance_is_503_and_names_its_end() -> None:
    now = _now()
    exc = ProviderNotReady("m", exhausted_until=now + timedelta(seconds=60), now=now)
    assert exc.http_status() == 503
    assert exc.retry_after_header() == str(exc.retry_after)
