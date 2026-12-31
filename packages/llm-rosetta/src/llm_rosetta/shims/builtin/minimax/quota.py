"""MiniMax M Plan quota probe — the rolling 5-hour and weekly windows.

The account endpoint lives on the same host as the inference API, so the
probe derives it from the lane's ``base_url``:

* ``https://api.minimax.io/v1`` (international) and
* ``https://api.minimax.cn/v1`` (China)

both read ``https://<host>/backend/account/token_plan/remains_percent``.
The same endpoint also answers on the older ``api.minimaxi.com`` and
``api.minimax.chat`` hosts.

The endpoint needs the subscription key as a bearer token.  The Messages
lane authenticates with ``x-api-key``, which this endpoint rejects, so
:meth:`MiniMaxMPlanProbe.headers` adds the documented ``Authorization``
header explicitly; the gateway's own auth header is sent alongside it.

Loaded once for the ``minimax`` group; the LLM leaves select it with
``quota.probe: minimax_m_plan``.  Module scope imports only the standard
library: shims load before the gateway package.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from llm_rosetta.contracts.quota import InBandSignal, QuotaProbe, QuotaWindow

#: The path is relative to the API host, not to the lane's ``/v1`` or
#: ``/anthropic`` prefix.
_QUOTA_PATH = "/backend/account/token_plan/remains_percent"

#: Official API hosts that serve the quota endpoint.  A reseller or proxy
#: host is not probed: the subscription key does not authenticate there.
_HOST_SUFFIXES = (
    "minimax.io",
    "minimax.cn",
    "minimaxi.com",
    "minimax.chat",
    "minimaxi.chat",
)

#: (field prefix, display name, span seconds, reset field)
_WINDOWS = (
    ("current_interval", "5 hours", 5 * 3600, "end_time"),
    ("current_weekly", "7 days", 7 * 24 * 3600, "weekly_end_time"),
)


def _percent(value: Any) -> float | None:
    """Parse the vendor's ``"8%"`` string (or a bare number) as 0–100."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _epoch_ms(value: Any) -> datetime | None:
    """Parse a Unix-milliseconds timestamp into an aware datetime."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value <= 0:
        return None
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc)


def _quota_entries(body: Any) -> list[Any]:
    """Validate the response envelope and return its window entries."""
    from llm_rosetta.contracts.quota import QuotaProbeError

    if not isinstance(body, dict):
        raise QuotaProbeError("MiniMax's quota reply is not an object")

    base_resp = body.get("base_resp")
    if isinstance(base_resp, dict):
        code = base_resp.get("status_code")
        if isinstance(code, int) and code != 0:
            message = str(base_resp.get("status_msg") or "unknown error")
            # 1003 means the key is not allowed (or a GroupId mismatch),
            # which is a plan/entitlement answer rather than a bad reply.
            status = "unsupported" if code == 1003 else "error"
            raise QuotaProbeError(
                f"MiniMax quota read failed ({code}): {message}",
                status=status,
            )

    entries = body.get("model_remains")
    if isinstance(entries, list) and entries:
        return entries

    # A pay-as-you-go key answers ``status_code: 0`` with no
    # ``model_remains``; it simply has no M Plan windows to show.
    if isinstance(base_resp, dict) and base_resp.get("status_code") == 0:
        raise QuotaProbeError(
            "this key has no M Plan quota windows (it may be a pay-as-you-go key)",
            status="unsupported",
        )
    raise QuotaProbeError("MiniMax's quota reply has no 'model_remains' windows")


class MiniMaxMPlanProbe:
    """MiniMax M Plan / Token Plan rolling quota windows."""

    id = "minimax_m_plan"
    default_url: str | None = None

    def match(self, base_url: str) -> str | None:
        """Derive the quota URL from an official MiniMax API base URL."""
        parsed = urlsplit(base_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or not any(
            host == suffix or host.endswith("." + suffix) for suffix in _HOST_SUFFIXES
        ):
            return None
        return urlunsplit((parsed.scheme, parsed.netloc, _QUOTA_PATH, "", ""))

    def headers(self, key: str) -> dict[str, str]:
        # The quota endpoint documents bearer auth.  The Messages lane's
        # x-api-key alone answers ``1016 invalid api key``.
        return {"Authorization": f"Bearer {key}"}

    def parse(self, body: Any) -> tuple[str | None, list[QuotaWindow]]:
        from llm_rosetta.contracts.quota import QuotaProbeError, QuotaWindow

        entries = _quota_entries(body)
        entry = next(
            (
                item
                for item in entries
                if isinstance(item, dict) and item.get("model_name") == "general"
            ),
            None,
        )
        if entry is None:
            entry = next((item for item in entries if isinstance(item, dict)), None)
        if entry is None:
            raise QuotaProbeError("MiniMax's quota reply has no readable window")

        windows: list[QuotaWindow] = []
        saw_no_limit = False
        for prefix, name, span, reset_field in _WINDOWS:
            status_code = entry.get(f"{prefix}_status")
            if status_code == 3:
                # 3 means this window does not apply to the plan (Scale has
                # no 5-hour window), not that it is exhausted.
                saw_no_limit = True
                continue
            used = _percent(entry.get(f"{prefix}_used_percent"))
            resets_at = _epoch_ms(entry.get(reset_field))
            if status_code is None and used is None and resets_at is None:
                continue
            status = {1: "ok", 2: "rate-limited"}.get(status_code, "")
            windows.append(
                QuotaWindow(
                    name=name,
                    used_percent=used,
                    span_seconds=span,
                    resets_at=resets_at,
                    status=status,
                )
            )

        if not windows:
            if saw_no_limit:
                raise QuotaProbeError(
                    "MiniMax's quota reply has no metered window",
                    status="unsupported",
                )
            raise QuotaProbeError("MiniMax's quota reply named no quota window")
        return None, windows

    def describe_error(self, status_code: int, body: Any) -> str:
        from llm_rosetta.contracts.quota import vendor_message

        if status_code == 401:
            return "the key does not authenticate (HTTP 401)"
        if status_code == 403:
            return "the key has no MiniMax M Plan quota (HTTP 403)"
        return f"HTTP {status_code}: {vendor_message(body)}"

    def inband(self, status_code: int, body: Any) -> InBandSignal | None:
        # MiniMax's rate-limit wording is not a stable machine contract; the
        # generic rate-limit ladder handles it.
        return None


PROBES: tuple[QuotaProbe, ...] = (MiniMaxMPlanProbe(),)
