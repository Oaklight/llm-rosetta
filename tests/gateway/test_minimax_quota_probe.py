"""The MiniMax M Plan quota probe: base-URL derivation and window parsing.

The endpoint is the same path on every official MiniMax API host, so one
probe follows the lane's ``base_url`` instead of pinning a region.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from llm_rosetta.contracts.quota import QuotaProbeError
from llm_rosetta.shims.builtin.minimax.quota import MiniMaxMPlanProbe


class TestMiniMaxMPlanProbe:
    probe = MiniMaxMPlanProbe()
    URL = "https://api.minimax.io/backend/account/token_plan/remains_percent"

    @pytest.mark.parametrize(
        ("base_url", "expected"),
        [
            (
                "https://api.minimax.io/v1",
                "https://api.minimax.io/backend/account/token_plan/remains_percent",
            ),
            (
                "https://api.minimax.cn/v1",
                "https://api.minimax.cn/backend/account/token_plan/remains_percent",
            ),
            (
                "https://api.minimaxi.com/anthropic",
                "https://api.minimaxi.com/backend/account/token_plan/remains_percent",
            ),
            (
                "https://api.minimax.chat/v1",
                "https://api.minimax.chat/backend/account/token_plan/remains_percent",
            ),
            (
                "https://api.minimaxi.chat/v1/",
                "https://api.minimaxi.chat/backend/account/token_plan/remains_percent",
            ),
            (
                "https://api-us.minimax.io/v1",
                "https://api-us.minimax.io/backend/account/token_plan/remains_percent",
            ),
        ],
    )
    def test_derives_the_quota_url_from_the_base_host(self, base_url, expected):
        assert self.probe.match(base_url) == expected

    def test_ignores_other_hosts_and_plaintext(self):
        assert self.probe.match("https://api.example.com/v1") is None
        assert self.probe.match("http://api.minimax.io/v1") is None

    def test_uses_bearer_auth_even_on_the_messages_lane(self):
        # The Messages shim sends x-api-key, which this endpoint rejects.
        assert self.probe.headers("sk-cp-test") == {
            "Authorization": "Bearer sk-cp-test"
        }

    def test_parses_the_official_percent_response(self):
        plan, windows = self.probe.parse(
            {
                "model_remains": [
                    {
                        "model_name": "general",
                        "current_interval_used_percent": "8%",
                        "current_interval_total_percent": "100%",
                        "current_interval_status": 1,
                        "end_time": 1796731215319,
                        "remains_time": 1553506,
                        "current_weekly_used_percent": "19%",
                        "current_weekly_total_percent": "100%",
                        "current_weekly_status": 1,
                        "weekly_end_time": 1797274352477,
                        "weekly_remains_time": 544690664,
                    }
                ],
                "base_resp": {"status_code": 0, "status_msg": "success"},
            }
        )

        assert plan is None
        assert [w.name for w in windows] == ["5 hours", "7 days"]
        assert [w.used_percent for w in windows] == [8.0, 19.0]
        assert [w.span_seconds for w in windows] == [5 * 3600, 7 * 24 * 3600]
        assert windows[0].resets_at == datetime.fromtimestamp(
            1796731215319 / 1000, tz=timezone.utc
        )
        assert windows[1].resets_at == datetime.fromtimestamp(
            1797274352477 / 1000, tz=timezone.utc
        )
        assert all(w.status == "ok" for w in windows)

    def test_an_exhausted_window_blocks_and_a_no_limit_window_is_omitted(self):
        reset = int(
            (datetime.now(timezone.utc) + timedelta(hours=2)).timestamp() * 1000
        )
        _, windows = self.probe.parse(
            {
                "model_remains": [
                    {
                        "model_name": "general",
                        "current_interval_used_percent": "100%",
                        "current_interval_status": 2,
                        "end_time": reset,
                        "current_weekly_status": 3,
                    }
                ],
                "base_resp": {"status_code": 0, "status_msg": "success"},
            }
        )

        assert [w.name for w in windows] == ["5 hours"]
        assert windows[0].status == "rate-limited"
        assert windows[0].exhausted is True

    def test_a_pay_as_you_go_key_is_unsupported_not_malformed(self):
        with pytest.raises(QuotaProbeError) as caught:
            self.probe.parse({"base_resp": {"status_code": 0, "status_msg": "success"}})

        assert caught.value.status == "unsupported"
        assert "no M Plan" in str(caught.value)

    def test_vendor_error_codes_are_reported(self):
        with pytest.raises(QuotaProbeError) as caught:
            self.probe.parse(
                {"base_resp": {"status_code": 1016, "status_msg": "invalid api key"}}
            )
        assert caught.value.status == "error"
        assert "1016" in str(caught.value)
        assert "invalid api key" in str(caught.value)

        with pytest.raises(QuotaProbeError) as caught:
            self.probe.parse(
                {
                    "base_resp": {
                        "status_code": 1003,
                        "status_msg": "key not allowed",
                    }
                }
            )
        assert caught.value.status == "unsupported"

    def test_a_non_object_reply_is_an_error(self):
        with pytest.raises(QuotaProbeError):
            self.probe.parse("not json")

    def test_error_wording(self):
        assert "does not authenticate" in self.probe.describe_error(401, {})
        assert "no MiniMax M Plan quota" in self.probe.describe_error(403, {})
        assert "HTTP 500" in self.probe.describe_error(500, {"message": "boom"})


def test_the_llm_leaves_select_the_probe():
    from llm_rosetta.api import load_providers
    from llm_rosetta.shims.provider_shim import get_shim

    load_providers()
    for name in (
        "minimax--chat_completions",
        "minimax--messages",
        "minimax--open_responses",
    ):
        shim = get_shim(name)
        assert shim is not None
        assert shim.quota is not None
        assert shim.quota.probe == "minimax_m_plan"
        assert shim.quota.interval == 300

    # Embeddings is a pay-as-you-go lane here, not an M Plan lane.
    embedding = get_shim("minimax--embedding")
    assert embedding is not None
    assert embedding.quota is None
