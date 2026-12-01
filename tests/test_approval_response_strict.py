"""Only a real ``true`` approves an ``mcp_approval_response`` (#1862).

The reader used ``bool(item["approve"])``, so the string ``"false"`` (or ``1``)
read as an approval.  The gateway runs a gated call on an approval, so the
answer is read strictly.
"""

from __future__ import annotations

from typing import Any

import pytest


class TestTheAnswer:
    @pytest.mark.parametrize("approve", ["true", "false", 1, None])
    def test_only_a_real_true_approves(self, approve: Any) -> None:
        from llm_rosetta.api import responses_approval_response_from_item

        part = responses_approval_response_from_item(
            {
                "type": "mcp_approval_response",
                "approval_request_id": "mcpr_1",
                "approve": approve,
            }
        )
        assert part["approved"] is False

    def test_true_approves(self) -> None:
        from llm_rosetta.api import responses_approval_response_from_item

        part = responses_approval_response_from_item(
            {
                "type": "mcp_approval_response",
                "approval_request_id": "mcpr_1",
                "approve": True,
                "reason": "ok",
            }
        )
        assert part["approved"] is True and part["reason"] == "ok"
