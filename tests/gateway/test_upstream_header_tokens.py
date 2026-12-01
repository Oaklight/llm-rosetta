"""Header tokens a written body asks for are merged with the shim's (#1862).

``anthropic-beta`` is a comma list.  The writer asks for the token its MCP shape
needs; the transport sends the union of that and the provider's static value,
first occurrence first.  Measured against api.anthropic.com (2026-12-01): a
comma list, a list with spaces and repeated lines are accepted, an unknown
token is a 400, so only tokens the gateway chose are ever sent.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from llm_rosetta.api import ConversionPipeline
from llm_rosetta_gateway.proxy.prepare import with_required_headers
from llm_rosetta_gateway.transport.http.transport import (
    HttpTransport,
    combine_header_tokens,
)


class TestCombine:
    def test_the_union_keeps_first_occurrence_order(self) -> None:
        assert combine_header_tokens("a,b", "b,c") == "a,b,c"

    def test_spaces_around_a_token_do_not_make_a_second_one(self) -> None:
        assert combine_header_tokens("a, b", "b ,c") == "a,b,c"

    def test_nothing_is_nothing(self) -> None:
        assert combine_header_tokens("", "") == ""


def _provider(static: dict[str, str]) -> MagicMock:
    info = MagicMock()
    info.extra_headers = static
    info.auth_headers.return_value = {"x-api-key": "k"}
    info.session_headers.return_value = {}
    info.request_headers.return_value = {}
    info.session_header = None
    return info


class TestTheTransportHeaders:
    def test_the_request_token_is_sent(self) -> None:
        headers = HttpTransport()._build_headers(
            _provider({}), {"anthropic-beta": "mcp-client-2025-11-20"}
        )
        assert headers["anthropic-beta"] == "mcp-client-2025-11-20"

    def test_the_static_value_and_the_request_token_are_joined(self) -> None:
        headers = HttpTransport()._build_headers(
            _provider({"anthropic-beta": "token-efficient-tools-2025-02-19"}),
            {"anthropic-beta": "mcp-client-2025-11-20"},
        )
        assert (
            headers["anthropic-beta"]
            == "token-efficient-tools-2025-02-19,mcp-client-2025-11-20"
        )

    def test_a_token_in_both_is_sent_once(self) -> None:
        headers = HttpTransport()._build_headers(
            _provider({"Anthropic-Beta": "mcp-client-2025-11-20"}),
            {"anthropic-beta": "mcp-client-2025-11-20"},
        )
        assert [k for k in headers if k.lower() == "anthropic-beta"] == [
            "anthropic-beta"
        ]
        assert headers["anthropic-beta"] == "mcp-client-2025-11-20"

    def test_the_static_value_alone_is_unchanged(self) -> None:
        headers = HttpTransport()._build_headers(
            _provider({"anthropic-beta": "x-1"}), {"x-request-id": "r"}
        )
        assert headers["anthropic-beta"] == "x-1"

    def test_the_clients_own_beta_is_not_forwarded(self) -> None:
        # ``extra_headers`` carries only what the gateway chose; the client's
        # ``anthropic-beta`` never enters it (middleware.headers).
        from llm_rosetta_gateway.middleware.headers import build_upstream_extra_headers

        request = MagicMock()
        request.headers = {"anthropic-beta": "mcp-client-2026-09-15"}
        extra = build_upstream_extra_headers(request, "rid")
        assert "anthropic-beta" not in {k.lower() for k in extra}


class TestWithRequiredHeaders:
    def _pipe(self, body: dict) -> ConversionPipeline:
        pipe = ConversionPipeline(
            "messages", "messages", target_shim="anthropic--messages", baseline=False
        )
        pipe.convert_request(body)
        return pipe

    def test_an_mcp_body_adds_the_token(self) -> None:
        pipe = self._pipe(
            {
                "model": "m",
                "max_tokens": 5,
                "messages": [{"role": "user", "content": "hi"}],
                "mcp_servers": [
                    {"type": "url", "url": "https://m.example/mcp", "name": "w"}
                ],
                "tools": [{"type": "mcp_toolset", "mcp_server_name": "w"}],
            }
        )
        merged = with_required_headers({"x-request-id": "r"}, pipe)
        assert merged == {
            "x-request-id": "r",
            "anthropic-beta": "mcp-client-2025-11-20",
        }

    def test_a_plain_body_leaves_the_headers_as_they_were(self) -> None:
        pipe = self._pipe(
            {
                "model": "m",
                "max_tokens": 5,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        headers = {"x-request-id": "r"}
        assert with_required_headers(headers, pipe) is headers
        assert with_required_headers(None, pipe) is None


@pytest.mark.parametrize("name", ["anthropic-beta"])
def test_the_combined_header_list(name: str) -> None:
    from llm_rosetta_gateway.transport.http.transport import COMBINED_HEADERS

    assert name in COMBINED_HEADERS
