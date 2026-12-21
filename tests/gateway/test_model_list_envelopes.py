"""Model-list envelopes the fetch route reads before a shim's transform."""

from __future__ import annotations

from llm_rosetta_gateway.admin.routes.config.upstream import _model_entries
from llm_rosetta_gateway.transport.http.model_limits import normalize_limits


def test_the_cloudflare_result_envelope_is_unwrapped():
    body = {
        "result": [{"name": "@cf/meta/llama-3.3-70b-instruct-fp8-fast"}],
        "success": True,
    }
    assert _model_entries(body) == [
        {"name": "@cf/meta/llama-3.3-70b-instruct-fp8-fast"}
    ]


def test_data_still_wins_over_result():
    body = {"data": [{"id": "a"}], "result": [{"id": "b"}]}
    assert _model_entries(body) == [{"id": "a"}]


def test_a_result_that_is_not_a_list_yields_no_entries():
    assert _model_entries({"result": "nope"}) == []


def test_model_limits_read_a_result_envelope():
    body = {
        "result": [
            {
                "name": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                "context_window": 24000,
            }
        ],
        "success": True,
    }
    assert normalize_limits(body) == {
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast": {"context_window": 24000}
    }
