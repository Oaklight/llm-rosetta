"""The cross-dialect proxy's decisions, without a gateway or an upstream (#1509 B4)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from llm_rosetta.api import BatchItem, BatchResultItem

from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.proxy.batch_cross import (
    CrossTarget,
    dedupe_key,
    item_refs,
    openai_client_format,
    rekey_for_target,
    rekey_results,
    render_client_job,
    resolve_cross_target,
)

from ..batch_harness import (
    anthropic_provider,
    google_provider,
    openai_provider,
    raw_config,
)


def _config(*providers, models) -> GatewayConfig:
    return GatewayConfig(raw_config(*providers, models=models))


@pytest.fixture()
def config() -> GatewayConfig:
    return _config(
        ("AN", anthropic_provider("http://an.test")),
        ("OA", openai_provider("http://oa.test")),
        ("G", google_provider("http://g.test")),
        (
            "DS",
            openai_provider(
                "http://ds.test", name="DS", fmt="deepseek--chat_completions"
            ),
        ),
        models={
            "claude-b": {"provider": "AN", "upstream_model": "claude-up"},
            "gpt-x": {"provider": "OA"},
            "gemini-x": {"provider": "G"},
            "ds-x": {"provider": "DS"},
            "m1": {"provider": "AN"},
            "m2": {"provider": "OA"},
        },
    )


class TestResolve:
    def test_a_model_of_another_dialect_is_a_target(self, config):
        target = resolve_cross_target(
            config, client_format="chat_completions", models=["claude-b"]
        )

        assert isinstance(target, CrossTarget)
        assert target.provider == "AN"
        assert target.format == "messages"
        assert target.dialect == "anthropic_inline"
        assert target.upstream_model == "claude-up"

    def test_a_model_of_the_clients_own_dialect_is_the_relays(self, config):
        assert (
            resolve_cross_target(
                config, client_format="chat_completions", models=["gpt-x"]
            )
            == "same_dialect"
        )

    def test_an_unconfigured_model_is_refused(self, config):
        assert (
            resolve_cross_target(
                config, client_format="chat_completions", models=["nope"]
            )
            == "unknown_model"
        )

    def test_two_providers_in_one_batch_are_refused(self, config):
        assert (
            resolve_cross_target(
                config, client_format="chat_completions", models=["m1", "m2"]
            )
            == "multi_provider"
        )

    def test_a_provider_without_a_batch_declaration_is_unsupported(self, config):
        assert (
            resolve_cross_target(config, client_format="messages", models=["ds-x"])
            == "unsupported"
        )

    def test_an_explicit_provider_may_cross_from_any_client_format(self, config):
        target = resolve_cross_target(
            config,
            client_format="messages",
            models=[],
            explicit_provider="G",
        )

        assert isinstance(target, CrossTarget)
        assert target.provider == "G"
        assert target.dialect == "gemini_inline"

    def test_an_explicit_unknown_provider_is_refused(self, config):
        assert (
            resolve_cross_target(
                config,
                client_format="messages",
                models=[],
                explicit_provider="nope",
            )
            == "unknown_provider"
        )


class TestHelpers:
    def test_the_client_format_follows_the_endpoint(self):
        assert openai_client_format("/v1/responses") == "open_responses"
        assert openai_client_format("/v1/chat/completions") == "chat_completions"
        assert openai_client_format(None) == "chat_completions"

    def test_the_dedupe_key_is_stable_and_model_sensitive(self, config):
        target = resolve_cross_target(
            config, client_format="chat_completions", models=["claude-b"]
        )
        assert isinstance(target, CrossTarget)
        first = dedupe_key(
            client_format="chat_completions",
            target=target,
            container={"requests": [1]},
            model="claude-up",
        )
        again = dedupe_key(
            client_format="chat_completions",
            target=target,
            container={"requests": [1]},
            model="claude-up",
        )
        other = dedupe_key(
            client_format="chat_completions",
            target=target,
            container={"requests": [1]},
            model="claude-other",
        )

        assert first == again
        assert first != other

    def test_items_are_rekeyed_to_the_upstream_model(self, config):
        target = resolve_cross_target(
            config, client_format="chat_completions", models=["claude-b"]
        )
        assert isinstance(target, CrossTarget)
        items: list[BatchItem] = [
            {
                "client_ref": "a",
                "request": cast(Any, {"model": "claude-b", "messages": []}),
            }
        ]

        rekeyed = rekey_for_target(items, target, "claude-b")

        assert rekeyed[0]["request"]["model"] == "claude-up"
        assert rekeyed[0]["client_ref"] == "a"
        assert item_refs(items) == ("a",)


class TestRekeyResults:
    def test_a_positional_upstream_regains_the_clients_keys(self):
        entries: list[BatchResultItem] = [
            {"client_ref": "1", "error": {"code": "x", "message": ""}},
            {"client_ref": "0", "error": {"code": "x", "message": ""}},
        ]

        moved = rekey_results(
            entries, target_dialect="gemini_inline", item_order=("a", "b")
        )

        assert [entry["client_ref"] for entry in moved] == ["b", "a"]

    def test_a_named_upstream_is_untouched(self):
        entries: list[BatchResultItem] = [
            {"client_ref": "a", "error": {"code": "x", "message": ""}}
        ]

        assert (
            rekey_results(entries, target_dialect="anthropic_inline", item_order=("a",))
            == entries
        )

    def test_a_non_numeric_reference_is_kept(self):
        entries: list[BatchResultItem] = [
            {"client_ref": "custom", "error": {"code": "x", "message": ""}}
        ]

        moved = rekey_results(
            entries, target_dialect="gemini_inline", item_order=("a",)
        )

        assert moved[0]["client_ref"] == "custom"


class TestRenderClientJob:
    def test_a_partial_completion_renders_the_terminal_word_and_counts(self):
        body = render_client_job(
            "chat_completions",
            client_batch_id="bcl_1",
            job={
                "id": "x",
                "state": "partially_completed",
                "mode": "native",
                "counts": {"total": 4, "succeeded": 3, "errored": 1},
                "created_at": 1796000000,
            },
            input_file_id="bclf_1",
            output_file_id="bclf_2",
            error_file_id="bclf_3",
        )

        assert body["status"] == "completed"
        assert body["request_counts"] == {"total": 4, "completed": 3, "failed": 1}
        assert body["input_file_id"] == "bclf_1"
        assert body["output_file_id"] == "bclf_2"

    def test_anthropic_words_and_timestamps(self):
        body = render_client_job(
            "messages",
            client_batch_id="bcl_1",
            job={
                "id": "x",
                "state": "partially_completed",
                "mode": "native",
                "counts": {"succeeded": 3, "errored": 1},
                "created_at": 1796000000,
            },
        )

        assert body["processing_status"] == "ended"
        assert body["request_counts"] == {"succeeded": 3, "errored": 1}
        assert body["created_at"] == "2026-11-30T00:53:20Z"
        assert body["results_url"].endswith("/bcl_1/results")

    def test_gemini_words_and_dest(self):
        body = render_client_job(
            "google_generate",
            client_batch_id="bcl_1",
            job={"id": "x", "state": "completed", "mode": "native"},
            results=[{"client_ref": "0", "error": {"code": "x", "message": ""}}],
        )

        assert body["name"] == "batches/bcl_1"
        assert body["state"] == "JOB_STATE_SUCCEEDED"
        assert "inlinedResponses" in body["dest"]
