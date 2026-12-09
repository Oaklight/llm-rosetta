"""Decision models in the model listings (#2033 B).

``config.decisions_models`` has always held the decision pool, but neither
listing served it: ``/v1/models`` and the Google view stopped at llm,
embeddings and rerank.  The cases here pin the pool being empty, the entry's
shape once populated, the ``?type=`` filter, and the Google view.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.app.routes_models import (
    handle_list_models,
    handle_list_models_google,
)
from llm_rosetta_gateway.config import GatewayConfig

_PROVIDERS = {
    "oa": {
        "type": "chat_completions",
        "api_key": "sk-oa",
        "base_url": "https://api.openai.com",
        "decisions_format": "openai_decisions",
    },
}


def _config(decisions: dict[str, Any] | None = None) -> GatewayConfig:
    """A config whose decision pool is *decisions* (empty when ``None``)."""
    models: dict[str, Any] = {"chat-model": "oa"}
    models.update(decisions or {})
    return GatewayConfig({"providers": _PROVIDERS, "models": models})


def _request(cfg: GatewayConfig, query: dict[str, list[str]] | None = None) -> Any:
    return SimpleNamespace(
        app=SimpleNamespace(gateway_config=cfg),
        query_params=query or {},
    )


def _listing(handler: Any, cfg: GatewayConfig, **query: str) -> list[dict[str, Any]]:
    response = asyncio.run(handler(_request(cfg, {k: [v] for k, v in query.items()})))
    body = json.loads(response.body)
    return body["data"] if "data" in body else body["models"]


_DECISIONS = {"decider": {"provider": "oa", "capabilities": ["decisions"]}}


class TestOpenAIListing:
    def test_an_empty_pool_adds_no_decisions_entry(self) -> None:
        assert not [
            e
            for e in _listing(handle_list_models, _config())
            if e["type"] == "decisions"
        ]

    def test_the_filter_answers_an_empty_pool_with_no_entries(self) -> None:
        response = asyncio.run(
            handle_list_models(_request(_config(), {"type": ["decisions"]}))
        )
        body = json.loads(response.body)
        assert body["data"] == []
        assert body["first_id"] is None
        assert body["last_id"] is None

    def test_a_populated_pool_lists_the_decisions_entry(self) -> None:
        entry = next(
            e
            for e in _listing(handle_list_models, _config(_DECISIONS))
            if e["id"] == "decider"
        )
        assert entry == {
            "id": "decider",
            "object": "model",
            "created": 0,
            "owned_by": "oa",
            "api_standard": "chat_completions",
            "capabilities": ["decisions"],
            "type": "decisions",
            "display_name": "decider",
            "created_at": "1970-01-01T00:00:00Z",
        }

    def test_the_filter_keeps_only_the_decisions_pool(self) -> None:
        data = _listing(handle_list_models, _config(_DECISIONS), type="decisions")
        assert [e["id"] for e in data] == ["decider"]

    def test_the_llm_filter_excludes_decisions(self) -> None:
        data = _listing(handle_list_models, _config(_DECISIONS), type="llm")
        assert [e["id"] for e in data] == ["chat-model"]

    def test_no_filter_lists_decisions_with_the_other_types(self) -> None:
        data = _listing(handle_list_models, _config(_DECISIONS))
        assert {e["id"]: e["type"] for e in data} == {
            "chat-model": "llm",
            "decider": "decisions",
        }


class TestGoogleListing:
    def test_an_empty_pool_adds_no_decisions_entry(self) -> None:
        assert not [
            e
            for e in _listing(handle_list_models_google, _config())
            if e["name"] == "models/decider"
        ]

    def test_the_filter_answers_an_empty_pool_with_no_entries(self) -> None:
        response = asyncio.run(
            handle_list_models_google(_request(_config(), {"type": ["decisions"]}))
        )
        assert json.loads(response.body) == {"models": []}

    def test_a_populated_pool_lists_the_decisions_entry(self) -> None:
        entry = next(
            e
            for e in _listing(handle_list_models_google, _config(_DECISIONS))
            if e["name"] == "models/decider"
        )
        assert entry == {
            "name": "models/decider",
            "displayName": "decider",
            "supportedGenerationMethods": ["decisions"],
        }

    def test_the_filter_keeps_only_the_decisions_pool(self) -> None:
        data = _listing(
            handle_list_models_google, _config(_DECISIONS), type="decisions"
        )
        assert data == [
            {
                "name": "models/decider",
                "displayName": "decider",
                "supportedGenerationMethods": ["decisions"],
            }
        ]


@pytest.mark.parametrize("handler", [handle_list_models, handle_list_models_google])
def test_the_retired_decision_spelling_is_still_refused(handler: Any) -> None:
    response = asyncio.run(handler(_request(_config(), {"type": ["decision"]})))
    assert response.status_code == 400
    message = json.loads(response.body)["error"]
    assert "'decision' was renamed to 'decisions'" in message
