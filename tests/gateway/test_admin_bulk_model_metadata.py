"""Per-model metadata on the bulk fetch-add route: alias and capabilities."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.admin.routes.config.bulk import bulk_add_models
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import JsoncConfigIO


def _request(
    tmp_path: Path, raw: dict[str, Any], body: dict[str, Any]
) -> SimpleNamespace:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    app = SimpleNamespace(
        config_path=str(path),
        config_io=JsoncConfigIO(),
        gateway_config=None,
        provider_validation_warnings=[],
        shim_source_signature=None,
        rate_limit_state=None,
    )
    app.admin = GatewayAdminContext(app)
    return SimpleNamespace(
        app=app,
        path_params={},
        method="POST",
        headers={},
        json=lambda: dict(body),
    )


def _raw() -> dict[str, Any]:
    return {
        "providers": {
            "p": {"type": "openai--chat_completions", "base_url": "https://p.test"}
        },
        "models": {"existing": {"provider": "p"}},
    }


@pytest.mark.asyncio
async def test_bulk_add_uses_per_model_alias_and_capabilities(tmp_path: Path) -> None:
    request = _request(
        tmp_path,
        _raw(),
        {
            "provider": "p",
            "models": ["vendor-a", "vendor-b"],
            "capabilities": ["text"],
            "metadata": {
                "vendor-a": {
                    "alias": "my-a",
                    "capabilities": ["text", "vision"],
                },
                "vendor-b": {"alias": "my-b", "capabilities": ["text", "tools"]},
            },
        },
    )

    payload = json.loads((await bulk_add_models(request)).body)

    assert payload["added"] == ["my-a", "my-b"]
    models = json.loads(Path(request.app.config_path).read_text(encoding="utf-8"))[
        "models"
    ]
    assert models["my-a"]["provider"] == "p"
    assert models["my-a"]["upstream_model"] == "vendor-a"
    assert models["my-a"]["capabilities"] == ["text", "vision"]
    assert models["my-b"]["upstream_model"] == "vendor-b"
    assert models["my-b"]["capabilities"] == ["text", "tools"]
