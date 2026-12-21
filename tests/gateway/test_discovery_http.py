"""Discovery and model retrieval through the gateway's HTTP and auth hooks."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from llm_rosetta_gateway import updates
from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.keystore import KeyStore

from .test_cors_preflight import _request


@pytest.fixture
async def gateway(tmp_path, request):
    store = await KeyStore.create(tmp_path / "keys.db")
    _, token = await store.create_key("discovery", allowed_models=["group/visible"])
    await store.close()
    config = GatewayConfig(
        {
            "providers": {
                "local": {
                    "type": "chat_completions",
                    "base_url": "http://127.0.0.1:1",
                    "api_key": "fixture",
                }
            },
            "models": {name: "local" for name in ("group/visible", "hidden")},
            "model_defaults": {"context_window": 4096, "max_output_tokens": 512},
            "server": {
                "api_keys_db": str(tmp_path / "keys.db"),
                "data_dir": str(tmp_path),
                "root_redirect": "/admin",
                "legacy_discovery": True,
                "update_check": False,
                **getattr(request, "param", {}),
            },
        }
    )
    app = await create_app(config)
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    async with listener:

        async def get(path, *, auth=True, headers=None):
            credentials = {"Authorization": f"Bearer {token}"} if auth else {}
            return await _request(
                listener.sockets[0].getsockname()[1],
                "GET",
                path,
                {**credentials, **(headers or {})},
            )

        yield get, config, token


@pytest.mark.parametrize("gateway", [{"legacy_discovery": False}], indirect=True)
async def test_compatibility_is_opt_in(gateway):
    get, _, _ = gateway
    assert (await get("/?view=legacy"))[0] == 307
    assert (await get("/version"))[0] == 404
    status, headers, _ = await get("/v1")
    assert status == 404 and headers["content-type"].startswith("application/json")
    assert "versions" in json.loads((await get("/health?view=legacy", auth=False))[2])


@pytest.mark.parametrize("gateway", [{"root_redirect": None}], indirect=True)
async def test_welcome_page_without_a_redirect(gateway):
    get, _, _ = gateway
    status, _, body = await get("/")
    assert status == 200 and "Documentation" in json.loads(body)["message"]


async def test_service_discovery(gateway):
    get, _, _ = gateway
    status, headers, _ = await get("/")
    assert (status, headers["location"]) == (307, "/admin")
    status, _, body = await get("/?view=legacy")
    assert status == 200 and "https://" in json.loads(body)["message"]
    status, headers, body = await get("/v1")
    assert status == 404 and headers["content-type"].startswith("text/html")
    assert b"404 Not Found" in body
    status, _, body = await get("/health", auth=False)
    assert status == 200 and "versions" in json.loads(body)
    status, _, body = await get("/health?view=legacy", auth=False)
    assert status == 200 and json.loads(body) == {"status": "healthy"}
    for path in (
        "/?view=legacy",
        "/v1",
        "/version",
        "/models",
        "/models/group%2Fvisible",
        "/v1/models/group%2Fvisible",
    ):
        assert (await get(path, auth=False))[0] == 401


async def test_version_respects_release_check_setting(gateway, monkeypatch):
    get, config, _ = gateway
    check = AsyncMock(
        return_value={
            "latest": {"gateway": "99.0"},
            "updates": {"gateway": "99.0"},
            "install": {"command": "pip install --upgrade llm-rosetta-gateway==99.0"},
        }
    )
    monkeypatch.setattr(updates, "check", check)
    status, _, body = await get("/version")
    version = json.loads(body)
    assert status == 200 and version["version"] == updates.running_versions()["gateway"]
    assert version["latest"] is None and version["up_to_date"] is None
    check.assert_not_awaited()
    config.update_check = True
    _, _, body = await get("/version")
    version = json.loads(body)
    assert version["latest"] == "99.0" and version["up_to_date"] is False
    assert "llm-rosetta-gateway" in version["install_command"]


async def test_model_aliases_and_scoped_detail(gateway):
    get, _, token = gateway
    status, _, body = await get("/v1/models")
    listing = json.loads(body)
    assert status == 200 and listing["object"] == "list"
    [entry] = listing["data"]
    assert entry["id"] == "group/visible"
    for prefix in ("/models", "/v1/models"):
        status, _, body = await get(prefix)
        assert status == 200 and json.loads(body) == listing
        status, _, body = await get(prefix + "/group%2Fvisible")
        assert status == 200 and json.loads(body) == entry
        for name in ("hidden", "missing"):
            status, _, body = await get(prefix + "/" + name)
            assert status == 404 and json.loads(body)["error"] == {
                "message": f"The model '{name}' does not exist",
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }
    status, _, body = await get("/v1/models", headers={"x-goog-api-key": token})
    assert (
        status == 200
        and json.loads(body)["models"][0]["name"] == "models/group/visible"
    )
