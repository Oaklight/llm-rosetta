"""The Gemini lane accepts ``/v1`` and ``/v1beta`` inbound (#1936).

Google serves both versions with the same core shapes, and the latest
``google-genai`` SDKs default to ``v1`` — so a client pointed at the gateway
with nothing but ``base_url`` sends ``/v1/...``.  Each Gemini route is
therefore registered under both prefixes, running the same handler; the
upstream call is unchanged (the shim's own template, ``v1beta`` today).

Two paths cannot be a plain alias because another vendor's surface owns the
same ``/v1`` URL: the model listing and two batch-job reads.  Those dispatch
on ``x-goog-api-key``, the credential header a Google client always sends.

These tests pin the path helper, the behavior on the wire (a ``/v1`` request
reaches the upstream on the ``v1beta`` path the catalog builds, and the shared
paths split by client), and — as a guard — that every registered ``/v1beta``
route has a ``/v1`` twin, so a future Gemini route cannot forget its alias.
"""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.app.google_versions import (
    GOOGLE_API_VERSIONS,
    google_route_paths,
)
from llm_rosetta_gateway.config import GatewayConfig

from .batch_harness import (
    google_provider,
    openai_provider,
    raw_config,
    serve,
)

GOOGLE_HEADERS = {"x-goog-api-key": "client-key"}


class TestThePathHelper:
    def test_a_beta_path_gets_a_v1_twin(self):
        assert google_route_paths("/v1beta/models/<path:model_path>") == (
            "/v1beta/models/<path:model_path>",
            "/v1/models/<path:model_path>",
        )

    @pytest.mark.parametrize(
        "path",
        ["/v1/chat/completions", "/v1/messages", "/v1/models", "/health"],
    )
    def test_every_other_path_is_unchanged(self, path):
        assert google_route_paths(path) == (path,)

    def test_the_accepted_versions_are_v1_and_v1beta(self):
        assert GOOGLE_API_VERSIONS == ("v1", "v1beta")


class TestOnTheWire:
    @pytest.mark.asyncio
    async def test_a_v1_batch_create_reaches_the_upstream_on_v1beta(
        self, batch_upstream
    ):
        fake, url = batch_upstream
        async with serve(raw_config(("G", google_provider(url)))) as served:
            status, _, answer = await served.json_request(
                "POST", "/v1/models/gemini-2.5-flash:batchGenerateContent", {}
            )
        assert (status, answer["name"]) == (200, "batches/op-1")
        assert fake.requests[-1].parsed_path == (
            "/v1beta/models/gemini-2.5-flash:batchGenerateContent"
        )

    @pytest.mark.asyncio
    async def test_a_google_client_reads_a_batch_job_at_v1(self, batch_upstream):
        fake, url = batch_upstream
        async with serve(raw_config(("G", google_provider(url)))) as served:
            status, _, answer = await served.json_request(
                "GET", "/v1/batches/op-1", headers=GOOGLE_HEADERS
            )
            assert (status, answer["name"]) == (200, "batches/op-1")
            assert fake.requests[-1].parsed_path == "/v1beta/batches/op-1"

            status, _, _ = await served.json_request(
                "GET", "/v1/batches", headers=GOOGLE_HEADERS
            )
            assert status == 200
            assert fake.requests[-1].parsed_path == "/v1beta/batches"

    @pytest.mark.asyncio
    async def test_the_shared_paths_split_by_client(self, batch_upstream):
        """A Google client and an OpenAI one read the same URL differently."""
        fake, url = batch_upstream
        raw = raw_config(("G", google_provider(url)), ("OA", openai_provider(url)))
        async with serve(raw) as served:
            status, _, payload = await served.json_request("GET", "/v1/batches/batch-1")
            assert (status, payload["id"]) == (200, "batch-1")
            assert fake.requests[-1].headers["Authorization"] == "Bearer OA-key"

            status, _, payload = await served.json_request(
                "GET", "/v1/batches/op-1", headers=GOOGLE_HEADERS
            )
            assert (status, payload["name"]) == (200, "batches/op-1")
            assert fake.requests[-1].parsed_path == "/v1beta/batches/op-1"

    @pytest.mark.asyncio
    async def test_the_model_listing_splits_by_client(self, batch_upstream):
        _, url = batch_upstream
        raw = raw_config(
            ("G", google_provider(url)),
            models={"gemini-alias": {"provider": "G"}},
        )
        async with serve(raw) as served:
            status, _, openai_shaped = await served.json_request("GET", "/v1/models")
            assert status == 200
            assert "data" in openai_shaped

            status, _, google_shaped = await served.json_request(
                "GET", "/v1/models", headers=GOOGLE_HEADERS
            )
            assert status == 200
            assert google_shaped["models"][0]["name"] == "models/gemini-alias"

    @pytest.mark.asyncio
    async def test_the_beta_paths_still_work(self, batch_upstream):
        """A google-genai 2.x client (default v1beta) must not regress."""
        fake, url = batch_upstream
        async with serve(raw_config(("G", google_provider(url)))) as served:
            status, _, _ = await served.json_request(
                "POST", "/v1beta/models/gemini-2.5-flash:batchGenerateContent", {}
            )
            assert status == 200
            status, _, _ = await served.json_request("GET", "/v1beta/batches/op-1")
            assert status == 200


class TestEveryGeminiRouteHasATwin:
    """The guard: a new Gemini route cannot forget its ``/v1`` alias."""

    @pytest.mark.asyncio
    async def test_every_v1beta_route_is_registered_under_v1_too(self):
        config = raw_config(("G", google_provider("http://127.0.0.1:1")))
        app = await create_app(GatewayConfig(config))
        # The vendored App exposes no public route listing; its table is the
        # only place the registered patterns exist.
        routes = {
            (route.pattern.pattern, frozenset(route.methods)) for route in app._routes
        }

        beta = [
            (pattern, methods)
            for pattern, methods in routes
            if pattern.startswith("^/v1beta/")
        ]
        assert beta, "no /v1beta route is registered at all"

        missing = [
            (pattern, methods)
            for pattern, methods in beta
            if (pattern.replace("^/v1beta/", "^/v1/", 1), methods) not in routes
        ]
        assert not missing, f"/v1beta routes without a /v1 twin: {missing}"
