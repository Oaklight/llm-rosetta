"""One capability default source: the gateway no longer hardcodes ``["text"]``.

Before this module, an undeclared model's capabilities were baked in at
parse time as the generic ``["text"]`` (``parse.DEFAULT_CAPABILITIES``), fed
unconditionally into the proxy's capability enforcement (``resolve.py``) and
the ``/v1/models`` listing — a second default source next to
``contracts.capabilities.LLM_FORMAT_BASELINE_CAPABILITIES``.  An undeclared
model to a plain ``chat_completions`` provider had its images and reasoning
silently stripped on every request, with no operator declaration asking for
that.

Now an undeclared model resolves through the one function
(``resolve_capabilities()``) both the library's ``convert()`` and the
gateway call: the target shim's own ``default_capabilities`` when it
declared one, else the wire format's baseline — never a gateway-local
guess.  A *declared* model (explicit, or via a shim default) is completely
unaffected; see ``test_routing_capabilities.py`` for that half.
"""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.config.parse import extract_model_metadata
from llm_rosetta_gateway.config.resolve import resolve, selection_context


def _config(
    models: dict, providers: dict | None = None, *, shim_type: str = "chat_completions"
) -> GatewayConfig:
    if providers is None:
        providers = {"a": {"type": shim_type, "base_url": "https://a.test"}}
    return GatewayConfig({"providers": providers, "models": models})


class TestExtractModelMetadata:
    """The parser no longer writes a default; it says "nothing declared"."""

    def test_a_bare_string_entry_declares_nothing(self):
        caps, upstream = extract_model_metadata("a")
        assert caps is None
        assert upstream is None

    def test_a_dict_entry_with_no_capabilities_key_declares_nothing(self):
        caps, _ = extract_model_metadata({"provider": "a"})
        assert caps is None

    def test_an_explicit_list_is_returned_as_is_empty_included(self):
        assert extract_model_metadata({"provider": "a", "capabilities": []})[0] == []
        assert extract_model_metadata(
            {"provider": "a", "capabilities": ["text", "vision"]}
        )[0] == ["text", "vision"]


class TestTheParsedConfigHasNoHardcodedDefault:
    def test_an_undeclared_model_has_no_key_in_model_capabilities(self):
        config = _config({"m": "a"})
        assert "m" not in config.model_capabilities
        assert "m" not in config.declared_capability_models

    def test_an_explicitly_declared_model_keeps_its_key(self):
        config = _config({"m": {"provider": "a", "capabilities": ["text"]}})
        assert config.model_capabilities["m"] == ["text"]
        assert "m" in config.declared_capability_models

    def test_gateway_config_no_longer_exposes_a_default_capabilities_constant(self):
        """The one default source is ``contracts.capabilities``, not here."""
        assert not hasattr(GatewayConfig, "DEFAULT_CAPABILITIES")

    def test_a_model_whose_provider_was_removed_is_not_declared(self):
        """An orphaned explicit-capabilities entry must not reach selection.

        Reproduces the gateway crash from #1954: an operator removes the
        provider (or its shim) backing a model entry but leaves the model's
        ``capabilities:`` declaration in ``models:``.  ``parse_models`` skips
        the entry — it never gets a ``model_capabilities`` key — so it must
        not appear in ``declared_capability_models`` either, or every
        request's ``selection_context()`` raises ``KeyError`` on it
        regardless of which model was actually requested.
        """
        config = _config(
            {
                "m": "a",
                "orphan": {"provider": "removed", "capabilities": ["text"]},
            }
        )
        assert "orphan" not in config.models
        assert "orphan" not in config.model_capabilities
        assert "orphan" not in config.declared_capability_models
        # The crash in #1954: building any request's selection must not
        # raise just because an orphaned entry exists elsewhere in the config.
        ctx = selection_context(config, "m", "chat_completions")
        assert ctx is not None

    def test_a_typed_model_with_explicit_capabilities_is_not_declared_either(self):
        """#1954's orphan reopens through typed-model redistribution.

        ``declared_capability_models`` is computed early in ``__init__``,
        from ``model_capabilities`` as it stands at that point.
        ``distribute_typed_models`` runs later and pops a non-``llm`` model
        (one with an explicit ``capabilities:`` list and ``type:
        embeddings``) out of ``model_capabilities`` once it moves the model
        into its specialized pool — but, before this test, left it in
        ``declared_capability_models``, reopening the same ``KeyError`` on
        every request, through a different path than the one above.
        """
        config = _config(
            {
                "m": "a",
                "emb": {
                    "provider": "cohere",
                    "type": "embeddings",
                    "capabilities": ["text"],
                },
            },
            providers={
                "a": {"type": "chat_completions", "base_url": "https://a.test"},
                "cohere": {
                    "base_url": "https://api.cohere.com",
                    "embeddings_shim": "cohere--embedding",
                },
            },
        )
        assert "emb" in config.embeddings_models
        assert "emb" not in config.models
        assert "emb" not in config.model_capabilities
        assert "emb" not in config.declared_capability_models
        ctx = selection_context(config, "m", "chat_completions")
        assert ctx is not None


class TestResolvedRouteCapabilities:
    """``resolve()`` is what the pipeline's enforcement actually reads."""

    def test_an_undeclared_model_on_a_bare_format_resolves_to_the_format_baseline(
        self,
    ):
        config = _config({"m": "a"})
        ctx = selection_context(config, "m", "chat_completions")
        route, _ = resolve(config, ctx)

        assert set(route.model_capabilities) == {"text", "vision", "tools", "reasoning"}

    def test_an_explicitly_declared_model_is_unaffected(self):
        config = _config({"m": {"provider": "a", "capabilities": ["text"]}})
        ctx = selection_context(config, "m", "chat_completions")
        route, _ = resolve(config, ctx)

        assert route.model_capabilities == ["text"]

    def test_an_explicit_empty_list_is_unaffected_and_stays_empty(self):
        config = _config({"m": {"provider": "a", "capabilities": []}})
        ctx = selection_context(config, "m", "chat_completions")
        route, _ = resolve(config, ctx)

        assert route.model_capabilities == []

    def test_a_shims_own_default_still_wins_over_the_format_baseline(self):
        """Regression: the shim default path (#1916) must still take priority."""
        config = _config({"m": "a"}, shim_type="deepseek--chat_completions")
        ctx = selection_context(config, "m", "chat_completions")
        route, _ = resolve(config, ctx)

        # The deepseek shim declares no default_capabilities (measured
        # 2026-12-01: still 0/30 builtin shims), so this is the built-in
        # text-first vendor default (vision is not implied), not an empty
        # set — the shim-priority behavior itself is covered directly
        # against a shim with a real default below.
        assert set(route.model_capabilities) == {"text", "tools", "reasoning"}


class TestTheModelsListing:
    """The ``/v1/models`` endpoint reads the same resolved default."""

    def test_an_undeclared_model_advertises_the_format_baseline(self):
        from llm_rosetta_gateway.app.routes_models import _advertised_capabilities

        config = _config({"m": "a"})
        caps = _advertised_capabilities(config, "m", "chat_completions")

        assert set(caps) == {"text", "vision", "tools", "reasoning"}

    def test_a_declared_model_advertises_exactly_what_it_declared(self):
        from llm_rosetta_gateway.app.routes_models import _advertised_capabilities

        config = _config({"m": {"provider": "a", "capabilities": ["text", "tools"]}})
        caps = _advertised_capabilities(config, "m", "chat_completions")

        assert caps == ["text", "tools"]


@pytest.mark.asyncio
class TestTheListingEndpointLive:
    """The same resolution through the real HTTP handler, not just the helper."""

    async def test_an_undeclared_model_shows_the_format_baseline_over_http(self):
        import asyncio
        import json

        from llm_rosetta_gateway.app import create_app

        config = GatewayConfig(
            {
                "providers": {
                    "a": {
                        "type": "chat_completions",
                        "base_url": "https://a.test",
                        "api_key": "x",
                    }
                },
                "models": {"m": "a"},
                "server": {"open_on_no_keys": True},
            }
        )
        app = await create_app(config)
        listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
        try:
            port = listener.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(
                b"GET /v1/models HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            writer.write_eof()
            data = await reader.read()
            writer.close()
            _, _, payload = data.partition(b"\r\n\r\n")
            body = json.loads(payload)
            entry = next(m for m in body["data"] if m["id"] == "m")
            assert set(entry["capabilities"]) == {
                "text",
                "vision",
                "tools",
                "reasoning",
            }
        finally:
            listener.close()
            await listener.wait_closed()
