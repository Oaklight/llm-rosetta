"""Shim-declared intrinsic tools: expression and cross-format translation.

A provider opts into intrinsic (server-hosted) tools by declaring them in its
shim (``ToolsConfig.intrinsic_tools``).  Native formats declare them natively;
OpenAI Chat, which has no native server tools, may declare them either by tool
name (``{"type":"function","function":{"name":"web_search"}}``) or explicitly
(``{"type":"intrinsic","name":"web_search"}``).
"""

import pytest

from llm_rosetta.pipeline.enforcement import resolve_intrinsic_tools
from llm_rosetta.converters.llm.messages import MessagesConverter
from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.converters.llm.google_interactions import GoogleInteractionsConverter
from llm_rosetta.converters.llm.chat_completions import ChatCompletionsConverter
from llm_rosetta.converters.llm.open_responses import OpenAIResponsesConverter
from llm_rosetta.ir.tools.intrinsic import (
    get_definition_kind,
    make_intrinsic_tool_definition,
)
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.shims import resolve_shim
from llm_rosetta.contracts.shim import ProviderShim, ToolsConfig
from _moved_vendors import load_providers_with_moved

# The vendors these tests read moved to contrib (#1660); their frozen copies
# are registered for every test here.
pytestmark = pytest.mark.usefixtures("moved_vendors")


def _shim(base, kinds):
    return ProviderShim(
        name="test", format=base, tools=ToolsConfig(intrinsic_tools=tuple(kinds))
    )


# ── Source recognition (native declarations → IR intrinsic) ─────────────


class TestSourceRecognition:
    def test_anthropic_web_search(self):
        ir = MessagesConverter().tool_ops.p_tool_definition_to_ir(
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}
        )
        assert ir["type"] == "intrinsic"
        assert get_definition_kind(ir) == "web_search"

    def test_anthropic_code_execution(self):
        ir = MessagesConverter().tool_ops.p_tool_definition_to_ir(
            {"type": "code_execution_20250522", "name": "code_execution"}
        )
        assert ir["type"] == "intrinsic"
        assert get_definition_kind(ir) == "code_execution"

    def test_anthropic_plain_function_unaffected(self):
        ir = MessagesConverter().tool_ops.p_tool_definition_to_ir(
            {"name": "get_weather", "input_schema": {}}
        )
        assert ir["type"] == "function"

    def test_responses_web_search(self):
        ir = OpenAIResponsesConverter().tool_ops.p_tool_definition_to_ir(
            {"type": "web_search"}
        )
        assert ir["type"] == "intrinsic"
        assert get_definition_kind(ir) == "web_search"

    def test_responses_code_interpreter(self):
        ir = OpenAIResponsesConverter().tool_ops.p_tool_definition_to_ir(
            {"type": "code_interpreter"}
        )
        assert get_definition_kind(ir) == "code_interpreter"

    def test_google_code_execution(self):
        ir = GoogleGenerateConverter().tool_ops.p_tool_definition_to_ir(
            {"code_execution": {}}
        )
        assert ir["type"] == "intrinsic"
        assert get_definition_kind(ir) == "code_execution"

    def test_google_search(self):
        ir = GoogleGenerateConverter().tool_ops.p_tool_definition_to_ir(
            {"google_search": {}}
        )
        assert get_definition_kind(ir) == "google_search"

    def test_gi_google_search(self):
        ir = GoogleInteractionsConverter().tool_ops.p_tool_to_ir(
            {"type": "google_search"}
        )
        assert ir["type"] == "intrinsic"
        assert get_definition_kind(ir) == "google_search"

    def test_chat_explicit_intrinsic(self):
        ir = ChatCompletionsConverter().tool_ops.p_tool_definition_to_ir(
            {"type": "intrinsic", "name": "web_search"}
        )
        assert ir["type"] == "intrinsic"
        assert get_definition_kind(ir) == "web_search"

    def test_chat_plain_function_not_promoted_at_source(self):
        ir = ChatCompletionsConverter().tool_ops.p_tool_definition_to_ir(
            {"type": "function", "function": {"name": "web_search"}}
        )
        # Bare-name promotion happens later, driven by the target shim.
        assert ir["type"] == "function"


# ── Target emission (IR intrinsic → native) ─────────────────────────────


class TestTargetEmission:
    def _ir(self, kind):
        return make_intrinsic_tool_definition(kind)

    def test_anthropic(self):
        out = MessagesConverter().tool_ops.ir_tool_definition_to_p(
            self._ir("web_search")
        )
        assert out == {"type": "web_search_20250305", "name": "web_search"}

    def test_anthropic_unsupported_dropped(self):
        assert (
            MessagesConverter().tool_ops.ir_tool_definition_to_p(
                self._ir("google_maps")
            )
            == {}
        )

    def test_responses(self):
        out = OpenAIResponsesConverter().tool_ops.ir_tool_definition_to_p(
            self._ir("web_search")
        )
        assert out == {"type": "web_search"}

    def test_google(self):
        out = GoogleGenerateConverter().tool_ops.ir_tool_definition_to_p(
            self._ir("code_execution")
        )
        assert out == {"code_execution": {}}

    @pytest.mark.parametrize("kind", ["url_context", "google_maps"])
    def test_google_context_tools(self, kind):
        out = GoogleGenerateConverter().tool_ops.ir_tool_definition_to_p(self._ir(kind))
        assert out == {kind: {}}

    def test_gi(self):
        out = GoogleInteractionsConverter().tool_ops.ir_tool_definition_to_p(
            self._ir("google_search")
        )
        assert out == {"type": "google_search"}

    def test_chat_drops(self):
        assert (
            ChatCompletionsConverter().tool_ops.ir_tool_definition_to_p(
                self._ir("web_search")
            )
            == {}
        )


# ── Shim gating (resolve_intrinsic_tools) ───────────────────────────────


class TestResolve:
    def test_drops_unsupported_kind(self):
        ir = {"tools": [make_intrinsic_tool_definition("web_search")]}
        out = resolve_intrinsic_tools(
            ir, shim=_shim("google_generate", ["code_execution"])
        )
        assert out["tools"] == []

    def test_keeps_supported_kind(self):
        ir = {"tools": [make_intrinsic_tool_definition("web_search")]}
        out = resolve_intrinsic_tools(ir, shim=_shim("messages", ["web_search"]))
        assert len(out["tools"]) == 1
        assert get_definition_kind(out["tools"][0]) == "web_search"

    def test_no_shim_drops_intrinsic(self):
        ir = {"tools": [make_intrinsic_tool_definition("web_search")]}
        out = resolve_intrinsic_tools(ir, shim=None)
        assert out["tools"] == []

    def test_shim_name_resolves_here_too(self):
        """A shim *name* is resolved in the gate itself, like the siblings.

        Pins this branch on its own: the pipeline also hands over an object, so
        the end-to-end case would stay green if this half were deleted as
        looking unreachable.  ``enforce_custom_tools`` and ``enforce_reasoning``
        resolve names the same way.
        """
        ir = {"tools": [make_intrinsic_tool_definition("web_search")]}
        out = resolve_intrinsic_tools(ir, shim="anthropic--messages")
        assert len(out["tools"]) == 1
        assert get_definition_kind(out["tools"][0]) == "web_search"

    def test_unresolvable_shim_name_is_no_shim(self):
        ir = {"tools": [make_intrinsic_tool_definition("web_search")]}
        out = resolve_intrinsic_tools(ir, shim="not-a-registered-shim")
        assert out["tools"] == []

    def test_same_format_untouched(self):
        ir = {"tools": [make_intrinsic_tool_definition("web_search")]}
        out = resolve_intrinsic_tools(ir, shim=None, same_format=True)
        assert out is ir

    def test_promotes_bare_name_when_allowed(self):
        ir = {
            "tools": [
                {
                    "type": "function",
                    "name": "web_search",
                    "description": "",
                    "parameters": {},
                }
            ]
        }
        out = resolve_intrinsic_tools(
            ir, shim=_shim("messages", ["web_search"]), allow_name_promotion=True
        )
        assert get_definition_kind(out["tools"][0]) == "web_search"
        assert out["tools"][0]["type"] == "intrinsic"

    def test_no_promote_when_disallowed(self):
        ir = {"tools": [{"type": "function", "name": "web_search", "parameters": {}}]}
        out = resolve_intrinsic_tools(ir, shim=_shim("messages", ["web_search"]))
        assert out["tools"][0]["type"] == "function"

    def test_promote_only_supported_names(self):
        ir = {"tools": [{"type": "function", "name": "get_weather", "parameters": {}}]}
        out = resolve_intrinsic_tools(
            ir, shim=_shim("messages", ["web_search"]), allow_name_promotion=True
        )
        assert out["tools"][0]["type"] == "function"


# ── End-to-end pipeline ─────────────────────────────────────────────────


class TestPipeline:
    def test_anthropic_web_search_to_google_is_dropped(self):
        """Anthropic web_search → google: google has no web_search kind."""
        pipe = ConversionPipeline(
            "messages",
            "google_generate",
            target_shim=_shim("google_generate", ["code_execution", "google_search"]),
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            }
        )
        tools = body.get("tools") or body.get("config", {}).get("tools") or []
        assert all("web_search" not in str(t) for t in tools)

    def test_anthropic_code_execution_to_google_maps(self):
        """Anthropic code_execution → google emits google's code_execution."""
        pipe = ConversionPipeline(
            "messages",
            "google_generate",
            target_shim=_shim("google_generate", ["code_execution", "google_search"]),
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {"type": "code_execution_20250522", "name": "code_execution"}
                ],
            }
        )
        tools = body.get("tools") or body.get("config", {}).get("tools") or []
        assert {"code_execution": {}} in tools

    def test_chat_bare_name_promoted_via_target_shim(self):
        pipe = ConversionPipeline(
            "chat_completions",
            "messages",
            target_shim=_shim("messages", ["web_search"]),
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "web_search", "parameters": {}},
                    }
                ],
            }
        )
        assert {"type": "web_search_20250305", "name": "web_search"} in body["tools"]

    def test_no_shim_no_intrinsic(self):
        """Without a shim the provider supports nothing intrinsic."""
        pipe = ConversionPipeline("chat_completions", "messages")
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "web_search", "parameters": {}},
                    }
                ],
            }
        )
        tools = body.get("tools") or []
        # No promotion, no native server tool: the tool stays a plain
        # function named web_search (Anthropic form has no "type").
        assert tools and all(
            "web_search_20250305" not in str(t) and t.get("type") != "intrinsic"
            for t in tools
        )

    def test_shim_name_behaves_like_a_shim_object(self):
        """A shim passed by *name* resolves, not only a shim object.

        ``gateway/proxy.py`` builds the pipeline with ``target_shim=route.shim_name``
        — a name.  Reading shim attributes off that string found nothing, so every
        intrinsic definition was dropped on gateway requests; the library path,
        which passes an object, was unaffected.
        """
        body = {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "code_execution_20250522", "name": "code_execution"}],
        }
        by_name = ConversionPipeline(
            "messages", "google_generate", target_shim="google--google_generate"
        ).convert_request(dict(body))
        by_object = ConversionPipeline(
            "messages",
            "google_generate",
            target_shim=resolve_shim("google--google_generate"),
        ).convert_request(dict(body))
        named_tools = (
            by_name.get("tools") or by_name.get("config", {}).get("tools") or []
        )
        assert {"code_execution": {}} in named_tools
        assert by_name == by_object

    def test_shim_name_still_drops_an_undeclared_kind(self):
        """Resolving the name must not become a blanket keep."""
        pipe = ConversionPipeline(
            "messages", "google_generate", target_shim="google--google_generate"
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            }
        )
        tools = body.get("tools") or body.get("config", {}).get("tools") or []
        assert all("web_search" not in str(t) for t in tools)

    def test_minimax_lane_keeps_and_emits_web_search(self):
        """The declaration is load-bearing on the wire, not only in the yaml.

        ``minimax--messages`` declares ``web_search``, so the pass keeps it and
        the messages writer emits the server-tool shape without a warning.  A
        test that only asserted the yaml value would stay green if the pass or
        the writer stopped honouring it.
        """
        pipe = ConversionPipeline(
            "open_responses", "messages", target_shim="minimax--messages"
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "input": "hi",
                "tools": [{"type": "web_search"}],
            }
        )

        assert {"type": "web_search_20250305", "name": "web_search"} in body["tools"]
        assert pipe.warnings == []

    def test_minimax_open_responses_lane_keeps_and_emits_web_search(self):
        """The Responses lane declares web_search and emits it as-is.

        Measured live 2026-12-26 against api.minimaxi.com/v1/responses: the
        lane returns a real ``web_search_call`` on every model it serves.
        """
        pipe = ConversionPipeline(
            "messages", "open_responses", target_shim="minimax--open_responses"
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            }
        )

        assert {"type": "web_search"} in body["tools"]
        assert pipe.warnings == []

    def test_google_generate_lane_keeps_context_tools(self):
        """Google generate keeps the declaration-only url_context and maps."""
        for kind in ("url_context", "google_maps"):
            pipe = ConversionPipeline(
                "google_interactions",
                "google_generate",
                target_shim="google--google_generate",
            )
            body = pipe.convert_request(
                {
                    "model": "m",
                    "input": "hi",
                    "tools": [{"type": kind}],
                }
            )

            assert {kind: {}} in body["tools"]
            assert pipe.warnings == []

    def test_opencode_lane_drops_and_reports_web_search(self):
        """The same request against an undeclared lane loses the tool loudly."""
        # Source and target must differ: a same-format conversion keeps its own
        # native declarations untouched, which would hide the gate.
        pipe = ConversionPipeline(
            "messages",
            "open_responses",
            target_shim="opencode--open_responses",
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            }
        )

        assert not any("web_search" in str(t) for t in body.get("tools") or [])
        assert any("web_search" in warning for warning in pipe.warnings)

    def test_promotion_follows_the_source_converter_flag(self, monkeypatch):
        """Promotion is read off the source converter, not the format name.

        Only Chat Completions lacks native server tools today, so the two
        derivations coincide on every shipped format; flipping the flag on the
        converter shows which one the pipeline actually consults.
        """
        monkeypatch.setattr(
            ChatCompletionsConverter, "_SUPPORTS_NATIVE_SERVER_TOOLS", True
        )
        pipe = ConversionPipeline(
            "chat_completions",
            "messages",
            target_shim=_shim("messages", ["web_search"]),
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "web_search", "parameters": {}},
                    }
                ],
            }
        )
        assert not any(
            t.get("type") == "web_search_20250305" for t in body.get("tools") or []
        )

    def test_shim_spelled_chat_source_promotes_too(self):
        """A chat-completions *shim* source promotes, not just the bare name.

        The old rule compared the literal canonical name, so
        ``deepseek--chat_completions`` did not promote while ``chat_completions``
        did — the same format, the same converter, and just as unable to name a
        server tool.  Only reachable when the target shim declares the kind.
        """
        pipe = ConversionPipeline(
            "deepseek--chat_completions",
            "messages",
            target_shim=_shim("messages", ["web_search"]),
        )
        body = pipe.convert_request(
            {
                "model": "m",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "web_search", "parameters": {}},
                    }
                ],
            }
        )
        assert {"type": "web_search_20250305", "name": "web_search"} in body["tools"]


class TestShimEmitConsistency:
    """Every kind a shim declares must be emittable by the target converter.

    Otherwise ``resolve_intrinsic_tools`` accepts a kind as supported and the
    target converter then silently drops it at emit time (review feedback on
    PR #878: `file_search` was declared for openai_responses but had no emit
    entry).
    """

    def _shim_kinds(self, name):
        """The kinds a shim declares, by its registered name.

        An absent name is a failure, not an empty declaration: a subset check
        against ``set()`` passes on absence, so a shim that stops loading or
        gets renamed would satisfy every test in this class.
        """

        shims = {s.name: s for s in load_providers_with_moved()}
        assert name in shims, f"{name} is not a loaded shim: {sorted(shims)}"
        return set(shims[name].tools.intrinsic_tools)

    def test_anthropic(self):
        from llm_rosetta.converters.llm.messages.tool_ops import (
            _ANTHROPIC_INTRINSIC_TOOLS,
        )

        assert self._shim_kinds("anthropic--messages") <= set(
            _ANTHROPIC_INTRINSIC_TOOLS
        )

    def test_openai_responses(self):
        from llm_rosetta.converters.llm.open_responses.tool_ops import (
            _RESPONSES_INTRINSIC_TOOLS,
        )

        assert self._shim_kinds("openai--open_responses") <= set(
            _RESPONSES_INTRINSIC_TOOLS
        )

    def test_chatgpt_responses(self):
        """One hosted tool is declared, because the plan route serves one.

        The record is in
        ``packages/llm-rosetta/src/llm_rosetta/shims/builtin/``
        ``chatgpt/llm/provider.yaml``: the plan route
        rejects `code_interpreter`, `file_search`, image generation, computer
        use, hosted MCP and `tool_search` (the shim records the outcome but no
        date, so it is the shim — not this docstring — that is the source).
        A second kind here would make `resolve_intrinsic_tools` keep a server
        tool the route refuses.
        """
        from llm_rosetta.converters.llm.open_responses.tool_ops import (
            _RESPONSES_INTRINSIC_TOOLS,
        )

        declared = self._shim_kinds("chatgpt--open_responses")
        assert declared == {"web_search"}
        assert declared <= set(_RESPONSES_INTRINSIC_TOOLS)

    def test_minimax_messages(self):
        """MiniMax's Anthropic lane runs web search; code execution is not declared.

        Measured live 2026-10-23: a `web_search_20250305` declaration comes
        back with `server_tool_use` + `web_search_tool_result` blocks, while
        `code_execution_20250522` is rejected for having no schema.
        """
        from llm_rosetta.converters.llm.messages.tool_ops import (
            _ANTHROPIC_INTRINSIC_TOOLS,
        )

        declared = self._shim_kinds("minimax--messages")
        assert declared == {"web_search"}
        assert declared <= set(_ANTHROPIC_INTRINSIC_TOOLS)

    def test_minimax_open_responses(self):
        """MiniMax's Responses lane runs web_search on every live model.

        Measured live 2026-12-26 against api.minimaxi.com/v1/responses:
        MiniMax-M4, M4-Highspeed, M3.1-Flash, M3 and DeepSeek-Flash each
        returned a ``web_search_call`` with its query.  ``code_interpreter``
        and ``image_generation`` are accepted but never called, so only
        ``web_search`` is declared.
        """
        from llm_rosetta.converters.llm.open_responses.tool_ops import (
            _RESPONSES_INTRINSIC_TOOLS,
        )

        declared = self._shim_kinds("minimax--open_responses")
        assert declared == {"web_search"}
        assert declared <= set(_RESPONSES_INTRINSIC_TOOLS)

    def test_volcengine_open_responses(self):
        """ARK's Responses lane runs web_search on account-activated models.

        Measured live 2026-12-26: `deepseek-v4-1-flash-261214`,
        `deepseek-v4-pro-ga-260813`, `doubao-seed-2-1-pro-260915`,
        `doubao-seed-2-1-lite-260915` and `glm-5-2-260617` return a real
        `web_search_call` item; unopened models answer 404 `ModelNotOpen` and
        `code_interpreter` / `image_generation` answer 400 unknown tool type.
        """
        from llm_rosetta.converters.llm.open_responses.tool_ops import (
            _RESPONSES_INTRINSIC_TOOLS,
        )

        declared = self._shim_kinds("volcengine--open_responses")
        assert declared == {"web_search"}
        assert declared <= set(_RESPONSES_INTRINSIC_TOOLS)

    def test_google(self):
        """Exactly the four kinds generateContent was measured to execute.

        Measured live 2026-12-26 against generativelanguage.googleapis.com:
        ``url_context`` and ``google_maps`` answer 200 and run on
        gemini-3.5-flash, 3.5-flash-lite, 3.6-flash, 3.7-flash and
        3.8-flash — ``url_context`` through ``urlContextMetadata``
        (URL_RETRIEVAL_STATUS_SUCCESS) and a grounding web chunk, and
        ``google_maps`` through a grounding ``maps`` chunk with its placeId.
        Pinned as an equality so re-adding a refused kind fails here.
        """
        from llm_rosetta.converters.llm.google_generate.tool_ops import (
            _INTRINSIC_TOOL_KEYS,
        )

        declared = self._shim_kinds("google--google_generate")
        assert declared == {
            "code_execution",
            "google_search",
            "url_context",
            "google_maps",
        }
        assert declared <= set(_INTRINSIC_TOOL_KEYS.values())

    def test_google_interactions(self):
        """Exactly the four kinds the Gemini API was measured to execute.

        Measured live 2026-11-08 against generativelanguage.googleapis.com:
        `file_search` answers 400 (the wire type needs `stores`, which the
        converter does not emit) and `retrieval` answers 400 ("not supported
        for 'tools[0].type' on the Gemini API, it is allowed on the Gemini
        Enterprise Agent Platform"); `google_search`, `code_execution`,
        `url_context` and `google_maps` each return their `*_call` + `*_result`
        steps.  Pinned as an equality so re-adding a refused kind fails here.
        """
        from llm_rosetta.converters.llm.google_interactions.tool_ops import (
            _GI_INTRINSIC_TOOLS,
        )

        declared = self._shim_kinds("google--google_interactions")
        assert declared == {
            "google_search",
            "code_execution",
            "url_context",
            "google_maps",
        }
        assert declared <= set(_GI_INTRINSIC_TOOLS)


class TestUnsupportedKindNotCachedAsEmpty:
    """A dropped (`{}`) tool must not resurface on a cache hit (PR #878 review).

    The tool-conversion cache never stores a falsy result — a declined tool is
    not cached, so its report happens again on every call.  This pins that: a
    repeat call keeps returning nothing instead of a stale truthy entry.
    """

    def _calls(self, converter, tool, n=3):
        return [converter._get_cached_ir_tools_to_p([tool]) for _ in range(n)]

    def test_unsupported_intrinsic_stays_dropped(self):
        out = self._calls(
            MessagesConverter(), make_intrinsic_tool_definition("google_maps")
        )
        assert all(o == [] for o in out), out

    def test_chat_drops_intrinsic_every_time(self):
        out = self._calls(
            ChatCompletionsConverter(), make_intrinsic_tool_definition("web_search")
        )
        assert all(o == [] for o in out), out

    def test_supported_still_emits_every_time(self):
        out = self._calls(
            MessagesConverter(), make_intrinsic_tool_definition("web_search")
        )
        assert all(
            o == [{"type": "web_search_20250305", "name": "web_search"}] for o in out
        )


class TestSameFormatNativeRoundTrip:
    """A kind that needs config (file_search) round-trips same-provider via the
    preserved native payload, even though it has no synthetic emit entry."""

    def test_responses_file_search_roundtrip(self):
        conv = OpenAIResponsesConverter()
        tool = {"type": "file_search", "vector_store_ids": ["vs_123"]}
        ir = conv.tool_ops.p_tool_definition_to_ir(tool)
        assert ir["type"] == "intrinsic"
        out = conv.tool_ops.ir_tool_definition_to_p(ir)
        assert out == tool
