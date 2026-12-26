"""Google generateContent's declaration-only context tools (#963).

``url_context`` and ``google_maps`` were measured live 2026-12-26 against
generativelanguage.googleapis.com: both declarations answer 200 and run, on
gemini-3.5-flash, 3.5-flash-lite, 3.6-flash, 3.7-flash and 3.8-flash.
generateContent surfaces their output as candidate metadata — a
``urlContextMetadata`` with ``URL_RETRIEVAL_STATUS_SUCCESS`` and a grounding
``web`` chunk for ``url_context``; a grounding ``maps`` chunk with its placeId
for ``google_maps`` — never as a content part, so the rows are
declaration-only and their sources read as citations.

The captured shapes come from
``tests/fixtures/google_generate_context_tools_live.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.conversion_warnings import WarningSink, recording_to
from llm_rosetta.ir.tools.intrinsic import make_intrinsic_tool_definition
from llm_rosetta.pipeline import ConversionPipeline

_LIVE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "google_generate_context_tools_live.json"
    ).read_text(encoding="utf-8")
)


def _converter() -> GoogleGenerateConverter:
    return GoogleGenerateConverter()


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("urlContext", "url_context"),
        ("url_context", "url_context"),
        ("googleMaps", "google_maps"),
        ("google_maps", "google_maps"),
    ],
)
def test_both_spellings_read_as_the_canonical_kind(key: str, kind: str) -> None:
    sink = WarningSink()
    with recording_to(sink):
        ir = _converter().request_from_provider(
            {
                "model": "m",
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "tools": [{key: {}}],
            }
        )

    (tool,) = ir["tools"]
    assert tool["type"] == "intrinsic"
    assert tool["intrinsic_kind"] == kind
    assert tool["metadata"]["_native"]["tool"] == {key: {}}
    assert sink == []


@pytest.mark.parametrize("kind", ["url_context", "google_maps"])
def test_the_definition_writes_the_wire_declaration(kind: str) -> None:
    out = _converter().tool_ops.ir_tool_definition_to_p(
        make_intrinsic_tool_definition(kind)
    )

    assert out == {kind: {}}


@pytest.mark.parametrize(
    ("key", "kind"),
    [("urlContext", "url_context"), ("googleMaps", "google_maps")],
)
def test_same_format_round_trip_restores_the_native_spelling(
    key: str, kind: str
) -> None:
    """A camelCase capture goes back out verbatim."""
    converter = _converter()
    tool = {key: {}}
    ir = converter.request_from_provider(
        {
            "model": "m",
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [tool],
        }
    )
    body, _ = converter.request_to_provider(ir)

    assert (body.get("tools") or body.get("config", {}).get("tools")) == [tool]


@pytest.mark.parametrize(
    ("case", "expected_chunk_type"),
    [("url_context", "web"), ("google_maps", "maps")],
)
def test_the_live_metadata_reads_as_a_citation(
    case: str, expected_chunk_type: str
) -> None:
    response = {"candidates": [_LIVE[case]["candidate"]]}

    ir = _converter().response_from_provider(response)

    message = cast(dict[str, Any], ir["choices"][0]["message"])
    parts = cast(list[dict[str, Any]], message["content"])
    citations = [p for p in parts if p.get("type") == "citation"]
    assert citations, parts
    chunk = _LIVE[case]["candidate"]["groundingMetadata"]["groundingChunks"][0]
    source = chunk[expected_chunk_type]
    citation = citations[0]
    assert citation["url"] == source["uri"]
    google = cast(dict[str, Any], citation["provider_metadata"]["google"])
    assert google["_chunk_type"] == expected_chunk_type
    if expected_chunk_type == "maps":
        assert google["placeId"] == "ChIJLU7jZClu5kcR4PcOOO6p3I0"
        metadata = cast(dict[str, Any], message["provider_metadata"])
        assert cast(dict[str, Any], metadata["google"])["web_search_queries"] == [
            "Eiffel Tower, Paris"
        ]


class TestThroughThePipeline:
    @pytest.mark.parametrize(
        ("kind", "body_tools"),
        [
            ("url_context", [{"url_context": {}}]),
            ("google_maps", [{"google_maps": {}}]),
        ],
    )
    def test_google_interactions_to_google_generate_emits_the_declaration(
        self, kind: str, body_tools: list[dict[str, Any]]
    ) -> None:
        pipe = ConversionPipeline(
            "google_interactions",
            "google_generate",
            target_shim="google--google_generate",
        )

        body = pipe.convert_request(
            {"model": "m", "input": "hi", "tools": [{"type": kind}]}
        )

        assert body["tools"] == body_tools
        assert pipe.warnings == []
