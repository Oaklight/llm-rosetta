"""Streamed generateContent MCP parts through the IR and back (#1862).

With ``toolConfig.includeServerSideToolInvocations`` set, a real stream sends
the MCP call and its result as parts of their own chunks, ahead of the text:
``[toolCall]``, ``[toolResponse]``, text, text, ``[text, STOP]``.  The reader
dropped the two parts as an unsupported type.  The writer writes them back like
the real API, for a client that set the flag, and not otherwise.

The chunks are a real capture
(``tests/fixtures/google_generate_mcp_live.json``, ``stream_with_flag``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_rosetta.conversion_warnings import WarningSink
from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.converters.llm.messages import MessagesConverter
from llm_rosetta.ir.context import StreamContext

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
_REAL: list[dict[str, Any]] = json.loads(
    (_FIXTURES / "google_generate_mcp_live.json").read_text(encoding="utf-8")
)["stream_with_flag"]
_MESSAGES: list[dict[str, Any]] = json.loads(
    (_FIXTURES / "anthropic_mcp_live_stream.json").read_text(encoding="utf-8")
)["events"]


def _flat(result: Any) -> list[dict[str, Any]]:
    if not result:
        return []
    items = result if isinstance(result, list) else [result]
    return [item for item in items if item]


def _read(chunks: list[dict[str, Any]]) -> tuple[list[Any], WarningSink]:
    converter = GoogleGenerateConverter()
    context = StreamContext()
    sink = WarningSink()
    context.warnings = sink
    ir: list[Any] = []
    for chunk in chunks:
        ir.extend(converter.stream_response_from_provider(chunk, context=context))
    return ir, sink


def _write(ir: list[Any], *, flag: bool) -> list[dict[str, Any]]:
    converter = GoogleGenerateConverter()
    context = StreamContext()
    if flag:
        context.options["include_server_side_tool_invocations"] = True
    out: list[dict[str, Any]] = []
    for event in ir:
        out.extend(_flat(converter.stream_response_to_provider(event, context=context)))
    return out


def _from_messages() -> list[Any]:
    converter = MessagesConverter()
    context = StreamContext()
    ir: list[Any] = []
    for chunk in _MESSAGES:
        ir.extend(converter.stream_response_from_provider(chunk, context=context))
    return ir


def _parts(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        part
        for chunk in chunks
        for candidate in chunk.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
    ]


def _kind(part: dict[str, Any]) -> str:
    return next(k for k in part if k != "thoughtSignature")


class TestTheReader:
    def test_the_call_chunk_opens_an_mcp_call_of_its_server(self):
        ir, _ = _read(_REAL)

        (start,) = [e for e in ir if e["type"] == "tool_call_start"]
        assert start["tool_type"] == "mcp"
        assert start["tool_group"] == "deepwiki"
        assert start["tool_name"] == "read_wiki_structure"

    def test_its_arguments_are_one_delta(self):
        ir, _ = _read(_REAL)

        (delta,) = [e for e in ir if e["type"] == "tool_call_delta"]
        assert json.loads(delta["arguments_delta"]) == {"repoName": "facebook/react"}

    def test_the_response_chunk_is_an_mcp_result_with_its_text(self):
        ir, _ = _read(_REAL)

        (result,) = [e for e in ir if e["type"] == "tool_result"]
        start = next(e for e in ir if e["type"] == "tool_call_start")
        assert result["tool_type"] == "mcp"
        assert result["tool_call_id"] == start["tool_call_id"]
        assert "React Repository Overview" in result["result"]

    def test_nothing_is_reported_and_no_signature_event_stands_in(self):
        ir, sink = _read(_REAL)

        assert list(sink) == []
        # The two parts carry their own signature; no reasoning delta for it.
        signatures = [
            e for e in ir if e["type"] == "reasoning_delta" and e.get("signature")
        ]
        assert len(signatures) == 1

    def test_the_text_still_reads(self):
        ir, _ = _read(_REAL)

        text = "".join(e["text"] for e in ir if e["type"] == "text_delta")
        assert text.startswith("The documentation structure")


class TestTheWriter:
    def test_a_flagged_client_gets_the_call_and_the_result_before_the_text(self):
        ir, _ = _read(_REAL)

        written = _write(ir, flag=True)

        kinds = [_kind(p) for p in _parts(written)]
        assert kinds[:2] == ["toolCall", "toolResponse"]
        assert "text" in kinds[2:]
        assert "functionCall" not in kinds

    def test_an_unflagged_client_gets_text_only(self):
        ir, _ = _read(_REAL)

        written = _write(ir, flag=False)

        kinds = {_kind(p) for p in _parts(written)}
        assert "text" in kinds
        assert kinds.isdisjoint(
            {"toolCall", "toolResponse", "functionCall", "functionResponse"}
        )

    def test_the_parts_have_the_real_shape_and_signatures(self):
        ir, _ = _read(_REAL)

        written = _write(ir, flag=True)

        call, result = _parts(written)[:2]
        real_call, real_result = _parts(_REAL)[:2]
        assert call["toolCall"] == real_call["toolCall"]
        assert call["thoughtSignature"] == real_call["thoughtSignature"]
        assert result["toolResponse"]["id"] == real_result["toolResponse"]["id"]
        assert result["thoughtSignature"] == real_result["thoughtSignature"]
        payload = json.loads(
            result["toolResponse"]["response"]["call_tool_result_json"]
        )
        real_payload = json.loads(
            real_result["toolResponse"]["response"]["call_tool_result_json"]
        )
        assert payload["content"][0]["text"] == real_payload["content"][0]["text"]

    def test_no_function_call_is_flushed_with_the_finish_chunk(self):
        ir, _ = _read(_REAL)

        for flag in (True, False):
            written = _write(ir, flag=flag)

            assert "functionCall" not in {_kind(p) for p in _parts(written)}

    def test_a_messages_mcp_turn_is_written_as_parts_for_a_flagged_client(self):
        written = _write(_from_messages(), flag=True)

        parts = _parts(written)
        assert [_kind(p) for p in parts[:2]] == ["toolCall", "toolResponse"]
        assert parts[0]["toolCall"]["toolName"] == "deepwiki:read_wiki_structure"
        assert parts[0]["toolCall"]["args"] == {"repoName": "facebook/react"}
        assert parts[1]["toolResponse"]["id"] == parts[0]["toolCall"]["id"]

    def test_a_call_still_to_run_is_written_alone(self):
        ir = [e for e in _from_messages() if e["type"] != "tool_result"]

        written = _write(ir, flag=True)

        kinds = [_kind(p) for p in _parts(written)]
        assert "toolCall" in kinds and "toolResponse" not in kinds

    def test_the_call_precedes_its_response_when_arguments_come_in_fragments(self):
        ir = _from_messages()
        deltas = [e for e in ir if e["type"] == "tool_call_delta"]
        assert len(deltas) > 1

        written = _write(ir, flag=True)

        kinds = [_kind(p) for p in _parts(written)]
        assert kinds.index("toolCall") < kinds.index("toolResponse")
        assert kinds.count("toolCall") == 1


class TestARealStreamRoundTrips:
    def test_the_parts_come_back_as_the_real_stream_had_them(self):
        ir, _ = _read(_REAL)

        written = _write(ir, flag=True)

        real = [p for p in _parts(_REAL) if _kind(p) in ("toolCall", "toolResponse")]
        back = [p for p in _parts(written) if _kind(p) in ("toolCall", "toolResponse")]
        assert [_kind(p) for p in back] == [_kind(p) for p in real]
        assert back[0]["toolCall"] == real[0]["toolCall"]
        assert back[1]["toolResponse"]["id"] == real[1]["toolResponse"]["id"]


class TestACallWithoutArguments:
    def test_the_call_is_written_before_its_response_even_with_no_argument_delta(self):
        ir = [e for e in _from_messages() if e["type"] != "tool_call_delta"]

        written = _write(ir, flag=True)

        kinds = [_kind(p) for p in _parts(written)]
        assert kinds.index("toolCall") < kinds.index("toolResponse")
        call = next(p for p in _parts(written) if _kind(p) == "toolCall")
        assert call["toolCall"]["args"] == {}


class TestThroughAPipeline:
    @staticmethod
    def _stream(request: dict[str, Any]) -> list[dict[str, Any]]:
        from llm_rosetta.pipeline import ConversionPipeline

        pipe = ConversionPipeline("google_generate", "messages", baseline=False)
        pipe.convert_request(request)
        processor = pipe.create_stream_processor()
        out: list[dict[str, Any]] = []
        for chunk in _MESSAGES:
            out.extend(_flat(processor.process_chunk(chunk)))
        return out

    @staticmethod
    def _request(*, flag: bool) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": "m",
            "contents": [{"role": "user", "parts": [{"text": "read it"}]}],
        }
        if flag:
            request["toolConfig"] = {"includeServerSideToolInvocations": True}
        return request

    def test_a_flagged_request_streams_the_parts(self):
        written = self._stream(self._request(flag=True))

        kinds = [_kind(p) for p in _parts(written)]
        assert kinds[:2] == ["toolCall", "toolResponse"]

    def test_an_unflagged_request_streams_text_only(self):
        written = self._stream(self._request(flag=False))

        kinds = {_kind(p) for p in _parts(written)}
        assert "text" in kinds
        assert kinds.isdisjoint(
            {"toolCall", "toolResponse", "functionCall", "functionResponse"}
        )
