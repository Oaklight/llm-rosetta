"""The Responses dialect's ``max_output_tokens`` floor.

The Responses API rejects ``max_output_tokens`` below 16
(``integer_below_min_value``), and clients send such values on purpose:
Claude Code's connectivity probe sends ``max_tokens: 1`` and pi counts a
prompt's tokens that way.  The Messages source maps the value straight
through, so the request died upstream with a 400 the client cannot act on.
The converter clamps it at the dialect's floor and reports the change; a
vendor that accepts a smaller value overrides the range in its shim.
"""

from __future__ import annotations

from typing import Any, cast

from llm_rosetta.conversion_warnings import DOWNGRADED
from llm_rosetta.converters.llm.open_responses import (
    OpenAIResponsesConverter,
    OpenResponsesConverter,
)
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.model import IRRequest
from llm_rosetta.ir.model.constraints import Range, RequestConstraints
from llm_rosetta.pipeline import ConversionPipeline

IR: dict[str, Any] = {
    "model": "gpt-test",
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
}


def _write(
    converter: OpenResponsesConverter | None = None,
    *,
    generation: dict[str, Any] | None = None,
    constraints: RequestConstraints | None = None,
) -> tuple[dict[str, Any], ConversionContext]:
    converter = converter or OpenResponsesConverter()
    ctx = ConversionContext()
    if constraints is not None:
        ctx.options["request_constraints"] = constraints
    body = {**IR}
    if generation:
        body["generation"] = generation
    result, _ = converter.request_to_provider(cast(IRRequest, body), context=ctx)
    return result, ctx


class TestMaxOutputTokensFloor:
    def test_a_probe_value_is_raised_to_the_floor_and_reported(self):
        body, ctx = _write(generation={"max_tokens": 1})
        assert body["max_output_tokens"] == 16
        warning = next(w for w in ctx.warnings if w.subject == "generation.max_tokens")
        assert warning.code == DOWNGRADED
        assert "1" in str(warning) and ">= 16" in str(warning)

    def test_the_floor_itself_is_unchanged_and_unreported(self):
        body, ctx = _write(generation={"max_tokens": 16})
        assert body["max_output_tokens"] == 16
        assert not [w for w in ctx.warnings if w.subject == "generation.max_tokens"]

    def test_a_larger_value_is_unchanged(self):
        body, ctx = _write(generation={"max_tokens": 4096})
        assert body["max_output_tokens"] == 4096
        assert not [w for w in ctx.warnings if w.subject == "generation.max_tokens"]

    def test_an_absent_value_stays_absent(self):
        """The floor is not a default: the upstream keeps its own."""
        body, ctx = _write()
        assert "max_output_tokens" not in body
        assert "injected" not in ctx.metadata

    def test_the_openai_profile_inherits_the_floor(self):
        body, _ = _write(OpenAIResponsesConverter(), generation={"max_tokens": 1})
        assert body["max_output_tokens"] == 16

    def test_a_shim_can_lower_the_floor_for_its_vendor(self):
        """The dialect's range is a default; a vendor speaks for its own."""
        constraints = OpenResponsesConverter.request_constraints.merged_with(
            RequestConstraints(
                ranges={"generation.max_tokens": Range(1, None, "clamp")}
            )
        )
        body, ctx = _write(generation={"max_tokens": 1}, constraints=constraints)
        assert body["max_output_tokens"] == 1
        assert not [w for w in ctx.warnings if w.subject == "generation.max_tokens"]


class TestCrossFormat:
    def test_a_messages_probe_reaches_responses_at_the_floor(self):
        """The production shape: Claude Code's ``max_tokens: 1`` probe."""
        body = {
            "model": "gpt-test",
            "max_tokens": 1,
            "system": [{"type": "text", "text": "You are Claude Code."}],
            "messages": [{"role": "user", "content": "Hi"}],
        }
        out = ConversionPipeline("messages", "open_responses", baseline=False)
        converted = out.convert_request(body)
        assert converted["max_output_tokens"] == 16
        assert "max_tokens" not in converted
