"""The vision pass that runs on every request.

``enforce_vision`` is the library-level policy: an IR request bound for a model
that did not declare ``vision`` carries text placeholders instead of images, so
the target never answers with a content-type error.  It used to be shadowed by
a shim-facing factory that duplicated the decision and had no production
caller; these tests cover the pass itself.

#1908 changed the parameter from a raw ``model_capabilities: list[str] | None``
to a required ``capabilities: ResolvedCapabilities`` — there is no ``None``
("unknown") state to test here anymore, per the settled #990/#1862 rule that
undeclared is no capability.  The old "unknown capabilities leave the request
alone" test is replaced by its mirror: no capabilities declared strips, same
as the old "declined" (``[]``) case.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.conversion_warnings import (
    DROPPED,
    ConversionWarning,
    WarningSink,
    recording_to,
)
from llm_rosetta.ir.model import ResolvedCapabilities
from llm_rosetta.pipeline.enforcement import enforce_vision
from llm_rosetta.pipeline import ConversionPipeline

IMAGE: dict[str, Any] = {
    "type": "image",
    "source": {"type": "base64", "data": "AAAA", "media_type": "image/png"},
}
PLACEHOLDER = {"type": "text", "text": "[image not available]"}

NONE = ResolvedCapabilities()
TEXT = ResolvedCapabilities(frozenset({"text"}))
TEXT_VISION = ResolvedCapabilities(frozenset({"text", "vision"}))


def _request(*parts: Any) -> dict[str, Any]:
    return {
        "model": "test-model",
        "messages": [{"role": "user", "content": list(parts)}],
    }


def _images(request: dict[str, Any]) -> list[Any]:
    return [
        part
        for message in request["messages"]
        for part in message["content"]
        if part.get("type") == "image"
    ]


class TestTheDecision:
    def test_no_capabilities_declared_strips(self):
        """Undeclared is no capability — never "unknown, so allow everything"."""
        result = enforce_vision(_request(IMAGE), capabilities=NONE)

        assert _images(result) == []

    def test_a_vision_model_keeps_its_images(self):
        request = _request(IMAGE)

        result = enforce_vision(request, capabilities=TEXT_VISION)

        assert result is request
        assert len(_images(result)) == 1

    def test_an_undeclared_vision_capability_strips(self):
        request = _request(IMAGE)

        result = enforce_vision(request, capabilities=TEXT)

        assert _images(result) == []
        assert result["messages"][0]["content"] == [PLACEHOLDER]

    def test_a_declined_capability_list_strips(self):
        """Empty and "undeclared anywhere" are now the same resolved value."""
        result = enforce_vision(_request(IMAGE), capabilities=NONE)

        assert _images(result) == []


class TestWhatItTouches:
    def test_text_beside_an_image_survives_in_place(self):
        request = _request(
            {"type": "text", "text": "describe"}, IMAGE, {"type": "text", "text": "?"}
        )

        result = enforce_vision(request, capabilities=TEXT)

        assert result["messages"][0]["content"] == [
            {"type": "text", "text": "describe"},
            PLACEHOLDER,
            {"type": "text", "text": "?"},
        ]

    def test_an_image_inside_a_tool_result_is_stripped_too(self):
        tool_result = {
            "type": "tool_result",
            "tool_call_id": "call_1",
            "result": [{"type": "text", "text": "screenshot:"}, IMAGE],
        }
        request = _request(tool_result)

        result = enforce_vision(request, capabilities=TEXT)

        assert result["messages"][0]["content"][0]["result"] == [
            {"type": "text", "text": "screenshot:"},
            PLACEHOLDER,
        ]

    def test_a_request_without_images_is_returned_unchanged(self):
        request = _request({"type": "text", "text": "hi"})

        assert enforce_vision(request, capabilities=TEXT) is request

    def test_the_callers_request_is_not_mutated(self):
        request = _request(IMAGE)

        enforce_vision(request, capabilities=TEXT)

        assert len(_images(request)) == 1


class TestTheReport:
    def test_the_strip_names_the_subject(self):
        sink = WarningSink()
        with recording_to(sink):
            enforce_vision(_request(IMAGE), capabilities=TEXT, model="m")

        assert [w.subject for w in sink] == ["image"]
        assert [w.code for w in sink] == [DROPPED]

    def test_the_default_request_id_is_not_a_prefix(self):
        """``-`` is the sentinel default, not an id worth showing a reader."""
        sink = WarningSink()
        with recording_to(sink):
            enforce_vision(_request(IMAGE), capabilities=TEXT, model="m")

        assert str(sink[0]) == (
            "stripped 1 images: model m does not have vision capability"
        )

    def test_a_real_request_id_is_kept(self):
        sink = WarningSink()
        with recording_to(sink):
            enforce_vision(
                _request(IMAGE),
                capabilities=TEXT,
                model="m",
                request_id="r1",
            )

        assert str(sink[0]).startswith("[r1] stripped 1 images")

    def test_no_report_when_nothing_is_stripped(self):
        sink = WarningSink()
        with recording_to(sink):
            enforce_vision(_request(IMAGE), capabilities=TEXT_VISION)

        assert sink == []


class TestThroughThePipeline:
    """The pass is wired into the request leg, not only importable."""

    REQUEST: dict[str, Any] = {
        "model": "test-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                ],
            }
        ],
    }

    def test_a_non_vision_target_never_receives_the_image(self):
        pipe = ConversionPipeline(
            "chat_completions",
            "chat_completions",
            model_capabilities=["text"],
        )

        body = pipe.convert_request(dict(self.REQUEST))

        parts = body["messages"][0]["content"]
        assert all(part.get("type") != "image_url" for part in parts)
        assert any(part.get("text") == "[image not available]" for part in parts)
        assert [w.subject for w in pipe.warnings] == ["image"]

    def test_a_vision_target_keeps_it(self):
        pipe = ConversionPipeline(
            "chat_completions",
            "chat_completions",
            model_capabilities=["text", "vision"],
        )

        body = pipe.convert_request(dict(self.REQUEST))

        parts = body["messages"][0]["content"]
        assert any(part.get("type") == "image_url" for part in parts)
        assert not any(
            isinstance(w, ConversionWarning) and w.subject == "image"
            for w in pipe.warnings
        )

    def test_no_capabilities_passed_to_the_pipeline_skips_enforcement(self):
        """``model_capabilities`` left out entirely is still a no-op, not a strip.

        This is the one place #1908 drew the line narrower than the ideal:
        ``ConversionPipeline`` itself keeps its old default (undeclared here
        means "skip enforcement", not "no capabilities") because changing it
        would flip the behavior of every existing direct caller, not just
        ``convert()`` — the one entry point #1908 approved changing.  See the
        constructor's own comment and the PR's "behavior changes" section.
        """
        pipe = ConversionPipeline("chat_completions", "chat_completions")

        body = pipe.convert_request(dict(self.REQUEST))

        parts = body["messages"][0]["content"]
        assert any(part.get("type") == "image_url" for part in parts)
