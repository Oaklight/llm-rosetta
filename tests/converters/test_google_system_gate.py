"""Google targets have no inline system role; the config must still be honored.

Probed 2026-12-09 against ``generativelanguage.googleapis.com``: both
``generateContent`` and ``interactions`` reject a ``system`` role in first,
middle and post-model positions.  Hoisting is the only representation, so a
configured ``hoist_system_messages=False`` must not be bypassed: the message
is dropped and the loss is reported.
"""

from __future__ import annotations

from typing import Any, cast

from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.converters.llm.google_interactions import (
    GoogleInteractionsConverter,
)
from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.model.request import IRRequest
from llm_rosetta.pipeline import ConversionPipeline


def _text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def _user(value: str) -> dict[str, Any]:
    return {"role": "user", "content": [_text(value)]}


def _system(value: str) -> dict[str, Any]:
    return {"role": "system", "content": [_text(value)]}


def _ir(model: str) -> IRRequest:
    return cast(
        IRRequest,
        {
            "model": model,
            "messages": [_user("one"), _system("late"), _user("two")],
        },
    )


def _has_system_loss(warnings: Any) -> bool:
    return any(
        "no inline system role" in str(getattr(w, "message", w)) for w in warnings
    )


class TestGoogleGenerate:
    def test_direct_call_honors_the_off_config(self) -> None:
        converter = GoogleGenerateConverter()
        context = ConversionContext(
            options={
                "hoist_late_system_messages": False,
                "output_format": "rest",
            }
        )

        result, warnings = converter.request_to_provider(
            _ir("gemini-2.0-flash"), context=context
        )

        assert all(item.get("role") != "system" for item in result["contents"])
        assert _has_system_loss(warnings)

    def test_pipeline_honors_the_off_config(self) -> None:
        pipeline = ConversionPipeline(
            "messages", "google_generate", hoist_system_messages=False
        )

        result = pipeline.convert_request(
            {
                "model": "gemini-2.0-flash",
                "max_tokens": 16,
                "messages": [_user("one"), _system("late"), _user("two")],
            }
        )

        assert all(item.get("role") != "system" for item in result["contents"])
        assert any(w.subject == "system_message" for w in pipeline.warnings)


class TestGoogleInteractions:
    def test_direct_call_honors_the_off_config(self) -> None:
        converter = GoogleInteractionsConverter()
        context = ConversionContext(options={"hoist_late_system_messages": False})

        result, warnings = converter.request_to_provider(
            _ir("gemini-3.7-flash"), context=context
        )

        assert all(step.get("type") != "system" for step in result.get("input", []))
        assert _has_system_loss(warnings)

    def test_pipeline_honors_the_off_config(self) -> None:
        pipeline = ConversionPipeline(
            "messages", "google_interactions", hoist_system_messages=False
        )

        result = pipeline.convert_request(
            {
                "model": "gemini-3.7-flash",
                "max_tokens": 16,
                "messages": [_user("one"), _system("late"), _user("two")],
            }
        )

        assert all(step.get("type") != "system" for step in result.get("input", []))
        assert any(w.subject == "system_message" for w in pipeline.warnings)
