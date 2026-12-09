"""The format capability baseline is pinned to the converters it describes.

``contracts/capabilities.py`` cannot read ``formats.catalog`` (the catalog
imports ``contracts``, so the reverse is a cycle), so its
``LLM_FORMAT_BASELINE_CAPABILITIES`` mapping stays a literal.  This test is the
pin: every capability a format claims is backed by a method on that format's
converter, and the baseline names exactly the chat formats the gateway can
serve as a source.

Adding a chat format, dropping a converter method, or naming a capability the
mapping below cannot check fails here, so the literal cannot go stale.
"""

from __future__ import annotations

import pytest

from llm_rosetta.contracts.capabilities import LLM_FORMAT_BASELINE_CAPABILITIES
from llm_rosetta.converters.registry import CONVERTER_REGISTRY
from llm_rosetta.formats.catalog import FORMAT_SPECS

#: Capability name -> ``(ops attribute, methods that must exist)``.  A baseline
#: claims a format can carry the capability only when its converter has both
#: directions of the operation.
_CAPABILITY_OPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "text": ("content_ops", ("ir_text_to_p", "p_text_to_ir")),
    "vision": ("content_ops", ("ir_image_to_p", "p_image_to_ir")),
    "reasoning": ("content_ops", ("ir_reasoning_to_p", "p_reasoning_to_ir")),
    "tools": (
        "tool_ops",
        (
            "ir_tool_definition_to_p",
            "p_tool_definition_to_ir",
            "p_tool_call_to_ir",
            "p_tool_result_to_ir",
        ),
    ),
}


def test_every_baseline_capability_has_a_converter_check():
    claimed = set().union(*LLM_FORMAT_BASELINE_CAPABILITIES.values())
    assert claimed <= set(_CAPABILITY_OPS), (
        "add the converter methods a new capability name stands for: "
        f"{sorted(claimed - set(_CAPABILITY_OPS))}"
    )


def test_the_baseline_names_every_serveable_chat_format():
    """The set is the catalog's, not a hand-maintained list beside it.

    ``acp`` is upstream-only by design (no client speaks it to the gateway),
    so it is the only chat format the baseline leaves out.
    """
    serveable = {
        spec.format
        for spec in FORMAT_SPECS
        if spec.model_type == "llm" and not spec.upstream_only
    }
    assert set(LLM_FORMAT_BASELINE_CAPABILITIES) == serveable


@pytest.mark.parametrize("format_name", sorted(LLM_FORMAT_BASELINE_CAPABILITIES))
def test_each_baseline_capability_is_backed_by_the_converter(format_name: str):
    converter_class = CONVERTER_REGISTRY["llm"][format_name]
    converter = converter_class()
    for capability in LLM_FORMAT_BASELINE_CAPABILITIES[format_name]:
        ops_attribute, methods = _CAPABILITY_OPS[capability]
        ops = getattr(converter, ops_attribute)
        missing = [name for name in methods if not callable(getattr(ops, name, None))]
        assert missing == [], (
            f"{format_name!r} claims {capability!r} but {ops_attribute} lacks {missing}"
        )
