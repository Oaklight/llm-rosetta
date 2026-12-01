"""``ResolvedCapabilities`` and its resolver (#1908 PR1): no ``None`` state.

#990/#1862 settled that an undeclared or unknown capability is the same as
no capability.  This module only adds the type and the function — nothing
in the pipeline, routing, or a converter calls it yet, so there is no
behavior change to assert here; later PRs in #1908 wire it in and add their
own behavior tests.
"""

from __future__ import annotations

import llm_rosetta.api as api
from llm_rosetta.contracts.capabilities import resolve_capabilities
from llm_rosetta.contracts.shim import ProviderShim
from llm_rosetta.ir.model import ResolvedCapabilities


def test_default_is_empty_not_none():
    caps = ResolvedCapabilities()
    assert caps.items == frozenset()
    assert not caps
    assert len(caps) == 0


def test_contains_and_iteration():
    caps = ResolvedCapabilities(frozenset({"text", "vision"}))
    assert "vision" in caps
    assert "reasoning" not in caps
    assert set(caps) == {"text", "vision"}
    assert len(caps) == 2


def test_has_all():
    caps = ResolvedCapabilities(frozenset({"text", "vision", "tools"}))
    assert caps.has_all([])
    assert caps.has_all(["vision"])
    assert caps.has_all(["text", "tools"])
    assert not caps.has_all(["reasoning"])
    assert not caps.has_all(["vision", "reasoning"])


def test_resolve_with_no_declared_list_and_no_shim_is_empty():
    # The settled rule: nothing declared anywhere means no capabilities,
    # never "unknown, so allow everything".
    assert resolve_capabilities() == ResolvedCapabilities()


def test_an_explicit_declared_list_wins_outright():
    shim = ProviderShim(
        name="probe", format="chat_completions", default_capabilities=("text", "vision")
    )
    resolved = resolve_capabilities(declared=["reasoning"], shim=shim)
    assert resolved.items == frozenset({"reasoning"})


def test_an_explicit_empty_declared_list_is_not_the_same_as_no_list():
    # "Declared, and declared empty" must not fall through to the shim's
    # default_capabilities: that is how the old None-means-unknown bug
    # happened in the first place.
    shim = ProviderShim(
        name="probe", format="chat_completions", default_capabilities=("text", "vision")
    )
    resolved = resolve_capabilities(declared=[], shim=shim)
    assert resolved.items == frozenset()


def test_falls_back_to_the_shims_default_capabilities():
    shim = ProviderShim(
        name="probe",
        format="chat_completions",
        default_capabilities=("text", "vision", "reasoning"),
    )
    resolved = resolve_capabilities(shim=shim)
    assert resolved.items == frozenset({"text", "vision", "reasoning"})


def test_no_shim_and_no_declared_list_is_empty():
    assert resolve_capabilities(declared=None, shim=None) == ResolvedCapabilities()


def test_resolved_capabilities_is_exported_from_ir_model():
    assert (
        "ResolvedCapabilities"
        in __import__("llm_rosetta.ir.model", fromlist=["__all__"]).__all__
    )


def test_the_host_surface_exposes_both_names():
    assert api.ResolvedCapabilities is ResolvedCapabilities
    assert api.resolve_capabilities is resolve_capabilities
