"""The gateway asserts the core surface and IR levels at startup (#1630)."""

from __future__ import annotations

import pytest

from llm_rosetta import contracts
from llm_rosetta_gateway.surface import (
    REQUIRED_IR_VERSION,
    REQUIRED_SURFACE_VERSION,
    check_core_ir,
    check_core_levels,
    check_core_surface,
)


def test_the_installed_core_satisfies_the_gateway():
    assert isinstance(contracts.SURFACE_VERSION, int)
    assert contracts.SURFACE_VERSION >= REQUIRED_SURFACE_VERSION
    check_core_surface()
    assert isinstance(contracts.IR_VERSION, int)
    assert contracts.IR_VERSION >= REQUIRED_IR_VERSION
    check_core_ir()
    check_core_levels()


def test_a_newer_core_is_accepted():
    check_core_surface(REQUIRED_SURFACE_VERSION + 1)
    check_core_ir(REQUIRED_IR_VERSION + 1)


@pytest.mark.parametrize("installed", [REQUIRED_SURFACE_VERSION - 1, "1", True])
def test_an_older_or_malformed_level_fails_with_a_clear_message(installed):
    with pytest.raises(RuntimeError, match="core surface level"):
        check_core_surface(installed)


def test_a_core_without_the_constant_counts_as_level_zero(monkeypatch):
    monkeypatch.delattr(contracts, "SURFACE_VERSION")
    with pytest.raises(RuntimeError, match="reports 0"):
        check_core_surface()


@pytest.mark.parametrize("installed", [REQUIRED_IR_VERSION - 1, "1", True])
def test_an_older_or_malformed_ir_level_fails_with_a_clear_message(installed):
    with pytest.raises(RuntimeError, match="core IR level"):
        check_core_ir(installed)


def test_a_core_without_the_ir_constant_counts_as_level_zero(monkeypatch):
    monkeypatch.delattr(contracts, "IR_VERSION")
    with pytest.raises(RuntimeError, match="reports 0"):
        check_core_ir()


def test_each_level_is_checked_on_its_own():
    """A core can satisfy one level and not the other, so each has its check."""
    with pytest.raises(RuntimeError, match="core IR level"):
        check_core_ir(REQUIRED_IR_VERSION - 1)
    with pytest.raises(RuntimeError, match="core surface level"):
        check_core_surface(REQUIRED_SURFACE_VERSION - 1)
    # A core at the required IR level passes the IR check whatever its surface.
    check_core_ir(REQUIRED_IR_VERSION)


async def test_create_app_checks_the_surface(monkeypatch):
    import llm_rosetta_gateway.surface as surface
    from llm_rosetta_gateway.app import create_app

    monkeypatch.setattr(
        surface, "REQUIRED_SURFACE_VERSION", contracts.SURFACE_VERSION + 1
    )
    with pytest.raises(RuntimeError, match="core surface level"):
        await create_app(object())  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


async def test_create_app_checks_the_ir_level(monkeypatch):
    import llm_rosetta_gateway.surface as surface
    from llm_rosetta_gateway.app import create_app

    monkeypatch.setattr(surface, "REQUIRED_IR_VERSION", contracts.IR_VERSION + 1)
    with pytest.raises(RuntimeError, match="core IR level"):
        await create_app(object())  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
