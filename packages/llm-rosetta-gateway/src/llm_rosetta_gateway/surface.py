"""The core levels this gateway needs (#1630).

The gateway reaches ``llm_rosetta`` only through ``llm_rosetta.api`` and
``llm_rosetta.contracts``.  ``llm_rosetta.contracts.SURFACE_VERSION`` rises when a name is
removed or changes meaning, never when one is added; the gateway therefore
asserts a minimum at startup instead of failing later on a missing name.

``llm_rosetta.contracts.IR_VERSION`` is the same kind of level for the data
the gateway converts: it rises when an IR value written at the old level
cannot be read at the new one.  A surface name can stay put while the IR
shape behind it changes, so the surface check cannot stand in for this one —
the gateway reads and writes IR values on every request, and a core whose IR
level is below the one this gateway was written against would misread them
rather than fail on an import.  Both levels are asserted at startup.
"""

from __future__ import annotations

#: The lowest ``llm_rosetta.contracts.SURFACE_VERSION`` this gateway runs on.
REQUIRED_SURFACE_VERSION = 1

#: The lowest ``llm_rosetta.contracts.IR_VERSION`` this gateway runs on.
#: A core at a higher level still runs it: the level rises when a value
#: written at the old level cannot be read at the new one, which a gateway
#: that builds and reads its own IR values in one process does not hit.
REQUIRED_IR_VERSION = 1


def _check_level(
    installed: object | None,
    *,
    constant: str,
    required: int,
    what: str,
) -> None:
    """Raise when the installed core's *constant* is below *required*.

    Args:
        installed: The installed core's level.  ``None`` reads it from
            ``llm_rosetta.contracts``; a core that predates the constant
            counts as level 0.
        constant: The ``llm_rosetta.contracts`` name to read.
        required: The lowest level this gateway runs on.
        what: How the message names the level (``"surface"``, ``"IR"``).

    Raises:
        RuntimeError: The installed level is below *required* or is not an
            integer.
    """
    if installed is None:
        from llm_rosetta import contracts

        installed = getattr(contracts, constant, 0)
    if (
        not isinstance(installed, int)
        or isinstance(installed, bool)
        or installed < required
    ):
        raise RuntimeError(
            f"llm-rosetta-gateway needs llm-rosetta core {what} level "
            f">= {required}, but the installed core reports "
            f"{installed!r}. Upgrade llm-rosetta to a release that matches this "
            f"gateway (same minor)."
        )


def check_core_surface(installed: object | None = None) -> None:
    """Fail clearly when the installed core's surface is older than needed.

    Args:
        installed: The installed core's ``SURFACE_VERSION``.  ``None`` reads it
            from ``llm_rosetta.contracts``; a core that predates the constant counts
            as level 0.

    Raises:
        RuntimeError: The installed level is below ``REQUIRED_SURFACE_VERSION``
            or is not an integer.
    """
    _check_level(
        installed,
        constant="SURFACE_VERSION",
        required=REQUIRED_SURFACE_VERSION,
        what="surface",
    )


def check_core_ir(installed: object | None = None) -> None:
    """Fail clearly when the installed core's IR level is older than needed.

    Args:
        installed: The installed core's ``IR_VERSION``.  ``None`` reads it from
            ``llm_rosetta.contracts``; a core that predates the constant counts
            as level 0.

    Raises:
        RuntimeError: The installed level is below ``REQUIRED_IR_VERSION`` or
            is not an integer.
    """
    _check_level(
        installed,
        constant="IR_VERSION",
        required=REQUIRED_IR_VERSION,
        what="IR",
    )


def check_core_levels() -> None:
    """Assert every core level this gateway needs.

    Raises:
        RuntimeError: The surface or the IR level is below what this gateway
            requires.
    """
    check_core_surface()
    check_core_ir()
