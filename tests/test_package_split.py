"""The old gateway import root was removed in 0.14.0.

``llm-rosetta`` no longer ships the gateway, and the import root that
forwarded to ``llm_rosetta_gateway`` is gone.  Before 0.14.0 it resolved to
the same module objects with a warning; now a caller gets the removal message
from :mod:`llm_rosetta.retired_names` and the path is recorded in the tier
table as a removal, not a forwarder.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from llm_rosetta import _tiers
from llm_rosetta.retired_names import retired_module, retired_module_message

OLD = "llm_rosetta.gateway"
NEW = "llm_rosetta_gateway"


@pytest.mark.parametrize(
    "path",
    [OLD, f"{OLD}.config", f"{OLD}.observability", f"{OLD}.__main__"],
)
def test_the_old_gateway_paths_do_not_resolve(path: str) -> None:
    try:
        spec = importlib.util.find_spec(path)
    except ModuleNotFoundError:
        spec = None  # the parent package is gone too
    assert spec is None, f"{path} is importable again"


def test_the_removed_root_is_listed_in_both_tables() -> None:
    assert OLD in _tiers.REMOVED
    assert OLD not in _tiers.USER + _tiers.EXTENSION + _tiers.COMPAT
    row = retired_module(OLD)
    assert row is not None and row.path == OLD
    assert row.replacement == NEW


def test_the_message_names_the_new_root() -> None:
    message = retired_module_message(f"{OLD}.config")
    assert message is not None
    assert f"'{OLD}' was removed" in message
    assert f"import '{NEW}' instead" in message


def test_the_core_package_ships_no_gateway_shim() -> None:
    import llm_rosetta

    core = Path(llm_rosetta.__file__).parent
    assert not (core / "gateway").exists()
