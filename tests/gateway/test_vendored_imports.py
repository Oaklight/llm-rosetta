"""Regression tests for vendored sibling imports."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_VENDOR = (
    _ROOT
    / "packages"
    / "llm-rosetta-gateway"
    / "src"
    / "llm_rosetta_gateway"
    / "_vendor"
)
_SOURCES = (
    _ROOT / "packages" / "llm-rosetta-gateway" / "src",
    _ROOT / "packages" / "llm-rosetta" / "src",
)
_PROBE = """
import importlib
from pathlib import Path
import sys

module_name, expected_vendor = sys.argv[1:]
before = list(sys.path)
module = importlib.import_module(module_name)
module_file = getattr(module, "__file__", None)
assert module_file is not None, f"{module_name} has no file location"
actual_vendor = Path(module_file).resolve().parent
expected_vendor = Path(expected_vendor).resolve()
assert actual_vendor == expected_vendor, (
    f"imported {actual_vendor} instead of {expected_vendor}"
)
assert str(actual_vendor) not in before, "probe started with the vendor directory"
assert sys.path == before, f"sys.path changed: {before!r} -> {sys.path!r}"
assert str(actual_vendor) not in sys.path, "import added the vendor directory"
"""


def _run_import_probe(
    module_name: str, tmp_path: Path
) -> subprocess.CompletedProcess[str]:
    """Import one vendored module in a fresh, isolated interpreter.

    Args:
        module_name: Fully qualified name of the module to import.
        tmp_path: Directory for the subprocess working directory and state.

    Returns:
        The completed subprocess result.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LLM_ROSETTA_")
    }
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(str(source) for source in _SOURCES),
            "PYTHONNOUSERSITE": "1",
            "LLM_ROSETTA_HOME": str(tmp_path / "root"),
            "LLM_ROSETTA_EXTENSIONS_DIR": str(tmp_path / "extensions"),
        }
    )
    return subprocess.run(
        [sys.executable, "-S", "-c", _PROBE, module_name, str(_VENDOR)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=60,
    )


@pytest.mark.parametrize(
    "module_name",
    ["llm_rosetta_gateway._vendor.mcp", "llm_rosetta_gateway._vendor.sse"],
)
def test_sibling_imports_leave_sys_path_unchanged(
    module_name: str, tmp_path: Path
) -> None:
    result = _run_import_probe(module_name, tmp_path)

    assert result.returncode == 0, result.stderr or result.stdout
