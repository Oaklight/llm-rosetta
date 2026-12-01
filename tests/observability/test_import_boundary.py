"""The core's usage meter must not import the gateway, at any depth.

The telemetry stack moved to ``llm_rosetta_gateway.observability``; the core
kept ``llm_rosetta.contracts.usage``, which has to stand alone so a library
user can total tokens without the gateway installed.  The 0.13.0 alias
package was removed in 0.14.0.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_USAGE = Path(__file__).parents[2] / (
    "packages/llm-rosetta/src/llm_rosetta/contracts/usage"
)
_GATEWAY = "llm_rosetta_gateway"


def _absolute_module(path: Path, node: ast.ImportFrom) -> str:
    """Resolve an ImportFrom to its absolute module name.

    Relative imports are the natural way to reach the gateway from inside the
    package (``from ..gateway...``), so ``level`` has to be applied, not
    ignored.
    """
    if not node.level:
        return node.module or ""
    package = [
        "llm_rosetta",
        "contracts",
        "usage",
        *path.relative_to(_USAGE).parent.parts,
    ]
    base = package[: len(package) - (node.level - 1)]
    if node.module:
        base += node.module.split(".")
    return ".".join(base)


def _is_gateway(name: str) -> bool:
    return name == _GATEWAY or name.startswith(_GATEWAY + ".")


def _from_hit(path: Path, node: ast.ImportFrom) -> str | None:
    module = _absolute_module(path, node)
    if _is_gateway(module):
        return f"{path}:{node.lineno} {module}"
    for alias in node.names:
        if alias.name == "*":
            continue
        qualified = f"{module}.{alias.name}" if module else alias.name
        if _is_gateway(qualified):
            return f"{path}:{node.lineno} {qualified}"
    return None


def _import_hit(path: Path, node: ast.Import) -> str | None:
    for alias in node.names:
        if _is_gateway(alias.name):
            return f"{path}:{node.lineno} {alias.name}"
    return None


def _dynamic_target(node: ast.Call) -> str | None:
    is_import = (isinstance(node.func, ast.Name) and node.func.id == "__import__") or (
        isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
    )
    if not is_import or not node.args:
        return None
    arg = node.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return None


def _dynamic_hit(path: Path, node: ast.Call) -> str | None:
    target = _dynamic_target(node)
    if target is not None and _is_gateway(target):
        return f"{path}:{node.lineno} <dynamic> {target}"
    return None


def _node_hit(path: Path, node: ast.AST) -> str | None:
    if isinstance(node, ast.ImportFrom):
        return _from_hit(path, node)
    if isinstance(node, ast.Import):
        return _import_hit(path, node)
    if isinstance(node, ast.Call):
        return _dynamic_hit(path, node)
    return None


def _gateway_imports(path: Path, source: str) -> list[str]:
    """Return every import in *source* that reaches ``llm_rosetta_gateway``."""
    hits = (_node_hit(path, node) for node in ast.walk(ast.parse(source)))
    return [hit for hit in hits if hit is not None]


def test_observability_sources_never_import_the_gateway():
    """Catch a function-local regression, which a plain import would not.

    The removed violation lived inside ``dump_error``; importing the module
    never executed it.  Walking the AST finds imports at any depth, so a
    reintroduced gateway import — module scope or inside a function — fails.
    """
    offenders: list[str] = []
    for path in _USAGE.rglob("*.py"):
        offenders.extend(_gateway_imports(path, path.read_text()))
    assert offenders == []


def test_guard_catches_absolute_relative_and_from_import():
    """The guard has teeth for the shapes a reviewer would actually write."""
    top = _USAGE / "__init__.py"
    nested = _USAGE / "normalize.py"

    assert _gateway_imports(top, "from llm_rosetta_gateway import x")
    assert _gateway_imports(top, "from llm_rosetta_gateway import config as _gw")
    assert _gateway_imports(
        top, 'import importlib\nimportlib.import_module("llm_rosetta_gateway.x")'
    )
    assert _gateway_imports(top, '__import__("llm_rosetta_gateway.x")')
    # A relative import cannot reach the separate gateway distribution.
    assert not _gateway_imports(nested, "from ..gateway import x")
    assert _gateway_imports(nested, "from llm_rosetta_gateway.shims import x")

    clean = "from .sanitize import scrub_credential_patterns\nimport re\n"
    assert _gateway_imports(top, clean) == []


def test_importing_the_core_half_does_not_load_the_gateway():
    """Metering tokens must work with no gateway installed, even transitively."""
    code = (
        "import sys; import llm_rosetta.contracts.usage as u; "
        "u.token_total({'prompt_tokens': 1}); "
        "print(int(any(m.startswith('llm_rosetta_gateway') for m in sys.modules)))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert out == "0"


def test_scrub_redacts_through_the_canonical_path():
    from llm_rosetta_gateway.observability.sanitize import (
        scrub_credential_patterns as canonical,
    )

    assert canonical("Bearer abcdef") == "[REDACTED]"
