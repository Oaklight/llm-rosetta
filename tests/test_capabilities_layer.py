"""Capability decisions live in one layer, and only that layer decides (#1908).

Three boundaries, each the mirror of a defect #990 named or #1908 fixed:

* a transform (``ir.primitives`` and the shim transform contract) never reads
  a model's capabilities — a capability is a policy decision, and a primitive
  is a field edit;
* a converter never reads capability — the policy layer hands it an already
  decided option (``reasoning_cap``), so a converter cannot invent a second
  answer;
* the enforcement passes refuse ``None`` for capabilities, so "unknown, so
  allow everything" cannot come back through a missing argument.

The scans are AST-based, so prose that mentions the name in a docstring or a
comment does not count as a read.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import get_type_hints

import llm_rosetta

from llm_rosetta.ir.context import ConversionContext
from llm_rosetta.ir.model import ResolvedCapabilities
from llm_rosetta.pipeline.enforcement import (
    enforce_vision,
    strip_reasoning_for_non_reasoning,
)

_CORE = Path(llm_rosetta.__file__).parent

#: Names that, used as a value, mean "this module reads a capability".
_CAPABILITY_NAMES = frozenset(
    {"model_capabilities", "ResolvedCapabilities", "resolve_capabilities"}
)


def _capability_reads(path: Path) -> list[str]:
    """Every AST use of a capability name in *path*, as ``file:line`` strings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    where = path.relative_to(_CORE)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in _CAPABILITY_NAMES:
                hits.append(f"{where}:{node.lineno} {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _CAPABILITY_NAMES:
                hits.append(f"{where}:{node.lineno} {node.attr}")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _CAPABILITY_NAMES:
                    hits.append(f"{where}:{node.lineno} {alias.name}")
    return hits


def _files(*entries: str) -> list[Path]:
    out: list[Path] = []
    for entry in entries:
        base = _CORE / entry
        out.extend([base] if base.is_file() else sorted(base.rglob("*.py")))
    return out


def test_no_transform_reads_model_capabilities():
    """``ir.primitives`` and the shim transform contract are field edits only."""
    offenders = [
        hit
        for path in _files("ir/primitives", "contracts/transform.py")
        for hit in _capability_reads(path)
    ]
    assert offenders == [], (
        "a transform must not read a capability; that decision is the policy "
        f"layer's (pipeline/enforcement.py): {offenders}"
    )


def test_no_converter_reads_capabilities():
    """A converter reads the option the policy layer decided, never capability."""
    offenders = [
        hit for path in _files("converters") for hit in _capability_reads(path)
    ]
    assert offenders == [], (
        "a converter must not read capability; it reads the options the policy "
        f"layer set (e.g. reasoning_cap): {offenders}"
    )


def test_the_enforcement_passes_require_capabilities():
    """No ``None`` default on ``capabilities``: the unknown state is gone."""
    for fn in (enforce_vision, strip_reasoning_for_non_reasoning):
        param = inspect.signature(fn).parameters["capabilities"]
        assert param.default is inspect.Parameter.empty, (
            f"{fn.__name__} must require capabilities, not default it to None"
        )
        # ``from __future__ import annotations`` makes the annotation a string,
        # so resolve it before comparing to the type.
        assert get_type_hints(fn)["capabilities"] is ResolvedCapabilities, (
            f"{fn.__name__} must take a ResolvedCapabilities"
        )
        assert param.kind is inspect.Parameter.KEYWORD_ONLY


def test_the_scan_can_see_a_read():
    """Prove the guard reaches a real read, not only prose."""
    probe = (
        "from llm_rosetta.ir.model import ResolvedCapabilities\n"
        "def f(ctx):\n"
        "    return ctx.model_capabilities\n"
    )
    tmp = _CORE / "ir" / "primitives" / "_probe_never_written.py"
    try:
        tmp.write_text(probe, encoding="utf-8")
        hits = _capability_reads(tmp)
    finally:
        tmp.unlink()
    # Both the import and the attribute read are caught.
    assert any("ResolvedCapabilities" in h for h in hits)
    assert any("model_capabilities" in h for h in hits)


def test_an_enforcement_call_site_never_passes_none():
    """The pipeline may skip a pass, but it never calls one with ``None``."""
    tree = ast.parse(
        (_CORE / "pipeline" / "chat" / "pipeline.py").read_text(encoding="utf-8")
    )
    offenders: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = (
            func.id
            if isinstance(func, ast.Name)
            else func.attr
            if isinstance(func, ast.Attribute)
            else None
        )
        if name not in {"enforce_vision", "strip_reasoning_for_non_reasoning"}:
            continue
        for kw in node.keywords:
            if kw.arg == "capabilities" and isinstance(kw.value, ast.Constant):
                if kw.value.value is None:
                    offenders.append(f"pipeline.py:{node.lineno}")
    assert offenders == [], offenders


#: The response stages' implementations.  A path that calls one directly has
#: gone around the declared order (#1908).
_RESPONSE_STAGE_IMPLS = frozenset(
    {"restore_custom_tool_calls", "restore_client_tool_names", "restore_mcp_calls"}
)


def _called_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def test_the_response_body_leg_does_not_bypass_the_order_table():
    pipeline = _CORE / "pipeline" / "chat" / "pipeline.py"
    assert "apply_body_stages" in _called_names(pipeline)
    assert _called_names(pipeline) & _RESPONSE_STAGE_IMPLS == set()


def test_the_response_stream_leg_does_not_bypass_the_order_table():
    streaming = _CORE / "pipeline" / "chat" / "streaming.py"
    assert "apply_event_stages" in _called_names(streaming)
    assert _called_names(streaming) & _RESPONSE_STAGE_IMPLS == set()


def test_the_conversion_context_can_carry_resolved_capabilities():
    """A guard on the type itself: ``ResolvedCapabilities`` needs no context."""
    caps = ResolvedCapabilities(frozenset({"text"}))
    ctx = ConversionContext()
    # A defensive assertion that the type is usable where a policy layer puts
    # it; the pipeline stores it on itself, not the conversion context, so
    # this only proves the two names import side by side without a cycle.
    assert "text" in caps
    assert ctx.options == {}
