"""The IR model's shape is pinned to ``IR_VERSION``.

``contracts.IR_VERSION`` rises when an IR value written at the old level
cannot be read at the new one.  Two CI checks depend on that being true:
``scripts/dev/public_api_diff.py`` refuses an IR-model break with no rise, and
an extension release is refused when the running core is below its
``requires.ir``.  Neither of them sees the annotations, though: the public-API
diff compares module-level names and parameter kinds, so changing a
``TypedDict`` field's type — the most common way to make an old IR value
unreadable — is invisible to it.

This test closes that gap.  It reads the ``ir/model`` source (no import, so
it sees exactly what is written) and compares every class's declaration and
field annotations and every union/alias definition against a snapshot
committed beside it: ``tests/fixtures/ir_model_shape.json``, keyed by IR
level.

The class declaration counts as shape: ``TypedDict``'s ``total=False`` sits
there, and it decides whether every bare annotation in the body is optional.
Flipping it turns a value that omits the fields unreadable, exactly like
deleting them — and no annotation changes when it happens.

When this test fails, read the reported change:

* an **added optional field** keeps every old IR value readable.  Update the
  snapshot under the current level — run ``python tests/test_ir_version.py
  --write`` — and no rise is needed;
* anything else (a field removed, renamed or retyped, a union member dropped,
  ``total=`` flipped) can make an old IR value unreadable.  Raise
  ``contracts.IR_VERSION`` (``ir/model/version.py``), then run ``--write``: it
  adds an entry for the new level and keeps the earlier ones.

The snapshot is keyed by level so the history stays readable: what the model
looked like at level 1, at level 2, and so on.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "packages/llm-rosetta/src/llm_rosetta/ir/model"
SNAPSHOT = REPO_ROOT / "tests/fixtures/ir_model_shape.json"

#: Files in ``ir/model`` that hold no IR value shape: the version constant
#: itself and the package's re-exports.
_SKIP = {"__init__.py", "version.py"}


def _text(node: ast.expr) -> str:
    """One annotation or alias, as written, on one line."""
    return " ".join(ast.unparse(node).split())


def _header(node: ast.ClassDef) -> str:
    """The class declaration without its body: bases and keywords as written.

    ``class X(TypedDict, total=False)`` reads ``"TypedDict, total=False"``.
    The keywords carry ``total=``, which changes the meaning of every bare
    annotation in the body; the bases carry inheritance (``TypedDict``,
    another model class).
    """
    parts = [_text(base) for base in node.bases]
    parts.extend(
        f"{keyword.arg}={_text(keyword.value)}"
        for keyword in node.keywords
        if keyword.arg is not None
    )
    return ", ".join(parts)


def _is_alias_value(node: ast.expr) -> bool:
    """Whether an assignment's value describes a type, not a value.

    ``ContentPart = Union[TextPart, ...]`` and ``IRInput = Sequence[...]`` are
    part of the model's shape; ``REDACTED = "<redacted>"`` and
    ``IR_VERSION = 1`` are not.  A subscript or a union expression is the
    syntax both sides of that line agree on.
    """
    return isinstance(node, (ast.Subscript, ast.BinOp))


def module_shape(path: Path) -> dict[str, Any]:
    """The classes and aliases one ``ir/model`` file defines, as written."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            fields: dict[str, str] = {}
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(
                    item.target, ast.Name
                ):
                    fields[item.target.id] = _text(item.annotation)
            classes[node.name] = {"header": _header(node), "fields": fields}
        elif isinstance(node, ast.Assign) and _is_alias_value(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    aliases[target.id] = _text(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            # ``Alias: TypeAlias = ...``
            if node.value is not None and _is_alias_value(node.value):
                aliases[node.target.id] = _text(node.value)
    return {"classes": classes, "aliases": aliases}


def model_shape() -> dict[str, Any]:
    """The whole IR data model: every class's declaration and fields, every alias.

    Keyed by the file the definition lives in (``request``, ``messages``,
    ...), so a definition moving between files is a reported change too.
    """
    shape: dict[str, Any] = {}
    for path in sorted(MODEL_DIR.glob("*.py")):
        if path.name in _SKIP:
            continue
        entry = module_shape(path)
        if entry["classes"] or entry["aliases"]:
            shape[path.stem] = entry
    return shape


def _ir_level() -> str:
    from llm_rosetta.contracts import IR_VERSION  # noqa: PLC0415

    return str(IR_VERSION)


def load_snapshot() -> dict[str, Any]:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def _changes(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Describe how *new* differs from *old*, one line per change."""
    lines: list[str] = []
    for module in sorted(set(old) | set(new)):
        before = old.get(module, {"classes": {}, "aliases": {}})
        after = new.get(module, {"classes": {}, "aliases": {}})
        for name in sorted(set(before["aliases"]) | set(after["aliases"])):
            was = before["aliases"].get(name)
            now = after["aliases"].get(name)
            if was != now:
                lines.append(f"{module}.{name}: {was!r} -> {now!r}")
        for cls in sorted(set(before["classes"]) | set(after["classes"])):
            old_class = before["classes"].get(cls)
            new_class = after["classes"].get(cls)
            if old_class is None and new_class is not None:
                lines.append(
                    f"{module}.{cls}: added ({new_class['header'] or 'no bases'})"
                )
                continue
            if old_class is not None and new_class is None:
                lines.append(f"{module}.{cls}: removed")
                continue
            if old_class is None or new_class is None:
                continue
            if old_class["header"] != new_class["header"]:
                lines.append(
                    f"{module}.{cls} declaration: "
                    f"{old_class['header']!r} -> {new_class['header']!r}"
                )
            old_fields = old_class["fields"]
            new_fields = new_class["fields"]
            for field in sorted(set(old_fields) | set(new_fields)):
                was = old_fields.get(field)
                now = new_fields.get(field)
                if was != now:
                    lines.append(f"{module}.{cls}.{field}: {was!r} -> {now!r}")
    return lines


def test_the_ir_model_matches_its_snapshot():
    level = _ir_level()
    snapshot = load_snapshot()
    current = model_shape()
    assert level in snapshot, (
        f"tests/fixtures/ir_model_shape.json has no entry for IR level {level};"
        " add one with `python tests/test_ir_version.py --write`"
    )
    if snapshot[level] == current:
        return
    changes = _changes(snapshot[level], current)
    message = (
        "the IR model changed at level "
        f"{level}:\n  " + "\n  ".join(changes) + "\n\n"
        "An added optional field keeps old IR values readable: update the "
        "snapshot with `python tests/test_ir_version.py --write`, no rise "
        "needed.\n"
        "Any other change can make an old IR value unreadable: raise "
        "IR_VERSION in packages/llm-rosetta/src/llm_rosetta/ir/model/"
        "version.py, then run the same command; it adds the new level's entry "
        "and keeps the earlier ones."
    )
    # The same stub quirk the other callers work around: ty reads the message
    # parameter as the bool `pytrace` one.
    pytest.fail(message)  # ty: ignore[invalid-argument-type]


def test_the_snapshot_records_every_level_up_to_the_current_one():
    """Levels are declared in order; a skipped one would hide a shape."""
    snapshot = load_snapshot()
    levels = sorted(int(level) for level in snapshot)
    assert levels == list(range(1, int(_ir_level()) + 1))


def test_a_classes_total_keyword_is_part_of_its_shape(tmp_path):
    """``total=False`` -> ``total=True`` changes no annotation and is breaking."""
    path = tmp_path / "model.py"
    path.write_text(
        "class McpAuth(TypedDict, total=False):\n    token: str\n", encoding="utf-8"
    )
    optional = module_shape(path)
    assert optional["classes"]["McpAuth"]["header"] == "TypedDict, total=False"

    path.write_text(
        "class McpAuth(TypedDict, total=True):\n    token: str\n", encoding="utf-8"
    )
    required = module_shape(path)
    assert optional != required
    changes = _changes({"m": optional}, {"m": required})
    assert changes == [
        "m.McpAuth declaration: 'TypedDict, total=False' -> 'TypedDict, total=True'"
    ]


def test_a_classes_base_list_is_part_of_its_shape(tmp_path):
    path = tmp_path / "model.py"
    path.write_text("class A(Base):\n    x: int\n", encoding="utf-8")
    one = module_shape(path)
    path.write_text("class A(Base, Mixin):\n    x: int\n", encoding="utf-8")
    two = module_shape(path)
    assert one["classes"]["A"]["header"] == "Base"
    assert two["classes"]["A"]["header"] == "Base, Mixin"
    assert _changes({"m": one}, {"m": two}) == [
        "m.A declaration: 'Base' -> 'Base, Mixin'"
    ]


def _write() -> None:
    """Record the current shape under the current level, keeping earlier ones."""
    snapshot = load_snapshot()
    snapshot[_ir_level()] = model_shape()
    SNAPSHOT.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        _write()
        print(f"wrote level {_ir_level()} of {SNAPSHOT}")
    else:
        print(json.dumps({_ir_level(): model_shape()}, indent=2, sort_keys=True))
