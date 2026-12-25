"""Every shipped shim must pass the schema this repository publishes.

``provider.schema.json`` is the contract an external shim is checked against,
and it closes each object with ``additionalProperties: false``.  A key the
loader starts accepting but the schema never gains therefore makes our own
built-in shims fail our own contract — which happened once: ``batch:`` has
been parsed since B1 of #1509, but the schema only learned it when B3 turned
the first four declarations on.

Validating the leaves rather than the loader's key constants is deliberate:
it catches the practical case (a field added to a shipped ``provider.yaml``
without a schema entry) whatever route the loader took to accept it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

import llm_rosetta
from llm_rosetta._vendor.yaml import load as yaml_load
from llm_rosetta.api import builtin_providers_dir

_SCHEMA = (
    Path(llm_rosetta.__file__).parent / "shims" / "_loader" / "provider.schema.json"
)


def _leaf_shims() -> list[tuple[str, dict[str, Any]]]:
    """Every built-in leaf (a ``provider.yaml`` with identity keys), by path."""
    leaves: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(Path(builtin_providers_dir()).rglob("provider.yaml")):
        data = yaml_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict) and "format" in data and "model_type" in data:
            leaves.append((str(path.relative_to(Path(builtin_providers_dir()))), data))
    return leaves


_LEAVES = _leaf_shims()


def _validator() -> Any:
    schema = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def test_the_walk_found_the_registry():
    """A guard on the test itself: an empty walk would prove nothing."""
    assert _LEAVES, "no built-in leaf shim was found"


@pytest.mark.parametrize(
    ("relative_path", "data"), _LEAVES, ids=[p for p, _ in _LEAVES]
)
def test_a_shipped_leaf_passes_the_published_schema(relative_path, data):
    errors = sorted(_validator().iter_errors(data), key=lambda error: list(error.path))
    assert not errors, "\n".join(
        f"{relative_path}: {'/'.join(str(part) for part in error.path) or '<root>'}: "
        f"{error.message}"
        for error in errors
    )


def test_the_schema_carries_hint_msg():
    base = {"name": "vendor--messages", "format": "messages", "model_type": "llm"}
    for hint in ("Regional endpoint", {"en": "Regional endpoint", "zh": "区域端点"}):
        assert not list(_validator().iter_errors(dict(base, hint_msg=hint)))

    assert list(_validator().iter_errors(dict(base, hint_msg={"en": 1})))


def test_the_schema_names_every_batch_key_the_loader_reads():
    """The one block that used to be missing, pinned by name.

    A future key added to ``BatchDeclaration`` without a schema entry fails
    the per-leaf validation above as soon as a built-in shim uses it; this
    check makes the batch block's own coverage explicit instead of incidental.
    """
    schema = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    batch = schema["definitions"]["shim"]["properties"]["batch"]
    assert batch["required"] == ["dialect"]
    assert set(batch["properties"]) == {
        "dialect",
        "supports_files",
        "create_path",
        "retrieve_path",
        "cancel_path",
        "results_path",
    }


def test_the_schema_carries_the_403_class_rules_the_loader_reads():
    """A shim's ``error_class_rules`` is part of the published contract.

    The loader parses the key, and the schema closes every object with
    ``additionalProperties: false``.  Without this block ``ext check`` would
    reject the very shim the loader accepts, so the key's shape is pinned
    here rather than only where a built-in shim happens to use it.
    """
    base = {"name": "vendor--messages", "format": "messages", "model_type": "llm"}
    good = dict(
        base,
        error_class_rules=[
            {"pattern": "subscription is required", "class": "credential"}
        ],
    )
    assert not list(_validator().iter_errors(good))

    bad = dict(base, error_class_rules=[{"pattern": "x", "class": "typo"}])
    assert list(_validator().iter_errors(bad))
