"""YAML reading for extension commands.

An extension may import only the standard library and
``llm_rosetta.contracts.*``.  A migration command that reads a legacy YAML
config therefore needs a parser on this surface.  This module re-exports the
vendored, stdlib-only parser core already uses for ``provider.yaml`` and
``plugin.yaml``, so an extension and the loader cannot disagree about what a
document means.

``load`` mirrors ``yaml.safe_load``: it produces only ``dict``, ``list``,
``str``, ``int``, ``float``, ``bool`` and ``None``.  The supported subset is
core's: mappings, sequences, scalars, flow style, block scalars, comments and
multi-document streams.  Anchors, aliases, tags and merge keys are not
implemented; a document that uses them raises rather than being guessed at.
"""

from __future__ import annotations

from llm_rosetta._vendor.yaml import load, load_all

__all__ = ["load", "load_all"]
