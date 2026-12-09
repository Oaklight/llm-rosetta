"""The model-type vocabulary: the capability categories a format belongs to.

This module is a leaf: it imports nothing from the rest of the package, so both
the format catalog (:mod:`llm_rosetta.formats.catalog`) and the ``contracts``
usage normalizer (:mod:`llm_rosetta.contracts.usage.normalize`) can read the
canonical tuple without either importing the other.  The catalog re-exports
:data:`MODEL_TYPES` under its own name, so ``llm_rosetta.formats.MODEL_TYPES``
keeps working.
"""

from __future__ import annotations

__all__ = ["MODEL_TYPES"]

#: Capability categories, in display order.  A category, its shim directory
#: and its route share one spelling, taken from the endpoint the type serves
#: (``/v1/embeddings``, ``/v1/decisions``); ``llm`` keeps its name because chat
#: has no single endpoint.
MODEL_TYPES: tuple[str, ...] = ("llm", "embeddings", "rerank", "decisions")
