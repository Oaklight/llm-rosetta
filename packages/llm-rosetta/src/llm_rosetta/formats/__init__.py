"""The format catalog: record type, records, and body-shape detection."""

from llm_rosetta.contracts.usage.semantics import register_standard_shapes
from llm_rosetta.formats.batch import (
    BATCH_BY_PAIR,
    BATCH_SPECS,
    BY_DIALECT,
    DECLARABLE_DIALECTS,
    BatchLimits,
    BatchSpec,
    batch_spec_for,
    batch_spec_for_dialect,
    batch_specs_for_dialect,
)
from llm_rosetta.formats.catalog import (
    BY_PAIR,
    FORMAT_SPECS,
    MODEL_TYPES,
    spec_for,
)
from llm_rosetta.formats.detect import DETECTORS, Detector, detect_format
from llm_rosetta.formats.spec import FormatSpec

# The usage-shape table lives in ``contracts`` and does not read this catalog:
# the catalog hands it the shape each LLM format declares.
register_standard_shapes(
    {
        spec.format: spec.usage_shape
        for spec in FORMAT_SPECS
        if spec.model_type == "llm" and spec.usage_shape is not None
    }
)

__all__ = [
    "BATCH_BY_PAIR",
    "BATCH_SPECS",
    "BY_DIALECT",
    "BY_PAIR",
    "DECLARABLE_DIALECTS",
    "BatchLimits",
    "BatchSpec",
    "DETECTORS",
    "FORMAT_SPECS",
    "MODEL_TYPES",
    "Detector",
    "FormatSpec",
    "batch_spec_for",
    "batch_spec_for_dialect",
    "batch_specs_for_dialect",
    "detect_format",
    "spec_for",
]
