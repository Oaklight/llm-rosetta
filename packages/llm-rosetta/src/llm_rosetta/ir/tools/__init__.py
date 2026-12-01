"""Stateless tool helpers — the IR tool layer.

These modules depend on the standard library, ``llm_rosetta.ir.model``
and ``llm_rosetta._vendor`` (the tool search index uses the vendored
sparse-search component).  The converter-facing ``BaseToolOps`` abstract class, the schema
sanitizer that uses the converter cache, and the content/packing helpers that
need ``BaseContentOps`` stay in :mod:`llm_rosetta.converters.base.tools`;
this package is the part of that tree with no converter dependency.
"""

from __future__ import annotations

from .allowed_tools import (  # noqa: F401
    allowed_tool_names,
    allowed_tool_refs,
    provider_allowed_tools_to_ir,
)
from .arguments import (  # noqa: F401
    arguments_text,
    object_arguments,
    parse_tool_arguments,
    with_raw_arguments,
)
from .batch import assign_tool_batch_ids, merge_tool_messages  # noqa: F401
from .call_id import prefixed_tool_call_id, sanitize_tool_call_id  # noqa: F401
from .error_marker import (  # noqa: F401
    TOOL_ERROR_MARKER,
    mark_tool_error,
    mark_tool_error_text,
    warn_tool_error,
    warn_tool_error_dropped,
)
from .tool_index import (  # noqa: F401
    DEFAULT_FIELD_WEIGHTS,
    DEFAULT_MIN_RELATIVE_SCORE,
    ToolSearchHit,
    ToolSearchIndex,
    search_tool_definitions,
)
from .tool_search import (  # noqa: F401
    DEFAULT_SYNTHETIC_NAME,
    query_from_arguments,
    synthetic_tool_search_name,
    synthetic_tool_search_tool,
)
from .intrinsic import (  # noqa: F401
    get_definition_kind,
    get_intrinsic_kind,
    get_native_definition,
    history_native_calls,
    intrinsic_kind_of,
    is_intrinsic,
    is_intrinsic_part,
    make_intrinsic_tool_call,
    make_intrinsic_tool_definition,
    make_intrinsic_tool_result,
)
from .mcp_listing import is_read_only, listed_tool, normalize_annotations  # noqa: F401
from .orphan_fix import (  # noqa: F401
    UNANSWERED_TOOL_CALL,
    UnrepairableToolHistory,
    extract_part_ids,
    log_orphan_warnings,
    normalize_tool_pairing,
    strip_orphaned_tool_config,
)
from .result_pairing import Pairing, pair_results  # noqa: F401
from .spec import CUSTOM_TOOL_SYNTH_PARAMS, tool_spec_of  # noqa: F401
from .strict_mode import ir_strict, write_ir_strict  # noqa: F401

__all__ = [
    "Pairing",
    "pair_results",
    "is_read_only",
    "listed_tool",
    "normalize_annotations",
    "arguments_text",
    "object_arguments",
    "parse_tool_arguments",
    "with_raw_arguments",
    "CUSTOM_TOOL_SYNTH_PARAMS",
    "TOOL_ERROR_MARKER",
    "UNANSWERED_TOOL_CALL",
    "UnrepairableToolHistory",
    "allowed_tool_names",
    "allowed_tool_refs",
    "assign_tool_batch_ids",
    "extract_part_ids",
    "get_definition_kind",
    "get_intrinsic_kind",
    "get_native_definition",
    "history_native_calls",
    "intrinsic_kind_of",
    "ir_strict",
    "is_intrinsic",
    "is_intrinsic_part",
    "log_orphan_warnings",
    "make_intrinsic_tool_call",
    "make_intrinsic_tool_definition",
    "make_intrinsic_tool_result",
    "mark_tool_error",
    "mark_tool_error_text",
    "merge_tool_messages",
    "normalize_tool_pairing",
    "prefixed_tool_call_id",
    "provider_allowed_tools_to_ir",
    "sanitize_tool_call_id",
    "strip_orphaned_tool_config",
    "warn_tool_error",
    "warn_tool_error_dropped",
    "write_ir_strict",
]
