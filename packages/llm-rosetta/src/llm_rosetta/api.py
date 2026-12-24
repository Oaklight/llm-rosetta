"""The small public surface that hosts import from ``llm_rosetta`` (#1630).

A host (the gateway) builds on core through this module and
:mod:`llm_rosetta.contracts`; a shim builds on the contracts alone.
Everything else under ``llm_rosetta`` is internal and may move in any release
(``llm_rosetta._tiers`` states each module's tier).

The two allowed import prefixes are:

- ``llm_rosetta.api`` (this module)
- ``llm_rosetta.contracts`` and its submodules (``contracts.usage`` as a
  package, never its submodules)

Every name has one home.  ``llm_rosetta.contracts`` holds what outside parties
implement or receive (the shim data classes, the command and sign-in contracts,
``SURFACE_VERSION``); this module holds what a host calls (the registry, the
loaders, the installer, the converters, ``run_cli``).  A contract name is not
repeated here, and a name that neither needs is not exported at all.  The test
helpers that snapshot and restore the registry are in
:mod:`llm_rosetta.testing`.

Stability rule: within one minor release this module only gains names, and
``SURFACE_VERSION`` (defined in :mod:`llm_rosetta.contracts`) stays put; it is
bumped on a removal or a changed meaning, never on an addition.  A name
that is renamed or removed keeps a deprecated alias for one minor release.  A
breaking change needs an entry in ``scripts/dev/public_api_allowlist.json``,
and ``scripts/dev/public_api_diff.py`` flags it.

This module holds re-exports only.  Core code must never import it: the
dependency runs from the host to core, and an import from inside core would
create a cycle (``tests/test_core_import_boundary.py`` guards this).  Each name
is imported from its most stable home, never from a private ``_`` module.

``__all__`` is a literal list.  Names are grouped by capability, and each group
is sorted.
"""

from __future__ import annotations

from llm_rosetta import (
    ProviderType,
    __version__,
    get_converter_for_provider,
    paths,
    retired_names,
)
from llm_rosetta.ir.passes.tool_names import ToolNameMap
from llm_rosetta.cli import main as run_cli
from llm_rosetta.contracts.command import (
    CORE_COMMAND_NAMES,
    CommandSpec,
    register_command,
    resolve_command,
)
from llm_rosetta.converters import get_converter_class
from llm_rosetta.authoring.ext_scaffold import run_ext_check
from llm_rosetta.extensions import (
    ENV_VAR as EXTENSIONS_DIR_ENV,
)
from llm_rosetta.extensions import (
    ExtensionIndex,
    CliInstallError,
    ExtensionInstallError,
    IndexEntry,
    InstalledExtension,
    KindLoadError,
    PathEntry,
    RemovalPlan,
    RemovalResult,
    UpdatePlan,
    extension_origin,
    plan_removal,
    plan_updates,
    remove_with_programs,
    check_external,
    configure_extensions_dir,
    choose_release,
    entry_problems,
    extensions_dir,
    tool_bin_dir,
    tools_dir,
    import_extension_module,
    install_cli,
    install_from_index,
    install_wheel,
    installed_extensions,
    list_extensions,
    load_index,
    missing_dependencies,
    parse_index,
    register_kind_handler,
    remove_extension,
    retired_entry_points,
    select_entry,
    version_key,
)
from llm_rosetta.converters.base.errors import UnrepresentableFinishReason
from llm_rosetta.converters.base.helpers import strip_internal_metadata
from llm_rosetta.fidelity import FidelityChecker
from llm_rosetta.formats import (
    FORMAT_SPECS,
    MODEL_TYPES,
    FormatSpec,
    spec_for,
)
from llm_rosetta.batch import (
    BatchReadError,
    batch_results_to_ir,
    batch_to_ir,
    ir_to_batch,
    ir_to_batch_results,
    job_from_provider,
    render_job_counts,
    render_job_state,
)
from llm_rosetta.formats.batch import (
    BatchSpec,
    batch_spec_for,
)
from llm_rosetta.formats.catalog import default_format, default_path
from llm_rosetta.pipeline.tool_locations import (
    ToolDeclaration,
    ToolSearchDeclaration,
    deferred_tool_names,
    find_tool_search_declaration,
    read_tool_declarations,
)
from llm_rosetta.model_vocabulary import FORMATS_BY_TYPE
from llm_rosetta.pipeline import (
    ConversionError,
    ConversionPipeline,
    DecisionConversionPipeline,
    EmbeddingConversionPipeline,
    RerankConversionPipeline,
    get_decision_converter,
    get_embedding_converter,
    get_rerank_converter,
    typed_response_usage,
)
from llm_rosetta.pipeline.chat.preread import PreReadRequest, preread_request
from llm_rosetta.pipeline.prefix_cache import (
    PrefixCache,
    convert_messages_request as convert_messages_with_prefix_cache,
    scope_refusal as prefix_cache_refusal,
)
from llm_rosetta.pipeline.enforcement import reasoning_capability
from llm_rosetta.profiling import DeepProfiler
from llm_rosetta.shims import (
    get_shim,
    list_shims,
    load_providers_from_dir,
    register_shim,
    resolve_format,
    resolve_model_type,
    resolve_shim,
    unregister_shim,
)
from llm_rosetta.contracts.shim import ErrorClassRule, SoftErrorPattern
from llm_rosetta.shims.provider_shim import staging_registry
from llm_rosetta.contracts.capabilities import resolve_capabilities
from llm_rosetta.contracts.resolver import match_model_reasoning
from llm_rosetta.shims._loader import (
    PROVIDER_GROUP_FILE,
    builtin_providers_dir,
    describe_vendor_manifest,
    get_model_list_transform,
    leaf_connection,
    load_providers,
    manifest_vocabulary,
    merge_connection,
    plugin_source,
    validate_shim_declaration,
)

from llm_rosetta.contracts.transform import flatten_system_content
from llm_rosetta.ir.model import (
    BatchItem,
    BatchItemCounts,
    BatchItemError,
    BatchJob,
    BatchJobState,
    BatchResultItem,
    ResolvedCapabilities,
    ToolDefinition,
    is_image_part,
    is_tool_result_part,
)
from llm_rosetta.converters.llm.open_responses.mcp_items import (
    approval_request_to_ir as responses_approval_request_from_item,
    approval_request_to_p as responses_approval_request_to_item,
    approval_response_to_ir as responses_approval_response_from_item,
)
from llm_rosetta.ir.tools.mcp_listing import listed_tool
from llm_rosetta.ir.tools.tool_index import (
    ToolSearchHit,
    ToolSearchIndex,
    search_tool_definitions,
)
from llm_rosetta.ir.tools.tool_search import (
    query_from_arguments,
    synthetic_tool_search_name,
    synthetic_tool_search_tool,
)
from llm_rosetta.converters.llm.messages.tool_search_items import (
    messages_tool_search_blocks,
)
from llm_rosetta.converters.llm.open_responses.tool_search_items import (
    responses_tool_search_items,
)


__all__ = [
    # Chat conversion
    "ConversionError",
    "ConversionPipeline",
    "PreReadRequest",
    "PrefixCache",
    "UnrepresentableFinishReason",
    "convert_messages_with_prefix_cache",
    "flatten_system_content",
    "get_converter_class",
    "get_converter_for_provider",
    "prefix_cache_refusal",
    "preread_request",
    # Typed pipelines (embeddings, rerank, decisions)
    "DecisionConversionPipeline",
    "EmbeddingConversionPipeline",
    "RerankConversionPipeline",
    "get_decision_converter",
    "get_embedding_converter",
    "get_rerank_converter",
    "typed_response_usage",
    # Format catalog and model-type vocabulary
    "FORMATS_BY_TYPE",
    "FORMAT_SPECS",
    "FormatSpec",
    "MODEL_TYPES",
    "default_format",
    "default_path",
    "spec_for",
    # Batch surfaces (the per-format record a batch relay reads)
    "BatchSpec",
    "batch_spec_for",
    # Batch codecs (a cross-dialect batch converts through these, offline)
    "BatchItem",
    "BatchItemCounts",
    "BatchItemError",
    "BatchJob",
    "BatchJobState",
    "BatchReadError",
    "BatchResultItem",
    "batch_results_to_ir",
    "batch_to_ir",
    "ir_to_batch",
    "ir_to_batch_results",
    "job_from_provider",
    "render_job_counts",
    "render_job_state",
    # Provider and shim names
    "ProviderType",
    "retired_names",
    # The one on-disk layout (#2070)
    "paths",
    # Shim registry, read side
    "ErrorClassRule",
    "ResolvedCapabilities",
    "SoftErrorPattern",
    "get_model_list_transform",
    "get_shim",
    "list_shims",
    "match_model_reasoning",
    "reasoning_capability",
    "resolve_capabilities",
    "resolve_format",
    "resolve_model_type",
    "resolve_shim",
    # Shim registry, write side and loaders
    "PROVIDER_GROUP_FILE",
    "builtin_providers_dir",
    "describe_vendor_manifest",
    "leaf_connection",
    "load_providers",
    "load_providers_from_dir",
    "manifest_vocabulary",
    "merge_connection",
    "plugin_source",
    "register_shim",
    "staging_registry",
    "unregister_shim",
    "validate_shim_declaration",
    # Subcommands a distribution adds to the ``llm-rosetta`` dispatcher
    "CORE_COMMAND_NAMES",
    "CommandSpec",
    "register_command",
    "resolve_command",
    "run_cli",
    # Installed extensions and what happened to each at load time
    "list_extensions",
    # Extension authoring: the check a generated extension's own test runs
    "run_ext_check",
    # The code that loads one kind of an extension, registered by the layer that owns it
    "KindLoadError",
    "register_kind_handler",
    # Installing extensions (a standard-library installer, the extension index and
    # the directory manager)
    "CliInstallError",
    "EXTENSIONS_DIR_ENV",
    "ExtensionIndex",
    "ExtensionInstallError",
    "IndexEntry",
    "InstalledExtension",
    "PathEntry",
    "RemovalPlan",
    "RemovalResult",
    "UpdatePlan",
    "check_external",
    "choose_release",
    "configure_extensions_dir",
    "entry_problems",
    "extension_origin",
    "extensions_dir",
    "import_extension_module",
    "install_cli",
    "install_from_index",
    "install_wheel",
    "installed_extensions",
    "load_index",
    "missing_dependencies",
    "parse_index",
    "plan_removal",
    "plan_updates",
    "remove_extension",
    "remove_with_programs",
    "retired_entry_points",
    "select_entry",
    "tool_bin_dir",
    "tools_dir",
    "version_key",
    # Fidelity and profiling
    "DeepProfiler",
    "FidelityChecker",
    # IR the host inspects
    "ToolDeclaration",
    "ToolDefinition",
    "ToolNameMap",
    "is_image_part",
    "is_tool_result_part",
    "listed_tool",
    "read_tool_declarations",
    "responses_approval_request_from_item",
    "responses_approval_request_to_item",
    "responses_approval_response_from_item",
    "strip_internal_metadata",
    # Tool search bridge (#394)
    "ToolSearchDeclaration",
    "ToolSearchHit",
    "ToolSearchIndex",
    "deferred_tool_names",
    "find_tool_search_declaration",
    "messages_tool_search_blocks",
    "query_from_arguments",
    "responses_tool_search_items",
    "search_tool_definitions",
    "synthetic_tool_search_name",
    "synthetic_tool_search_tool",
    # Version
    "__version__",
]
