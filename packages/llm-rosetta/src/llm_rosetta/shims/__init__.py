"""Provider shim layer — identity cards for LLM providers.

Importing this package automatically registers the built-in shims
(OpenAI, Anthropic, Google, DeepSeek, Volcengine, etc.) and discovers
the shims of every installed extension (:mod:`llm_rosetta.extensions`).

Public API:

- **Registration** (startup): ``register_shim``, ``load_providers_from_dir``
- **Query** (per request): ``get_shim``, ``list_shims``, ``resolve_format``,
  ``resolve_model_type``
- **Transforms**: ``apply_transforms``, ``strip_fields``, ``rename_field``, ``set_defaults``

External shim sources — directory and archive loaders, the standalone
package catalog and scheduled removals — live in
:mod:`llm_rosetta_gateway.shims`; they need the gateway's HTTP client.
"""

from llm_rosetta.contracts.shim import (
    ConnectionConfig,
    ProviderShim,
    ReasoningCapability,
    ToolsConfig,
)
from .provider_shim import (
    get_shim,
    list_shims,
    register_shim,
    resolve_model_type,
    unregister_shim,
)
from llm_rosetta.contracts.resolver import resolve_format, resolve_shim
from llm_rosetta.contracts.transform import (
    IRTransform,
    Transform,
    TransformContext,
    apply_ir_transforms,
    apply_transforms,
    default_message_field,
    default_tool_description,
    force_fields,
    rewrite_harmony_tool_calls,
    rename_field,
    replace_message_field,
    set_defaults,
    strip_fields,
    strip_fields_for_model,
)

# Scan provider directories and register shims from YAML + transforms.py.
from llm_rosetta.extensions import register_kind_handler as _register_kind_handler

from ._extension import forget_extension_shims as _forget_extension_shims
from ._extension import load_extension_shims as _load_extension_shims
from ._loader import load_builtin_providers as _load_builtin_providers
from ._loader import load_providers_from_dir

# The extension loader knows no shim: this is how it registers one.  It has to
# be in place before the first extension load, which ``llm_rosetta/__init__``
# runs once this package has imported.
_register_kind_handler("shims", _load_extension_shims, undo=_forget_extension_shims)
_load_builtin_providers()

__all__ = [
    "ConnectionConfig",
    "ToolsConfig",
    "ProviderShim",
    "ReasoningCapability",
    "register_shim",
    "unregister_shim",
    "get_shim",
    "list_shims",
    "resolve_format",
    "resolve_model_type",
    "resolve_shim",
    # Transforms
    "Transform",
    "apply_transforms",
    "force_fields",
    "strip_fields",
    "rename_field",
    "set_defaults",
    "replace_message_field",
    "default_message_field",
    "default_tool_description",
    "rewrite_harmony_tool_calls",
    "strip_fields_for_model",
    # IR transforms
    "IRTransform",
    "TransformContext",
    "apply_ir_transforms",
    "load_providers_from_dir",
]
