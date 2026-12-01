---
title: API Layers & Import Guide
---

# API Layers & Import Guide

LLM-Rosetta organizes its public API into three stability tiers. This guide helps you choose the right import path and understand what each tier promises.

## Stability Tiers

### Stable API

Symbols you can rely on across minor versions. These are the recommended imports for most users.

| Category | Symbols | Import from |
|----------|---------|-------------|
| Converters | `ChatCompletionsConverter`, `MessagesConverter`, `GoogleGenerateConverter`, `OpenAIResponsesConverter`, `OpenResponsesConverter`, `BaseConverter` | `llm_rosetta` |
| Context | `ConversionContext`, `StreamContext` | `llm_rosetta` |
| Convenience | `detect_provider`, `get_converter_for_provider`, `convert`, `ProviderType` | `llm_rosetta` |
| Core IR types | `Message`, `IRRequest`, `IRResponse`, `ContentPart`, `TextPart`, `ToolCallPart`, stream events, etc. | `llm_rosetta.ir.model` |

```python
# Recommended: stable imports
from llm_rosetta import ChatCompletionsConverter, MessagesConverter
from llm_rosetta import ConversionContext
from llm_rosetta.ir.model import Message, IRRequest, IRResponse, TextPart
```

### Advanced API

Useful for power users who need fine-grained control. These may change in minor versions, but will be documented in the changelog.

| Category | Examples | Import from |
|----------|----------|-------------|
| Type guards | `is_text_part`, `is_tool_call_part`, `is_stream_start_event`, `is_message`, etc. | `llm_rosetta.ir.model.type_guards`, `llm_rosetta.ir.model.messages` |
| Message factories | `create_system_message`, `create_user_message`, `create_assistant_message`, `create_tool_message` | `llm_rosetta.ir.model.messages` |
| Content helpers | `extract_text_content`, `extract_all_text`, `extract_tool_calls`, `create_tool_result_message` | `llm_rosetta.ir.model.helpers` |
| Extension guards | `is_extension_item` | `llm_rosetta.ir.model.extensions_experimental` |

```python
# Advanced: import from submodules
from llm_rosetta.ir.model.type_guards import is_text_part, is_tool_call_part
from llm_rosetta.ir.model.messages import create_user_message
from llm_rosetta.ir.model.helpers import extract_text_content
```

!!! note
    These symbols are also importable from `llm_rosetta.ir.model` for convenience, but they are not part of the stable `__all__` surface.

### Internal API

Implementation details used within the library. Import at your own risk — these may change without notice.

| Category | Examples | Import from |
|----------|----------|-------------|
| Type mappings | `TYPE_CLASS_MAP`, `get_part_type`, `isinstance_part` | `llm_rosetta.ir.model.type_guards` |
| Validation | `ValidationError`, `validate_ir_request`, `validate_ir_response` | `llm_rosetta.ir.model.validation` |
| Ops base classes | `BaseContentOps`, `BaseToolOps`, `BaseMessageOps`, `BaseConfigOps` | `llm_rosetta.converters.base.content`, `llm_rosetta.converters.base.tools`, etc. |
| Schema utilities | `sanitize_schema` | `llm_rosetta.converters.base.tools.schema` |
| Content helpers | `convert_content_blocks_to_ir`, `convert_ir_content_blocks_to_p` | `llm_rosetta.converters.base.tools.content` |
| Orphan fix | `normalize_tool_pairing`, `strip_orphaned_tool_config` | `llm_rosetta.ir.tools.orphan_fix` |

```python
# Internal: use deep submodule imports
from llm_rosetta.ir.model.validation import validate_ir_request
from llm_rosetta.converters.base.helpers import sanitize_schema
```

## Quick Reference

```text
llm_rosetta                              # Stable: converters, context, convenience
llm_rosetta.ir.model                     # Stable: core IR data types
llm_rosetta.ir.context                   # Stable: ConversionContext, StreamContext
llm_rosetta.ir.model.type_guards         # Advanced: is_*_part, is_*_event guards
llm_rosetta.ir.model.messages            # Advanced: create_*, is_*_message
llm_rosetta.ir.model.helpers             # Advanced: extract_*, create_tool_result_message
llm_rosetta.ir.model.validation          # Internal: validation utilities
llm_rosetta.converters.base              # Stable: BaseConverter
llm_rosetta.converters.base.content      # Internal: BaseContentOps
llm_rosetta.converters.base.tools        # Internal: BaseToolOps + tool helpers (schema, orphan fix, batch, intrinsic, etc.)
llm_rosetta.converters.base.helpers      # Internal: non-tool utility functions (cache, reasoning, truncate, etc.)
```

## CI Enforcement

The export surface is enforced by `tests/test_public_api.py`. If you add a new symbol to any `__all__`, the test will fail unless you update the expected export list. This prevents accidental surface growth.
