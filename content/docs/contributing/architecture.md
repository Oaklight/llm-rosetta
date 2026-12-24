---
title: "Architecture guide"
---


System design now lives in [Architecture](../architecture/index/../).

## Converter Structure

[Read this section](../architecture/pipeline/)

### Where to Put New Code

[Read this section](../architecture/pipeline/)

## Shim Layer

[Read this section](../architecture/provider-adaptation/)

## Layering

[Read this section](../architecture/index/../)

## Adding a New Converter

To add support for a new API standard:

1. Create a converter directory under `packages/llm-rosetta/src/llm_rosetta/converters/llm/<name>/`
2. Subclass `BaseConverter` and implement all abstract methods
3. Create ops classes following the pattern above
4. Add one `FormatSpec` to `packages/llm-rosetta/src/llm_rosetta/formats/catalog.py` and register
   its body detector in `formats/detect.py`, then bind the converter class in
   `converters/registry.py`
5. Add a shim under `packages/llm-rosetta/src/llm_rosetta/shims/builtin/<vendor>/llm/` (`<format>/` only beside a second lane, or `provider.yaml` directly for a single one)
6. Add tests under `tests/converters/`
7. Submit a PR

The catalog record is what makes the format visible: the model vocabulary, the
gateway's provider tables, the SSE / error-envelope / usage-shape maps,
auto-detection, the admin picker and the chat routes all derive from it, so no
other file needs a per-format edit.  See existing converters for reference.


## Provider-Specific Data Preservation

[Read this section](../architecture/ir/)

### Stream Dispatch

[Read this section](../architecture/ir/)

## Design Philosophy: Why Everything Goes Through IR

[Read this section](../architecture/ir/)

## Intrinsic Tools Are Derived Tool Calls

[Read this section](../architecture/ir/)

## Citations Across Dialects

[Read this section](../architecture/ir/)

## The Response Legs

[Read this section](../architecture/pipeline/)

### The other direction: a stream folded back into a body

[Read this section](../architecture/pipeline/)

## Round-Trip Compatibility

[Read this section](../architecture/pipeline/)

## Testing

Tests live under `tests/converters/<name>/` mirroring the converter structure. Key patterns:

- **Unit tests** per ops module — test individual conversion functions in isolation
- **Round-trip tests** — convert A → IR → A and assert equivalence
- **Cross-format tests** — convert A → IR → B and validate the output against format B's spec
- **Streaming tests** — verify stream event ordering and lifecycle

Run `make test` to execute the full suite (excluding integration tests that require API keys).


## Gateway Ops Layer

[Read this section](../architecture/gateway/)

### OpsBase Protocol

[Read this section](../architecture/gateway/)

### OpsContext

[Read this section](../architecture/gateway/)

### Module Organization

[Read this section](../architecture/gateway/)

### Usage Pattern

[Read this section](../architecture/gateway/)

### OpsProxyRequest (Special Case)

[Read this section](../architecture/gateway/)

## Gateway Routing Layer

[Read this section](../architecture/gateway/)

### Two call points

[Read this section](../architecture/gateway/)

### Stages

[Read this section](../architecture/gateway/)

### Route identity

[Read this section](../architecture/gateway/)

### Contrast with the Ops layer

[Read this section](../architecture/gateway/)
