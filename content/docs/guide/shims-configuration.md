---
title: "Configuration and capabilities"
---


## Reasoning Configuration

Since v0.6.8, provider shims can declare how they handle reasoning effort and disabled state via the `reasoning` section in `provider.yaml`. This replaces the previously hardcoded effort mapping branches in each converter.

### `ReasoningCapability` Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `disabled` | `"omit"` \| `"thinking_disabled"` | `"omit"` | How to serialize `mode: "disabled"` — omit the field entirely, or emit a provider-specific disabled marker |
| `effort_field` | `"reasoning_effort"` \| `"output_config.effort"` \| ... | `"reasoning_effort"` | Where the provider expects the effort value in the request body |
| `thinking_type` | `"enabled"` \| `"adaptive"` \| `null` | `null` | Force `thinking.type` to this value; `null` means no override |
| `max_effort` | effort level or `null` | `null` | Highest effort level this shim should emit; higher values are clamped |
| `effort_map` | `{IR_level: provider_string}` | identity | Mapping from IR effort levels to provider-specific effort strings |

### Example: Declaring Reasoning in `provider.yaml`

```yaml
name: anthropic--messages
model_type: llm
format: messages
connection:
  base_url: https://api.anthropic.com
  api_key_env: ANTHROPIC_API_KEY
reasoning:
  disabled: thinking_disabled
  effort_field: output_config.effort
  effort_map:
    minimal: low
    low: low
    medium: medium
    high: high
    xhigh: xhigh
    max: max
```

```yaml
name: openai--chat_completions
model_type: llm
format: chat_completions
connection:
  base_url: https://api.openai.com/v1
  api_key_env: OPENAI_API_KEY
reasoning:
  disabled: omit
  effort_field: reasoning_effort
  max_effort: high
  effort_map:
    minimal: low
    low: low
    medium: medium
    high: high
    xhigh: high
    max: high
```

### Per-Model Overrides (`model_overrides`)

When models under the same provider have different reasoning capabilities, use `model_overrides` to declare per-model config. Each override inherits provider-level defaults for unset fields, keyed by **upstream model ID** (post-alias):

```yaml
name: argo--messages
model_type: llm
format: messages
reasoning:
  thinking_type: enabled       # default for most models
  effort_map: { ... }
  model_overrides:
    claudeopus47:
      thinking_type: adaptive  # Vertex AI requires adaptive
```

The gateway resolves the upstream model ID after alias resolution (e.g. `argo:claude-opus-4.7` → `claudeopus47`) and applies the matching override if found.

### How It Works

1. The gateway injects the shim's `ReasoningCapability` into `ConversionContext` before conversion. If the upstream model has a `model_overrides` entry, that override takes precedence
2. All four converters call the shared `apply_reasoning_config()` helper, which:
    - Looks up the IR effort in the shim's `effort_map`
    - Clamps to `max_effort` if set
    - Serializes `mode: "disabled"` according to the `disabled` strategy
    - Places the effort value in the correct field via `effort_field`
    - Applies `thinking_type` override if set (e.g. forces `enabled` → `adaptive` for Vertex AI models)
3. Input normalization (`normalize_reasoning_input()`) converts provider-native values like `"none"`, `"xhigh"`, `"max"` to IR-canonical form before conversion begins

!!! note "Safety: `thinking_type: enabled` without `budget_tokens`"
    Anthropic requires `budget_tokens` when `thinking.type = "enabled"`. If a `thinking_type: enabled` override is applied but the request has no `budget_tokens`, the helper automatically falls back to `"adaptive"` to avoid an invalid payload.

If a shim does not declare a `reasoning` section, default behavior is used (effort passed through as-is, disabled → omitted).

For full details on the IR effort ladder and per-provider mapping tables, see [Reasoning / Thinking Parameters](reasoning/).
## Capability Flags

Beyond reasoning, shims can declare provider-level capability flags that control converter behavior:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `tools.custom_tools` | `bool` | `False` | Whether the provider's API natively accepts `{type: "custom"}` tool definitions. When `False`, custom tools are downgraded to function wrappers with a synthesized JSON schema. |
| `hoist_system_messages` | `bool` | `True` | Rewrite mid-conversation system/developer messages as user-role `[System: ...]` envelopes to preserve prompt cache prefix stability. |
| `tools.multimodal_result` | `bool \| None` | `None` | Whether the provider supports multimodal content (images, files) in tool results natively. `None` defers to the converter's class-level default. `True` forces native pass-through; `False` forces dual-encoding (text fallback + synthetic user message). |
| `tools.tool_call_parser` | `string \| None` | `None` | Response-side text tool-call rescue dialect (`hermes`, `mistral`, `llama3_json`, `qwen3_xml`, `kimi_k2`, `xml_invoke`, `json_fence`). Runs only when the request declared tools and the turn carries no structured call; an unknown value is refused at load. |
| `tools.tool_call_renderer` | `string \| None` | `None` | Request-side renderer dialect for historical tool calls (and dialect-specific tool results). Same ids as `tools.tool_call_parser` and independent of it; an unknown value is refused at load. |

Example in `provider.yaml`:

```yaml
name: my-provider
model_type: llm
format: chat_completions
tools:
  custom_tools: true
  multimodal_result: false
hoist_system_messages: true
```

These flags are injected into `ConversionContext.options` at conversion time, so converters can query them without knowing which shim is active.

### Text tool-call rescue and rendering { #tool-call-dialects }

Some chat templates have no structured tool-call field: the model writes the
call into its text. A shim can opt into reading that text back on the response
leg with `tools.tool_call_parser`, and independently opt into writing history
in the same dialect on the request leg with `tools.tool_call_renderer`. The
loader and published schema refuse any dialect id not in this table:

| Dialect | Wire shape | Tool-result markup on the request leg |
|---------|------------|---------------------------------------|
| `hermes` | `tool_call` JSON line | `<tool_response>` user message |
| `mistral` | `TOOL_CALLS` JSON array line | `[TOOL_RESULTS]` user message |
| `llama3_json` | `python_tag` JSON line | left as an ordinary `role: "tool"` message |
| `qwen3_xml` | Qwen3 XML function block | `<tool_response>` user message |
| `kimi_k2` | Kimi K2 tool-calls section | `## Return of NAME` user message |
| `xml_invoke` | XML invoke block | `<function_results>` user message |
| `json_fence` | fenced JSON object | left as an ordinary `role: "tool"` message |

Exact shapes for one call `get_weather` with `{"city": "Paris"}`:

```text
hermes      <tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>
mistral     [TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]
llama3_json <|python_tag|>{"name": "get_weather", "arguments": {"city": "Paris"}}
qwen3_xml   <tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>
kimi_k2     <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|><|tool_calls_section_end|>
xml_invoke  <function_calls><invoke name="get_weather"><parameter name="city">Paris</parameter></invoke></function_calls>
json_fence  ```json
            {"name": "get_weather", "arguments": {"city": "Paris"}}
            ```
```

Both legs share these rules:

- **Opt-in per shim and independent.** `tool_call_parser` only affects response
  reading; `tool_call_renderer` only affects the request IR. Declaring one does
  not enable the other, and neither is inferred from a model name.
- **Response gates.** Rescue runs only when the request declared tools, the
  turn has no structured call, the marker occupies a line or block of its own,
  the call is complete, and the tool name is one the request declared. Prose
  mentioning a marker, inline examples, partial markers and undeclared names
  stay text; a detected marker that cannot be parsed is reported as a
  conversion warning. A rescued call gets a deterministic `rescued_<digest>`
  id. Body and streaming paths share the parser; the line-aware stream buffer
  reassembles a marker split across chunks.
- **Request rules.** Rendering runs after target tool-name mapping, so the
  markup names the tools the request declares. It is copy-on-write: the input
  IR is not mutated, and tool definitions, the system instruction, non-tool
  text and provider metadata are left exactly as they were. Historical calls
  are appended to the assistant text as line-isolated markup. For a dialect
  with a text result container, each tool result becomes a `user` message at
  the result's position; `llama3_json` and `json_fence` leave tool results as
  ordinary `role: "tool"` messages.
- **Round-trip limits.** JSON arguments round-trip exactly for every dialect
  except the two XML ones: `qwen3_xml` and `xml_invoke` carry parameter values
  as text, so non-string arguments are stringified and come back as strings,
  and a value containing `</parameter>` cannot be recovered by the
  line-isolated parser. Malformed or ambiguous blocks stay text.
- **Unknown ids are refused.** `ProviderShim` validation and the YAML loader
  reject an unknown `tool_call_parser` or `tool_call_renderer`; a shim that
  omits both leaves request and response unchanged.

```yaml
name: my-provider
model_type: llm
format: chat_completions
tools:
  custom_tools: true
  tool_call_parser: hermes     # response: rescue calls written into text
  tool_call_renderer: hermes   # request: render historical calls as text
```

### Declaring a batch surface { #batch-declaration }

Batch capability is a provider fact and is never inferred from the wire
family. A shim declares it in `provider.yaml`:

```yaml
batch:
  dialect: openai_file      # anthropic_inline, gemini_inline, gemini_file, or emulated
  supports_files: true      # the upstream's Files API is usable for uploads
  # create_path: ...        # optional overrides of the dialect's documented paths
  # retrieve_path: ...
  # cancel_path: ...
  # results_path: ...
```

| Field | Type | Meaning |
| --- | --- | --- |
| `dialect` | `str` | A codec id the shim's own `(model_type, format)` batch record offers, or `emulated` |
| `supports_files` | `bool` | Whether the upstream's Files API is usable for uploads (default `false`) |
| `create_path` / `retrieve_path` / `cancel_path` / `results_path` | `str \| None` | Path overrides, for a vendor that serves the surface elsewhere |

The loader validates `dialect` against the format's own batch record, so a
lane cannot name another format's container by mistake; `emulated` is a
declaration, not a codec, and is the only way to opt into gateway-run
emulation. A shim that declares nothing has **none**: its batch calls answer
the wire family's `400` envelope and are never downgraded to emulation. There
is no per-provider config override — the declaration lives on the shim. See
[Batch API](batch/).
## Request Constraints

Three different things can be true of a request field, and until #1460 only
one of them had a home:

| What the upstream says | Where it is declared | Example |
| --- | --- | --- |
| it **refuses** the field | a transform (`strip_fields`, `drop_refused_fields`) | the ChatGPT plan route drops `temperature` |
| it **requires** the field and has no default of its own | `request_constraints` on the converter, overridable per shim | the Messages API requires `max_tokens` |
| it **restricts** the value | `request_constraints` (`ranges`) | zhipu accepts `temperature` up to 1.0, not 2.0 |

The dialect's requirement lives on the converter
(`MessagesConverter.request_constraints`), because every shim that speaks that
format — including shims shipped outside this repository — needs the same
value. A vendor speaks for its own upstream, so a shim's `request:` section
overrides the dialect per path:

```yaml
request:
  # IR path → the value written when the client names none
  defaults:
    generation.max_tokens: 2048   # this vendor caps lower than the dialect's 4096
  # IR path → the range this upstream accepts
  ranges:
    generation.temperature: { min: 0.0, max: 1.0, on_out_of_range: clamp }
```

- Keys are **IR paths** (`generation.max_tokens`), not wire field names: the
  constraint is applied to the IR before a dialect writes it, so one entry
  covers every chat format, and a conversion warning files the change under
  that path.
- An explicit `null` counts as "the client named no value", for every field of
  the IR generation config. It is removed before the defaults apply, so a
  `null` never reaches a writer (#1459).
- `on_out_of_range` is `clamp` (write the nearest bound), `drop` (remove the
  field so the upstream default applies) or `reject` (fail the conversion).
  Each is reported — a clamp is otherwise invisible. The key is **required**
  in `provider.yaml`: a range without a policy fails to load, because a
  default policy would change a value the client sent without the declaration
  saying so. (A programmatically built `Range` still defaults to `clamp`.)
- A path that does not name a real IR field is refused when the shim loads: a
  declaration that silently matches nothing is worse than one that fails.
- An absent or empty declaration leaves the dialect's value in place, so a shim
  with no `request:` section produces exactly the body it did before.

The target converter applies the constraints to the request it is about to
write — its own dialect's when used directly, and the merged dialect-plus-shim
declaration when the conversion pipeline hands one over. The pipeline's own IR
keeps what the source request carried, so an injected default is recorded in
the request log's `injected` field rather than read back as a client value.

zhipu is the first shim to declare a range: that lane accepts `temperature` up
to 1.0 (OpenAI allows 2.0) and `top_p` within `[0.01, 1.0]`, so an out-of-range
value is clamped and reported instead of reaching an upstream that would reject
it or read a different value than the client asked for.
