---
title: "Conversion pipeline"
---


The conversion pipeline decodes the source format into IR and encodes it into the target format. Streaming also maintains state on each side.

## Converter Structure

LLM-Rosetta uses a hub-and-spoke architecture where each converter handles bidirectional conversion between a specific API format and the shared IR (Intermediate Representation).

![conversion-pipeline](/assets/en/images/conversion-pipeline.svg)

Every chat converter lives under `packages/llm-rosetta/src/llm_rosetta/converters/llm/<name>/`; embedding, rerank and decision converters live under `converters/embeddings/`, `converters/rerank/` and `converters/decisions/`. All extend `BaseConverter`. The base class uses a **composition pattern** — subclasses declare ops classes for each concern:

```text
converters/llm/<name>/
  converter.py      # Main converter class (extends BaseConverter)
  content_ops.py    # Content part conversion (text, images, refusal, etc.)
  message_ops.py    # Message-level conversion (roles, multi-turn)
  tool_ops.py       # Tool definitions, tool calls, tool results
  config_ops.py     # Request config (temperature, top_p, stream options)
  _constants.py     # Format-specific constants
```

### Where to Put New Code

New features for an existing format (e.g. a new content type, a new field) should be implemented in the **corresponding ops module** of that converter, not in ad-hoc standalone code.

Reuse shared logic from `converters/base/` wherever possible — the base modules provide common building blocks:

| Base Module | Purpose |
|-------------|---------|
| `content.py` | Content part helpers (text, image, refusal) |
| `messages.py` | Message-level utilities |
| `tools.py` | Tool definition and call helpers |
| `reasoning.py` | Reasoning/thinking field handling |
| `schema.py` | JSON Schema normalization |
| `passthrough.py` | Provider-specific passthrough items |
| `context.py` | `ConversionContext` (carries shim, options, state) |

If you find yourself duplicating logic across converters, consider extracting it into a base module.

## The Response Legs

Every dialect answers a turn twice: once as a whole response body, once as a
sequence of stream events.  The two are not the same wire shape — Anthropic's
body is `content: [...]` while its stream is `message_start` →
`content_block_start` / `delta` / `stop` → `message_delta` → `message_stop` —
but they carry the same content, and every rule that has to hold in both places
used to be written twice.

`ir.primitives.expand_response()` turns an IR response into the event sequence a
stream of it would emit.  A non-streaming writer can then be a **fold** over
that primitive: drive the converter's own stream writer event by event and read
the body off what it produced, instead of building the same items a second
time.  `open_responses` is the one dialect that folds today — its body writer
built every output item on its own, beside the stream writer that built the same
items, and the fold removed that duplication.

The other four dialects do not fold, and the reason is measured rather than
stylistic:

| Dialect | Why its body writer is not a fold |
| --- | --- |
| `chat_completions` | The body joins text parts with a space and reasoning parts with a newline; the stream's content-block boundaries are no-ops, so a fold cannot reproduce either join.  `logprobs` and the whole-message `annotations` array have no event at all. |
| `messages` | The body writes whole-block `citations: null`, `cache_control` and `redacted_thinking`; the stream carries some of those facts in other shapes and some not at all.  The body also preserves one block per IR part, which the stream can represent, but a tail would have to re-add the rest. |
| `google_generate` | The body writes image, file and audio parts, and `expand_response` has no event for them.  A fold would drop them without a word — the one loss this design must never introduce. |
| `google_interactions` | The body carries `object` and ISO `created` / `updated`, none of which the stream carries; a refusal part maps to a step type the API does not define. |

The primitive's coverage is pinned.  `tests/test_expand.py` fails when the IR
declares a part type that is neither given an event nor listed as
unrepresentable, so a future fold cannot start dropping a part type unnoticed.
The cross-leg harness (`tests/converters/test_leg_agreement.py`) compares the
two legs in the IR's vocabulary for every dialect — the invariant the fold was a
means to.

### The other direction: a stream folded back into a body

`ir.primitives.fold_response_events()` is the primitive's inverse.  It is not a
writer; it is what the gateway needs when an upstream refuses `stream: false`
(a shim's `connection.stream_required`): the request has to go out as a stream,
and a client that asked for one body has to get one.  The stream processor
already converts each chunk into IR events, so folding those events is the
answer, and `ConversionPipeline.convert_stream_events()` writes the result
through the ordinary response leg — custom-tool restore, tool-name restore, the
source shim's transforms and the source writer are the same code the JSON path
runs, so the two cannot answer differently.

The round trip is the property: `fold(expand(turn))` is `turn`, compared with
the harness's own turn view, for every case in the cross-leg table.  What it
cannot recover is what no event carries — the facts the table above lists per
dialect — so a folded reply matches a streamed one, not the body the vendor's
JSON API would have returned.

Three facts had to be added before that held outside the single-choice cases:

- A block belongs to a choice.  `content_block_start` and `content_block_end`
  carry `choice_index` when a response has more than one choice, because the
  fold opens the block when the start arrives — before any delta says whose it
  is — and used to open every one on the default choice.
- A refusal's words can arrive only on the finish.  The Chat reader accumulates
  `delta.refusal` on its context and puts the text in
  `finish.provider_metadata.refusal_text`; a body spells a refusal as a content
  part, so the fold writes that part when no block opened one.  The Responses
  writer already synthesised that part from the same metadata, for a source
  that recorded no block (#1314), so it now skips the synthesis when the turn
  wrote the part itself — the two claims otherwise put the words on the wire
  twice.  The writer records that on the words it wrote, not on the block it
  opened: a refusal block that stays empty writes nothing, and treating it as
  written answered the turn with no refusal at all.
- A response-level echo field is the exception the caller closes, below.

One class of those facts is recoverable by the caller, and the bridge does
recover it.  A Chat-compatible stream repeats its response-level echo fields —
`service_tier`, `system_fingerprint` — on every chunk, so `FormatSpec` names
them per format in `stream_echo_fields`, the gateway collects the first value
each chunk states, and `fold_response_events(response=…)` puts them back.  A
dialect that declares none (Responses, Messages) leaves the envelope empty, and
a field the stream never states stays absent rather than becoming a guess.  That
is what keeps the fold from handing a Chat client less than the Chat-only
merger it replaced did.

One reassembly serves every dialect.  The Chat Completions bridge came first and
re-merged that dialect's own chunks (`proxy/stream_merge.py`); measured against
the fold it differed only by what the writer always adds — `refusal: null`,
`annotations: []`, `logprobs: null` — and by re-serialised argument spacing, so
it was removed rather than kept as a second way to answer the same question.  A
Chat client behind a stream-only upstream now gets the same body a Chat upstream
would have returned.

## Round-Trip Compatibility

All conversion paths must maintain **round-trip compatibility**. Every change must be tested against these scenarios:

- **A → IR → A** (same-format round-trip): converting to IR and back to the same format must produce a valid, semantically equivalent result. No fields should be silently dropped.
- **A → IR → B** (cross-format): converting from one format to another must produce valid output for the target format, even if the source format has fields with no direct equivalent.
- **A → IR → B → IR → A** (full round-trip): a message that goes through two conversions and back must remain usable. This is the gateway's actual execution path — the request converts inbound, the response converts outbound.

When adding or modifying converter logic, write tests that cover at least the first two scenarios. The gateway's cross-format routing depends on all converters agreeing on IR semantics — a change that breaks one converter's IR output can cascade into failures for every other converter.
